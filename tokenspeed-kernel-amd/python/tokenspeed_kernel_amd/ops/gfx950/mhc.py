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

"""GFX950 mHC projection, reduction, and Sinkhorn kernels."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton

cdna4 = gl.amd.cdna4
async_copy = gl.amd.cdna4.async_copy

_PREFILL_BLOCK_M = 64
_PREFILL_BLOCK_N = 32
_PREFILL_BLOCK_K = 128
_PREFILL_NUM_WARPS = 4
_PREFILL_OUTPUTS = 24
# Gluon kernels cannot close over ordinary Python globals. Keep explicit
# compile-time mirrors while retaining plain integers for host-side validation
# and launch arithmetic.
_PREFILL_BLOCK_M_GL = gl.constexpr(_PREFILL_BLOCK_M)
_PREFILL_BLOCK_N_GL = gl.constexpr(_PREFILL_BLOCK_N)
_PREFILL_BLOCK_K_GL = gl.constexpr(_PREFILL_BLOCK_K)
_PREFILL_NUM_WARPS_GL = gl.constexpr(_PREFILL_NUM_WARPS)
_PREFILL_OUTPUTS_GL = gl.constexpr(_PREFILL_OUTPUTS)

__all__ = [
    "SHIFTED_DECODE_MAX_TOKENS",
    "SHIFTED_MIN_TOKENS",
    "launch_gluon_mhc_apply_pre_gfx950",
    "launch_gluon_mhc_post_apply_pre_gfx950",
    "launch_gluon_mhc_shifted_post_pre_norm_gfx950",
    "launch_gluon_mhc_mixes_gfx950",
    "launch_gluon_mhc_post_gfx950",
    "launch_gluon_mhc_pre_decode_gfx950",
    "launch_gluon_mhc_prefill_gfx950",
    "launch_gluon_mhc_prefill_project_gfx950",
    "prepare_gluon_mhc_shifted_weight_gfx950",
    "set_mega_mhc_counters_region",
]


def _mhc_prefill_launch_metadata(grid, kernel, args):
    """Expose logical projection work to Proton."""
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    splits = grid[0]
    return {
        "name": kernel.name,
        "flops32": 2 * tokens * 24 * 4 * hidden,
        "bytes": tokens * 4 * hidden * 2
        + 24 * 4 * hidden * 4
        + splits * tokens * (24 + 1) * 4,
    }


@gluon.jit(launch_metadata=_mhc_prefill_launch_metadata)
def gluon_mhc_prefill_project_gfx950(
    residual,
    fn,
    out_mul,
    out_sqrsum,
    num_tokens,
    HIDDEN_SIZE: gl.constexpr,
    SPLIT_K: gl.constexpr,
    K_TILES: gl.constexpr,
):
    """Four-wave FP32-weight projection matching the GLM mHC contract."""
    split_id = gl.program_id(0)
    token_block = gl.program_id(1)
    hc_hidden_size: gl.constexpr = 4 * HIDDEN_SIZE

    # Each wave owns sixteen rows. Residual values stay in VGPRs, matching the
    # reference kernel's one-load-per-row dataflow, while all four waves share
    # one asynchronously prefetched FP32 weight tile through LDS.
    a_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [16, 4], [_PREFILL_NUM_WARPS_GL, 1], [1, 0]
    )
    b_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [64, 1], [1, _PREFILL_NUM_WARPS_GL], [0, 1]
    )
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 4],
        transposed=True,
        warps_per_cta=[_PREFILL_NUM_WARPS_GL, 1],
    )
    dot_a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=1
    )
    dot_b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=1
    )
    # FP32 weights use the same four-float bank swizzle as the audited
    # SGLang/AITER implementation: K is contiguous and each N row advances
    # the XOR phase by one 128-bit vector.
    weight_shared_layout: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 16, order=[0, 1])
    weight_shared = gl.allocate_shared_memory(
        gl.float32,
        [2, _PREFILL_BLOCK_K_GL, _PREFILL_BLOCK_N_GL],
        weight_shared_layout,
    )

    m_layout: gl.constexpr = gl.SliceLayout(1, a_load_layout)
    a_k_layout: gl.constexpr = gl.SliceLayout(0, a_load_layout)
    b_k_layout: gl.constexpr = gl.SliceLayout(1, b_load_layout)
    n_layout: gl.constexpr = gl.SliceLayout(0, b_load_layout)
    rows = token_block * _PREFILL_BLOCK_M_GL + gl.arange(
        0, _PREFILL_BLOCK_M_GL, layout=m_layout
    )
    a_k = gl.arange(0, _PREFILL_BLOCK_K_GL, layout=a_k_layout)
    b_k = gl.arange(0, _PREFILL_BLOCK_K_GL, layout=b_k_layout)
    cols = gl.arange(0, _PREFILL_BLOCK_N_GL, layout=n_layout)
    row_mask = rows[:, None] < num_tokens
    split_start = split_id * SPLIT_K

    a_base_offsets = (rows[:, None] * hc_hidden_size + split_start + a_k[None, :]).to(
        gl.int32
    )
    b_base_offsets = (cols[None, :] * hc_hidden_size + split_start + b_k[:, None]).to(
        gl.int32
    )
    b_mask = cols[None, :] < _PREFILL_OUTPUTS_GL

    async_copy.buffer_load_to_shared(
        weight_shared.index(0),
        fn,
        b_base_offsets,
        mask=b_mask,
        other=0.0,
    )
    async_copy.commit_group()
    async_copy.buffer_load_to_shared(
        weight_shared.index(1),
        fn,
        (b_base_offsets + _PREFILL_BLOCK_K_GL).to(gl.int32),
        mask=b_mask,
        other=0.0,
    )
    async_copy.commit_group()

    projection = gl.zeros(
        (_PREFILL_BLOCK_M_GL, _PREFILL_BLOCK_N_GL), gl.float32, mfma_layout
    )
    square_sum = gl.zeros((_PREFILL_BLOCK_M_GL,), gl.float32, m_layout)

    # K_TILES is even for every supported hidden-size/split combination. The
    # loop consumes two tiles while refilling their two fixed LDS buffers, so
    # compilation stays compact even for the 128-tile production projection.
    for pair in tl.range(0, K_TILES // 2 - 1):
        async_copy.wait_group(1)
        weight_0 = weight_shared.index(0).load(dot_b_layout)
        even_k = pair * 2 * _PREFILL_BLOCK_K_GL
        residual_0_fp32 = cdna4.buffer_load(
            residual,
            (a_base_offsets + even_k).to(gl.int32),
            mask=row_mask,
            other=0.0,
        ).to(gl.float32)
        square_sum += gl.sum(residual_0_fp32 * residual_0_fp32, axis=1)
        projection = cdna4.mfma(
            gl.convert_layout(residual_0_fp32, dot_a_layout),
            weight_0,
            projection,
        )

        next_even_k = (pair * 2 + 2) * _PREFILL_BLOCK_K_GL
        async_copy.buffer_load_to_shared(
            weight_shared.index(0),
            fn,
            (b_base_offsets + next_even_k).to(gl.int32),
            mask=b_mask,
            other=0.0,
        )
        async_copy.commit_group()

        # Waiting for one group leaves the just-issued even refill in flight
        # while making the older odd tile safe to consume.
        async_copy.wait_group(1)
        weight_1 = weight_shared.index(1).load(dot_b_layout)
        residual_1_fp32 = cdna4.buffer_load(
            residual,
            (a_base_offsets + (pair * 2 + 1) * _PREFILL_BLOCK_K_GL).to(gl.int32),
            mask=row_mask,
            other=0.0,
        ).to(gl.float32)
        square_sum += gl.sum(residual_1_fp32 * residual_1_fp32, axis=1)
        projection = cdna4.mfma(
            gl.convert_layout(residual_1_fp32, dot_a_layout),
            weight_1,
            projection,
        )

        next_odd_k = (pair * 2 + 3) * _PREFILL_BLOCK_K_GL
        async_copy.buffer_load_to_shared(
            weight_shared.index(1),
            fn,
            (b_base_offsets + next_odd_k).to(gl.int32),
            mask=b_mask,
            other=0.0,
        )
        async_copy.commit_group()

    final_even_k: gl.constexpr = (K_TILES - 2) * _PREFILL_BLOCK_K_GL
    async_copy.wait_group(1)
    weight_0 = weight_shared.index(0).load(dot_b_layout)
    residual_0_fp32 = cdna4.buffer_load(
        residual,
        (a_base_offsets + final_even_k).to(gl.int32),
        mask=row_mask,
        other=0.0,
    ).to(gl.float32)
    square_sum += gl.sum(residual_0_fp32 * residual_0_fp32, axis=1)
    projection = cdna4.mfma(
        gl.convert_layout(residual_0_fp32, dot_a_layout),
        weight_0,
        projection,
    )
    async_copy.wait_group(0)
    weight_1 = weight_shared.index(1).load(dot_b_layout)
    residual_1 = cdna4.buffer_load(
        residual,
        (a_base_offsets + (K_TILES - 1) * _PREFILL_BLOCK_K_GL).to(gl.int32),
        mask=row_mask,
        other=0.0,
    ).to(gl.float32)
    square_sum += gl.sum(residual_1 * residual_1, axis=1)
    projection = cdna4.mfma(
        gl.convert_layout(residual_1, dot_a_layout),
        weight_1,
        projection,
    )

    output_rows = token_block * _PREFILL_BLOCK_M_GL + gl.arange(
        0, _PREFILL_BLOCK_M_GL, layout=gl.SliceLayout(1, mfma_layout)
    )
    output_cols = gl.arange(
        0, _PREFILL_BLOCK_N_GL, layout=gl.SliceLayout(0, mfma_layout)
    )
    output_offsets = (
        split_id * num_tokens * _PREFILL_OUTPUTS_GL
        + output_rows[:, None] * _PREFILL_OUTPUTS_GL
        + output_cols[None, :]
    ).to(gl.int32)
    cdna4.buffer_store(
        projection,
        out_mul,
        output_offsets,
        mask=(output_rows[:, None] < num_tokens)
        & (output_cols[None, :] < _PREFILL_OUTPUTS_GL),
    )
    cdna4.buffer_store(
        square_sum,
        out_sqrsum,
        (split_id * num_tokens + rows).to(gl.int32),
        mask=rows < num_tokens,
    )


def launch_gluon_mhc_prefill_project_gfx950(
    residual: torch.Tensor,
    fn: torch.Tensor,
    out_mul: torch.Tensor,
    out_sqrsum: torch.Tensor,
    *,
    n_splits: int,
    block_m: int,
    block_k: int,
) -> None:
    """Project four BF16 streams with FP32 weights and fixed GFX950 tiles.

    The portable prefill hook supplies ``block_m`` and ``block_k``; this kernel
    uses its own tile size instead.
    """
    num_tokens, _, hidden_size = residual.shape
    if hidden_size not in (4096, 7168) or n_splits not in (1, 2, 4, 8):
        raise ValueError("Unsupported GFX950 mHC prefill shape or split count")
    if fn.shape != (24, 4 * hidden_size):
        raise ValueError("GFX950 mHC projection weight shape mismatch")
    if not all(
        tensor.is_contiguous() for tensor in (residual, fn, out_mul, out_sqrsum)
    ):
        raise ValueError("GFX950 mHC projection tensors must be contiguous")
    split_k = 4 * hidden_size // n_splits
    if num_tokens * 4 * hidden_size >= 2**31:
        raise ValueError("GFX950 mHC prefill projection exceeds 32-bit buffer offsets")
    gluon_mhc_prefill_project_gfx950[
        (
            n_splits,
            (num_tokens + _PREFILL_BLOCK_M - 1) // _PREFILL_BLOCK_M,
        )
    ](
        residual,
        fn,
        out_mul,
        out_sqrsum,
        num_tokens,
        HIDDEN_SIZE=hidden_size,
        SPLIT_K=split_k,
        K_TILES=split_k // _PREFILL_BLOCK_K,
        num_warps=_PREFILL_NUM_WARPS,
        num_stages=1,
        waves_per_eu=1,
    )


def _mhc_prefill_mix_metadata(grid, kernel, args):
    return {
        "name": kernel.name,
        "bytes": args["num_tokens"] * (args["n_splits"] * 25 + 24) * 4,
    }


@gluon.jit(launch_metadata=_mhc_prefill_mix_metadata)
def gluon_mhc_prefill_mix_gfx950(
    projection,
    square_sum,
    hc_scale,
    hc_base,
    pre_mix,
    post_mix,
    comb_mix,
    num_tokens,
    n_splits,
    HIDDEN_SIZE: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
):
    token = gl.program_id(0)
    vector_layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    pre_post_offsets = gl.arange(0, 8, layout=vector_layout)
    pre_post_values = gl.zeros([8], gl.float32, layout=vector_layout)
    matrix_layout: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [1, 1], [1, 0])
    rows = gl.arange(0, 4, layout=gl.SliceLayout(1, matrix_layout))
    cols = gl.arange(0, 4, layout=gl.SliceLayout(0, matrix_layout))
    comb_offsets = rows[:, None] * 4 + cols[None, :]
    comb_values = gl.zeros([4, 4], gl.float32, layout=matrix_layout)
    rms_sum = 0.0
    # Keep batch-dependent split counts out of the compilation key and retain
    # the sequential partial-sum order used by the portable implementation.
    for split in range(n_splits):
        split_base = split * num_tokens * 24 + token * 24
        pre_post_values += gl.load(projection + split_base + pre_post_offsets)
        comb_values += gl.load(projection + split_base + 8 + comb_offsets)
        rms_sum += gl.load(square_sum + split * num_tokens + token)

    inverse_rms = gl.rsqrt(rms_sum / (4 * HIDDEN_SIZE) + RMS_EPS)
    pre_post_scale = gl.where(
        pre_post_offsets < 4, gl.load(hc_scale), gl.load(hc_scale + 1)
    )
    pre_post_values = 1.0 / (
        1.0
        + gl.exp(
            -(
                pre_post_values * inverse_rms * pre_post_scale
                + gl.load(hc_base + pre_post_offsets)
            )
        )
    )
    gl.store(
        pre_mix + token * 4 + pre_post_offsets,
        pre_post_values + HC_EPS,
        mask=pre_post_offsets < 4,
    )
    gl.store(
        post_mix + token * 4 + pre_post_offsets - 4,
        pre_post_values * 2.0,
        mask=pre_post_offsets >= 4,
    )
    comb = comb_values * inverse_rms * gl.load(hc_scale + 2) + gl.load(
        hc_base + 8 + comb_offsets
    )
    row_max = gl.max(comb, axis=1)
    comb = gl.exp(comb - row_max[:, None])
    row_sum = gl.sum(comb, axis=1)
    comb = comb / row_sum[:, None] + HC_EPS
    col_sum = gl.sum(comb, axis=0)
    comb = comb / (col_sum[None, :] + HC_EPS)
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=1)
        comb = comb / (row_sum[:, None] + HC_EPS)
        col_sum = gl.sum(comb, axis=0)
        comb = comb / (col_sum[None, :] + HC_EPS)
    gl.store(comb_mix + token * 16 + comb_offsets, comb)


def launch_gluon_mhc_prefill_mix_gfx950(
    projection: torch.Tensor,
    square_sum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    hidden_size: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    n_splits: int,
    num_tokens: int,
) -> None:
    """Reduce FP32 projection partials and write all four-stream mix tensors."""
    gluon_mhc_prefill_mix_gfx950[(num_tokens,)](
        projection,
        square_sum,
        hc_scale,
        hc_base,
        pre_mix,
        post_mix,
        comb_mix,
        num_tokens,
        n_splits,
        HIDDEN_SIZE=hidden_size,
        RMS_EPS=rms_eps,
        HC_EPS=hc_eps,
        SINKHORN_ITERS=sinkhorn_iters,
        num_warps=1,
    )


def _mhc_prefill_apply_metadata(grid, kernel, args):
    tokens = args["residual"].numel() // (4 * args["HIDDEN_SIZE"])
    norm_bytes = args["norm_weight"].element_size() if args["NORM"] else 0
    return {
        "name": kernel.name,
        "bytes": tokens * args["HIDDEN_SIZE"] * (10 + norm_bytes),
        "flops32": tokens * (args["HIDDEN_SIZE"] * (12 if args["NORM"] else 8)),
    }


@gluon.jit(launch_metadata=_mhc_prefill_apply_metadata)
def gluon_mhc_prefill_apply_gfx950(
    pre_mix,
    residual,
    layer_input,
    norm_weight,
    norm_weight_stride,
    HIDDEN_SIZE: gl.constexpr,
    BLOCK_H: gl.constexpr,
    NORM: gl.constexpr,
    NORM_EPS: gl.constexpr,
):
    token = gl.program_id(0)
    block = gl.program_id(1)
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [4], [0])
    hidden = block * BLOCK_H + gl.arange(0, BLOCK_H, layout=layout)
    mask = hidden < HIDDEN_SIZE
    accumulator = gl.zeros([BLOCK_H], gl.float32, layout=layout)
    for stream in gl.static_range(4):
        coefficient = gl.load(pre_mix + token * 4 + stream)
        value = gl.load(
            residual + (token * 4 + stream) * HIDDEN_SIZE + hidden,
            mask=mask,
            other=0.0,
        ).to(gl.float32)
        accumulator += coefficient * value
    # The public operation rounds the unnormalized layer input to BF16 before
    # optional RMS normalization; preserve that rounding when fusing the stage.
    rounded = accumulator.to(gl.bfloat16)
    if NORM:
        values = rounded.to(gl.float32)
        sum_square = gl.sum(gl.where(mask, values * values, 0.0), axis=0)
        inverse_rms = gl.rsqrt(sum_square / HIDDEN_SIZE + NORM_EPS)
        weight = gl.load(
            norm_weight + hidden * norm_weight_stride, mask=mask, other=0.0
        ).to(gl.float32)
        rounded = (values * inverse_rms * weight).to(gl.bfloat16)
    gl.store(layer_input + token * HIDDEN_SIZE + hidden, rounded, mask=mask)


def launch_gluon_mhc_prefill_apply_gfx950(
    pre_mix: torch.Tensor,
    residual: torch.Tensor,
    layer_input: torch.Tensor,
    *,
    hidden_size: int,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
) -> None:
    """Mix four BF16 streams, with optional RMS normalization after rounding."""
    block_h = 1 << (hidden_size - 1).bit_length() if norm_weight is not None else 1024
    gluon_mhc_prefill_apply_gfx950[
        (residual.shape[0], (hidden_size + block_h - 1) // block_h)
    ](
        pre_mix,
        residual,
        layer_input,
        norm_weight if norm_weight is not None else layer_input,
        norm_weight.stride(0) if norm_weight is not None else 1,
        HIDDEN_SIZE=hidden_size,
        BLOCK_H=block_h,
        NORM=norm_weight is not None,
        NORM_EPS=norm_eps if norm_eps is not None else 0.0,
        num_warps=4,
    )


def launch_gluon_mhc_prefill_gfx950(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    *,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute complete four-stream BF16 mHC prefill on gfx950.

    The projection, split reduction, Sinkhorn mapping, output mixing and
    optional output normalization are all Gluon kernels. Outputs preserve the
    residual's leading dimensions and have BF16/FP32/FP32 storage respectively.
    """
    outer_shape = residual.shape[:-2]
    hidden_size = residual.shape[-1]
    residual_flat = residual.view(-1, 4, hidden_size)
    num_tokens = residual_flat.shape[0]
    if num_tokens == 0:
        return (
            residual.new_empty(*outer_shape, hidden_size),
            torch.empty(
                *outer_shape, 4, 1, dtype=torch.float32, device=residual.device
            ),
            torch.empty(
                *outer_shape, 4, 4, dtype=torch.float32, device=residual.device
            ),
        )
    # These bounded split choices retain the projection's tuned geometry.
    n_splits = (
        8
        if num_tokens <= 2048
        else 4 if num_tokens <= 4096 else 2 if num_tokens <= 8192 else 1
    )
    projection = torch.empty(
        n_splits, num_tokens, 24, dtype=torch.float32, device=residual.device
    )
    square_sum = torch.empty(
        n_splits, num_tokens, dtype=torch.float32, device=residual.device
    )
    pre_mix = torch.empty(num_tokens, 4, dtype=torch.float32, device=residual.device)
    post_mix = torch.empty_like(pre_mix)
    comb_mix = torch.empty(num_tokens, 16, dtype=torch.float32, device=residual.device)
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=residual.device
    )
    launch_gluon_mhc_prefill_project_gfx950(
        residual_flat,
        fn,
        projection,
        square_sum,
        n_splits=n_splits,
        block_m=_PREFILL_BLOCK_M,
        block_k=_PREFILL_BLOCK_K,
    )
    launch_gluon_mhc_prefill_mix_gfx950(
        projection,
        square_sum,
        hc_scale,
        hc_base,
        pre_mix,
        post_mix,
        comb_mix,
        hidden_size=hidden_size,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        n_splits=n_splits,
        num_tokens=num_tokens,
    )
    launch_gluon_mhc_prefill_apply_gfx950(
        pre_mix,
        residual_flat,
        layer_input,
        hidden_size=hidden_size,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    return (
        layer_input.view(*outer_shape, hidden_size),
        post_mix.view(*outer_shape, 4, 1),
        comb_mix.view(*outer_shape, 4, 4),
    )


# ===-----------------------------------------------------------------------===#
# DeepSeek V4.1 hc=4 streaming helpers: post-mapping and the stream collapse
# with optional fused RMSNorm. Both are pure HBM streams over the residual.
# ===-----------------------------------------------------------------------===#

_POST_BLOCK_H = 512
# Above 2048 tokens, post uses non-temporal (streaming) accesses for data it never reuses.
# Smaller calls keep normal caching so the next pre-mapping reads the new streams from cache.
_POST_STREAM_TOKENS = 2048


def _mhc_post_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        # Read the layer output and four streams, write four streams.
        "bytes": tokens * hidden * (2 + 8 + 8) + tokens * 20 * 4,
        "flops32": tokens * hidden * 4 * 9,
    }


@gluon.jit(launch_metadata=_mhc_post_metadata, do_not_specialize=("num_tokens",))
def gluon_mhc_post_gfx950(
    hidden_states,
    residual,
    post,
    comb,
    out,
    num_tokens,
    HIDDEN_SIZE: gl.constexpr,
    BLOCK_H: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    STREAM: gl.constexpr,
):
    # One token per CTA keeps the 20 coefficients scalar (SMEM) loads, which
    # do not queue behind the vector stores; each lane moves eight contiguous
    # BF16 values (16-byte accesses).
    if STREAM:
        # Consecutive CTAs cover adjacent hidden blocks of one token,
        # keeping active memory accesses contiguous.
        hidden_blocks: gl.constexpr = (HIDDEN_SIZE + BLOCK_H - 1) // BLOCK_H
        token = gl.program_id(0) // hidden_blocks
        hidden_block = gl.program_id(0) % hidden_blocks
    else:
        token = gl.program_id(0)
        hidden_block = gl.program_id(1)
    cache: gl.constexpr = ".cs" if STREAM else ""
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    hidden = hidden_block * BLOCK_H + gl.arange(0, BLOCK_H, layout=layout)
    mask = hidden < HIDDEN_SIZE
    p0 = gl.load(post + token * 4)
    p1 = gl.load(post + token * 4 + 1)
    p2 = gl.load(post + token * 4 + 2)
    p3 = gl.load(post + token * 4 + 3)
    c0 = gl.load(comb + token * 16)
    c1 = gl.load(comb + token * 16 + 1)
    c2 = gl.load(comb + token * 16 + 2)
    c3 = gl.load(comb + token * 16 + 3)
    c4 = gl.load(comb + token * 16 + 4)
    c5 = gl.load(comb + token * 16 + 5)
    c6 = gl.load(comb + token * 16 + 6)
    c7 = gl.load(comb + token * 16 + 7)
    c8 = gl.load(comb + token * 16 + 8)
    c9 = gl.load(comb + token * 16 + 9)
    c10 = gl.load(comb + token * 16 + 10)
    c11 = gl.load(comb + token * 16 + 11)
    c12 = gl.load(comb + token * 16 + 12)
    c13 = gl.load(comb + token * 16 + 13)
    c14 = gl.load(comb + token * 16 + 14)
    c15 = gl.load(comb + token * 16 + 15)
    x = cdna4.buffer_load(
        hidden_states, token * HIDDEN_SIZE + hidden, mask=mask, cache=cache
    ).to(gl.float32)
    base = token * (4 * HIDDEN_SIZE) + hidden
    r0 = cdna4.buffer_load(residual, base, mask=mask, cache=cache).to(gl.float32)
    r1 = cdna4.buffer_load(residual, base + HIDDEN_SIZE, mask=mask, cache=cache).to(
        gl.float32
    )
    r2 = cdna4.buffer_load(residual, base + 2 * HIDDEN_SIZE, mask=mask, cache=cache).to(
        gl.float32
    )
    r3 = cdna4.buffer_load(residual, base + 3 * HIDDEN_SIZE, mask=mask, cache=cache).to(
        gl.float32
    )
    # Match portable FP32 rounding: post * x, then FMA for input streams 0..3.
    # comb is indexed [input stream, output stream].
    out0 = p0 * x
    out0 = gl.fma(c0, r0, out0)
    out0 = gl.fma(c4, r1, out0)
    out0 = gl.fma(c8, r2, out0)
    out0 = gl.fma(c12, r3, out0)
    cdna4.buffer_store(out0.to(gl.bfloat16), out, base, mask=mask, cache=cache)
    out1 = p1 * x
    out1 = gl.fma(c1, r0, out1)
    out1 = gl.fma(c5, r1, out1)
    out1 = gl.fma(c9, r2, out1)
    out1 = gl.fma(c13, r3, out1)
    cdna4.buffer_store(
        out1.to(gl.bfloat16), out, base + HIDDEN_SIZE, mask=mask, cache=cache
    )
    out2 = p2 * x
    out2 = gl.fma(c2, r0, out2)
    out2 = gl.fma(c6, r1, out2)
    out2 = gl.fma(c10, r2, out2)
    out2 = gl.fma(c14, r3, out2)
    cdna4.buffer_store(
        out2.to(gl.bfloat16), out, base + 2 * HIDDEN_SIZE, mask=mask, cache=cache
    )
    out3 = p3 * x
    out3 = gl.fma(c3, r0, out3)
    out3 = gl.fma(c7, r1, out3)
    out3 = gl.fma(c11, r2, out3)
    out3 = gl.fma(c15, r3, out3)
    cdna4.buffer_store(
        out3.to(gl.bfloat16), out, base + 3 * HIDDEN_SIZE, mask=mask, cache=cache
    )


def launch_gluon_mhc_post_gfx950(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Apply the hc=4 mHC post-mapping and residual update.

    Args:
        hidden_states: BF16 layer output ``[..., hidden_size]``.
        residual: BF16 residual streams ``[..., 4, hidden_size]``.
        post: FP32 post coefficients ``[..., 4, 1]``.
        comb: FP32 combination ``[..., 4, 4]`` indexed [input, output].

    Returns:
        BF16 ``post * hidden_states + comb^T residual`` shaped like ``residual``.
    """
    hidden_size = residual.shape[-1]
    if residual.shape[-2] != 4:
        raise ValueError("GFX950 mHC post requires four residual streams")
    tensors = (hidden_states, residual, post, comb)
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("GFX950 mHC post tensors must be contiguous")
    if residual.numel() >= 2**31:
        raise ValueError("GFX950 mHC post exceeds 32-bit buffer offsets")
    out = torch.empty_like(residual)
    num_tokens = residual.numel() // (4 * hidden_size)
    if num_tokens:
        hidden_blocks = triton.cdiv(hidden_size, _POST_BLOCK_H)
        stream = num_tokens > _POST_STREAM_TOKENS
        # The streaming grid is flat, so the token count is not bounded by
        # the 65535 limit of the second grid dimension.
        grid = (num_tokens * hidden_blocks,) if stream else (num_tokens, hidden_blocks)
        gluon_mhc_post_gfx950[grid](
            hidden_states,
            residual,
            post,
            comb,
            out,
            num_tokens,
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=_POST_BLOCK_H,
            NUM_WARPS=_POST_BLOCK_H // 512,
            STREAM=stream,
            num_warps=_POST_BLOCK_H // 512,
        )
    return out


def _mhc_apply_pre_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        "bytes": tokens * hidden * (8 + 2)
        + tokens * 16
        + (hidden * 2 if args["NORM"] else 0),
        "flops32": tokens * hidden * (12 if args["NORM"] else 8),
    }


@gluon.jit(launch_metadata=_mhc_apply_pre_metadata, do_not_specialize=("num_tokens",))
def gluon_mhc_apply_pre_gfx950(
    pre_mix,
    residual,
    norm_weight,
    out,
    codes,
    scales,
    num_tokens,
    HIDDEN_SIZE: gl.constexpr,
    BLOCK_H: gl.constexpr,
    NORM: gl.constexpr,
    EPS: gl.constexpr,
    QUANT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # One token per CTA so the optional RMSNorm reduces in one pass; every
    # lane moves eight contiguous BF16 values (16-byte accesses).
    token = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    hidden = gl.arange(0, BLOCK_H, layout=layout)
    mask = hidden < HIDDEN_SIZE
    base = token * (4 * HIDDEN_SIZE) + hidden
    acc = gl.zeros([BLOCK_H], gl.float32, layout=layout)
    for stream in gl.static_range(4):
        coefficient = gl.load(pre_mix + token * 4 + stream)
        acc += coefficient * cdna4.buffer_load(
            residual, base + stream * HIDDEN_SIZE, mask=mask
        ).to(gl.float32)
    # The weighted stream sum is rounded to BF16 before RMSNorm reads it,
    # as in the unfused path.
    values = acc.to(gl.bfloat16)
    if NORM:
        normed = values.to(gl.float32)
        variance = gl.sum(normed * normed, axis=0) / HIDDEN_SIZE
        scale = gl.rsqrt(variance + EPS)
        weight = cdna4.buffer_load(norm_weight, hidden, mask=mask).to(gl.float32)
        values = (normed * scale * weight).to(gl.bfloat16)
    cdna4.buffer_store(values, out, token * HIDDEN_SIZE + hidden, mask=mask)
    if QUANT:
        # Group-32 E4M3 codes with UE8M0 scales of the BF16 output, rounded
        # like gluon_quantize_fp8_group32_ue8m0_gfx950. Each lane's eight
        # values stay in registers; the group max reduces over four lanes.
        groups = gl.reshape(values.to(gl.float32), [BLOCK_H // 32, 32])
        amax = gl.maximum(gl.max(gl.abs(groups), 1), 1.0e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        quantized = (groups * inverse[:, None]).to(gl.float8e4nv)
        quantized = gl.convert_layout(gl.reshape(quantized, [BLOCK_H]), layout)
        cdna4.buffer_store(quantized, codes, token * HIDDEN_SIZE + hidden, mask=mask)
        group = gl.arange(
            0, BLOCK_H // 32, layout=gl.SliceLayout(1, groups.type.layout)
        )
        cdna4.buffer_store(
            exponent.to(gl.uint8),
            scales,
            token * (HIDDEN_SIZE // 32) + group,
            mask=group < HIDDEN_SIZE // 32,
        )


def launch_gluon_mhc_apply_pre_gfx950(
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    quantize: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix four BF16 streams with ``pre_mix``, optionally followed by RMSNorm.

    Args:
        residual: BF16 residual streams ``[..., 4, hidden_size]``.
        pre_mix: FP32 coefficients ``[..., 4]``.
        norm_weight: Optional BF16 or FP32 RMSNorm weight ``[hidden_size]``.
        norm_eps: RMSNorm epsilon, given together with ``norm_weight``.
        quantize: Also return group-32 E4M3 codes ``[tokens, hidden_size]``
            and uint8 UE8M0 scales ``[tokens, hidden_size // 32]`` of the
            output.

    Returns:
        BF16 layer input ``[..., hidden_size]``, plus codes and scales when
        ``quantize`` is set.
    """
    if (norm_weight is None) != (norm_eps is None):
        raise ValueError("norm_weight and norm_eps must be provided together")
    hidden_size = residual.shape[-1]
    if residual.shape[-2] != 4 or pre_mix.shape[-1] != 4:
        raise ValueError("GFX950 mHC apply-pre requires four residual streams")
    if norm_weight is not None and norm_weight.shape != (hidden_size,):
        raise ValueError("GFX950 mHC apply-pre norm weight shape mismatch")
    tensors = (pre_mix, residual) + (() if norm_weight is None else (norm_weight,))
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("GFX950 mHC apply-pre tensors must be contiguous")
    if residual.numel() >= 2**31:
        raise ValueError("GFX950 mHC apply-pre exceeds 32-bit buffer offsets")
    if quantize and hidden_size % 32:
        raise ValueError(
            "GFX950 mHC apply-pre quantization needs hidden_size % 32 == 0"
        )
    out = residual.new_empty((*residual.shape[:-2], hidden_size))
    num_tokens = residual.numel() // (4 * hidden_size)
    codes = scales = out
    if quantize:
        codes = torch.empty(
            (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device=out.device
        )
        scales = torch.empty(
            (num_tokens, hidden_size // 32), dtype=torch.uint8, device=out.device
        )
    if num_tokens:
        norm = norm_weight is not None
        gluon_mhc_apply_pre_gfx950[(num_tokens,)](
            pre_mix,
            residual,
            norm_weight if norm else out,
            out,
            codes,
            scales,
            num_tokens,
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            NORM=norm,
            EPS=norm_eps if norm else 0.0,
            QUANT=quantize,
            NUM_WARPS=4,
            num_warps=4,
            # Match the portable kernels' rounding: the plain collapse rounds
            # each product (no FMA), the normalized one contracts to FMA.
            enable_fp_fusion=norm,
        )
    return (out, codes, scales) if quantize else out


def _mhc_post_apply_pre_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        # Read the layer output and four streams, write the normalized row.
        "bytes": tokens * hidden * (2 + 8 + 2) + tokens * 24 * 4 + hidden * 2,
        "flops32": tokens * hidden * (4 * 11 + 4),
    }


@gluon.jit(
    launch_metadata=_mhc_post_apply_pre_metadata, do_not_specialize=("num_tokens",)
)
def gluon_mhc_post_apply_pre_gfx950(
    hidden_states,
    residual,
    post,
    comb,
    pre_mix,
    norm_weight,
    out,
    num_tokens,
    HIDDEN_SIZE: gl.constexpr,
    BLOCK_H: gl.constexpr,
    EPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """The post-mapping, then the normalized collapse of its streams.

    One token a CTA. Each new stream is rounded as gluon_mhc_post_gfx950
    stores it and collapsed as gluon_mhc_apply_pre_gfx950 reads it back, so
    the output is bit for bit the two launches'; the new streams themselves
    are not stored.
    """
    # The token's rows start from 64-bit pointers; the buffer offsets stay
    # within one token.
    token = gl.program_id(0).to(gl.int64)
    hidden_states += token * HIDDEN_SIZE
    residual += token * (4 * HIDDEN_SIZE)
    out += token * HIDDEN_SIZE
    post += token * 4
    comb += token * 16
    pre_mix += token * 4
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    hidden = gl.arange(0, BLOCK_H, layout=layout)
    mask = hidden < HIDDEN_SIZE
    x = cdna4.buffer_load(hidden_states, hidden, mask=mask).to(gl.float32)
    r0 = cdna4.buffer_load(residual, hidden, mask=mask).to(gl.float32)
    r1 = cdna4.buffer_load(residual, hidden + HIDDEN_SIZE, mask=mask).to(gl.float32)
    r2 = cdna4.buffer_load(residual, hidden + 2 * HIDDEN_SIZE, mask=mask).to(gl.float32)
    r3 = cdna4.buffer_load(residual, hidden + 3 * HIDDEN_SIZE, mask=mask).to(gl.float32)
    acc = gl.zeros([BLOCK_H], gl.float32, layout=layout)
    for stream in gl.static_range(4):
        # comb is indexed [input stream, output stream].
        new = gl.load(post + stream) * x
        new = gl.fma(gl.load(comb + stream), r0, new)
        new = gl.fma(gl.load(comb + 4 + stream), r1, new)
        new = gl.fma(gl.load(comb + 8 + stream), r2, new)
        new = gl.fma(gl.load(comb + 12 + stream), r3, new)
        acc += gl.load(pre_mix + stream) * new.to(gl.bfloat16).to(gl.float32)
    normed = acc.to(gl.bfloat16).to(gl.float32)
    variance = gl.sum(normed * normed, axis=0) / HIDDEN_SIZE
    scale = gl.rsqrt(variance + EPS)
    weight = cdna4.buffer_load(norm_weight, hidden, mask=mask).to(gl.float32)
    cdna4.buffer_store(
        (normed * scale * weight).to(gl.bfloat16), out, hidden, mask=mask
    )


def launch_gluon_mhc_post_apply_pre_gfx950(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """The RMSNorm-ed collapse of a post-mapping's streams, in one launch.

    Bit for bit ``launch_gluon_mhc_apply_pre_gfx950(launch_gluon_mhc_post_gfx950(
    hidden_states, residual, post, comb), pre_mix, norm_weight, norm_eps)``
    without storing the new streams.

    Args:
        hidden_states: Contiguous BF16 sublayer output ``[T, H]``.
        residual: Contiguous BF16 residual streams ``[T, 4, H]``.
        post: Contiguous FP32 post coefficients ``[T, 4]`` (or ``[T, 4, 1]``).
        comb: Contiguous FP32 combination ``[T, 4, 4]`` indexed [input, output].
        pre_mix: Contiguous FP32 collapse coefficients ``[T, 4]``.
        norm_weight: Contiguous BF16 or FP32 RMSNorm weight ``[H]``.
        norm_eps: RMSNorm epsilon.

    Returns:
        BF16 ``[T, H]``.
    """
    tokens, hc_mult, hidden_size = residual.shape
    tensors = (hidden_states, residual, post, comb, pre_mix, norm_weight)
    if (
        hc_mult != 4
        or hidden_states.shape != (tokens, hidden_size)
        or post.numel() != 4 * tokens
        or comb.shape != (tokens, 4, 4)
        or pre_mix.shape != (tokens, 4)
        or norm_weight.shape != (hidden_size,)
        or not all(tensor.is_contiguous() for tensor in tensors)
        or any(tensor.device != residual.device for tensor in tensors)
    ):
        raise ValueError("unsupported GFX950 mHC post + apply-pre inputs")
    out = hidden_states.new_empty((tokens, hidden_size))
    if tokens:
        gluon_mhc_post_apply_pre_gfx950[(tokens,)](
            hidden_states,
            residual,
            post,
            comb,
            pre_mix,
            norm_weight,
            out,
            tokens,
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            EPS=norm_eps,
            NUM_WARPS=4,
            num_warps=4,
            # The collapse contracts to FMA as gluon_mhc_apply_pre_gfx950's
            # normalized path does.
            enable_fp_fusion=True,
        )
    return out


# ===-----------------------------------------------------------------------===#
# DeepSeek V4.1 hc=4 mixes: one pass over the residual producing split-K
# projection partials and squared sums, then a per-token reduction that forms
# the pre/post/combination coefficients.
# ===-----------------------------------------------------------------------===#

# (BLOCK_M, NUM_WARPS) per batch bucket: small batches waste fewer MFMA rows
# with 64-row blocks; large prefill uses 256-row blocks of eight waves (32 rows
# each), which share every split weight tile across more rows.
_MIXES_SMALL = (64, 4)
_MIXES_LARGE = (256, 8)
_MIXES_BLOCK_K = 64
_MIXES_REDUCE_WARPS = 4


def _mhc_mixes_project_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    k = args["K"]
    splits = grid[0]
    return {
        "name": kernel.name,
        # Three BF16 MFMAs (hi/mid/lo weight terms) over 32 padded outputs.
        "flops16": 3 * 2 * tokens * 32 * k,
        "bytes": tokens * k * 2 + grid[1] * 24 * k * 4 + splits * tokens * 25 * 4,
    }


@gluon.jit
def _mhc_mixes_k_permutation(k, BLOCK_K: gl.constexpr):
    # The reduction is order-free, so the logical MFMA K index is permuted to
    # give every lane one contiguous run of BLOCK_K // 4 elements: lane group
    # g of a 16x16x32 operand reads columns [g * BLOCK_K // 4, ...).
    return ((k // 8) % 4) * (BLOCK_K // 4) + (k // 32) * 8 + k % 8


@gluon.jit
def _mhc_mixes_split_weight(w):
    # Split FP32 weights into three BF16 terms whose sum is exact: hi and mid
    # are 8-bit truncations, and the remainder has at most 8 significant bits.
    hi = (w.to(gl.uint32, bitcast=True) & 0xFFFF0000).to(gl.float32, bitcast=True)
    rest = w - hi
    mid = (rest.to(gl.uint32, bitcast=True) & 0xFFFF0000).to(gl.float32, bitcast=True)
    lo = rest - mid
    return hi.to(gl.bfloat16), mid.to(gl.bfloat16), lo.to(gl.bfloat16)


@gluon.jit(
    launch_metadata=_mhc_mixes_project_metadata,
    do_not_specialize=("num_tokens", "tiles_per_split"),
)
def gluon_mhc_mixes_project_gfx950(
    residual,
    fn,
    out_mul,
    out_sqrsum,
    num_tokens,
    tiles_per_split,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    split = gl.program_id(0)
    row_block = gl.program_id(1)
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NUM_WARPS, 1],
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    # The CTA loads and splits each FP32 weight tile once, contiguous K
    # values per lane, and shares the BF16 terms with all waves through LDS.
    W_PER_LANE: gl.constexpr = BLOCK_K * 32 // (64 * NUM_WARPS)
    w_layout: gl.constexpr = gl.BlockedLayout(
        [W_PER_LANE, 1],
        [BLOCK_K // W_PER_LANE, 64 * W_PER_LANE // BLOCK_K],
        [1, NUM_WARPS],
        [0, 1],
    )
    w_shared_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, order=[0, 1])
    w_shared = gl.allocate_shared_memory(gl.bfloat16, [3, BLOCK_K, 32], w_shared_layout)

    rows = row_block * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, a_layout)
    )
    a_k = _mhc_mixes_k_permutation(
        gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, a_layout)), BLOCK_K
    )
    w_k = _mhc_mixes_k_permutation(
        gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, w_layout)), BLOCK_K
    )
    w_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, w_layout))
    a_mask = rows[:, None] < num_tokens
    w_mask = w_cols[None, :] < 24
    k_start = split * tiles_per_split * BLOCK_K
    a_offsets = rows[:, None] * K + k_start + a_k[None, :]
    w_offsets = w_cols[None, :] * K + k_start + w_k[:, None]

    acc = gl.zeros([BLOCK_M, 32], gl.float32, mfma_layout)
    square_sum = gl.zeros([BLOCK_M], gl.float32, gl.SliceLayout(1, a_layout))
    # Masked buffer loads return zero, so padded rows and outputs need no
    # select instructions.
    x = cdna4.buffer_load(residual, a_offsets, mask=a_mask)
    w = cdna4.buffer_load(fn, w_offsets, mask=w_mask)
    for tile in range(tiles_per_split):
        # Prefetch the next tile before consuming this one; the final
        # iteration's prefetch is masked off.
        more = tile + 1 < tiles_per_split
        next_offset = (tile + 1) * BLOCK_K
        x_next = cdna4.buffer_load(
            residual, a_offsets + next_offset, mask=a_mask & more
        )
        w_next = cdna4.buffer_load(fn, w_offsets + next_offset, mask=w_mask & more)
        hi, mid, lo = _mhc_mixes_split_weight(w)
        w_shared.index(0).store(lo)
        w_shared.index(1).store(mid)
        w_shared.index(2).store(hi)
        x_fp32 = x.to(gl.float32)
        square_sum += gl.sum(x_fp32 * x_fp32, axis=1)
        for term in gl.static_range(3):
            acc = cdna4.mfma(x, w_shared.index(term).load(b_layout), acc)
        x = x_next
        w = w_next

    out_rows = row_block * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, mfma_layout)
    )
    out_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, mfma_layout))
    cdna4.buffer_store(
        acc,
        out_mul,
        (split * num_tokens + out_rows[:, None]) * 24 + out_cols[None, :],
        mask=(out_rows[:, None] < num_tokens) & (out_cols[None, :] < 24),
    )
    cdna4.buffer_store(
        square_sum,
        out_sqrsum,
        split * num_tokens + rows,
        mask=rows < num_tokens,
    )


def _mhc_mixes_reduce_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    return {
        "name": kernel.name,
        "bytes": tokens * (args["n_splits"] * 25 + 24) * 4,
    }


@gluon.jit
def _reciprocal(x):
    return gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit(
    launch_metadata=_mhc_mixes_reduce_metadata,
    do_not_specialize=("num_tokens", "n_splits"),
)
def gluon_mhc_mixes_reduce_gfx950(
    projection,
    square_sum,
    hc_scale,
    hc_base,
    pre_mix,
    post_mix,
    comb_mix,
    num_tokens,
    n_splits,
    HIDDEN_SIZE: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    SPLIT_REGS: gl.constexpr,
    SPLIT_LANES: gl.constexpr,
    SPLIT_WARPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # Sixteen lanes own one 4x4 element each of a token's coefficients; split
    # partials spread over registers, lane groups and waves. After the split
    # sum, the Sinkhorn row and column sums are two-step lane reductions.
    # Prefill keeps splits in registers (no redundant Sinkhorn work); decode
    # has many splits per token and spreads them over lanes and waves.
    TOKEN_LANES: gl.constexpr = 4 // SPLIT_LANES
    TOKEN_WARPS: gl.constexpr = NUM_WARPS // SPLIT_WARPS
    TOKENS: gl.constexpr = TOKEN_LANES * TOKEN_WARPS
    SPLIT_BLOCK: gl.constexpr = SPLIT_REGS * SPLIT_LANES * SPLIT_WARPS
    layout: gl.constexpr = gl.BlockedLayout(
        [SPLIT_REGS, 1, 1, 1],
        [SPLIT_LANES, TOKEN_LANES, 4, 4],
        [SPLIT_WARPS, TOKEN_WARPS, 1, 1],
        [3, 2, 1, 0],
    )
    matrix_layout: gl.constexpr = gl.SliceLayout(0, layout)
    splits = gl.arange(
        0,
        SPLIT_BLOCK,
        layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, layout))),
    )
    tokens = gl.program_id(0) * TOKENS + gl.arange(
        0,
        TOKENS,
        layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, layout))),
    )
    rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, layout)))
    )
    cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    )
    matrix = rows[None, None, :, None] * 4 + cols[None, None, None, :]
    token_live = (tokens < num_tokens)[None, :, None, None]

    # ``head`` covers projection columns 0..15 (pre, post and two comb rows,
    # only the first two rows are used); ``comb`` covers columns 8..23.
    head = gl.zeros([SPLIT_BLOCK, TOKENS, 4, 4], gl.float32, layout)
    comb = gl.zeros([SPLIT_BLOCK, TOKENS, 4, 4], gl.float32, layout)
    squares = gl.zeros([SPLIT_BLOCK, TOKENS, 4, 4], gl.float32, layout)
    for split_start in range(0, n_splits, SPLIT_BLOCK):
        split = (split_start + splits)[:, None, None, None]
        live = (split < n_splits) & token_live
        row = split * num_tokens + tokens[None, :, None, None]
        head += gl.load(projection + row * 24 + matrix, mask=live, other=0.0)
        comb += gl.load(projection + row * 24 + 8 + matrix, mask=live, other=0.0)
        squares += gl.load(square_sum + row + matrix * 0, mask=live, other=0.0)
    head = gl.sum(head, axis=0)
    comb = gl.sum(comb, axis=0)
    inverse_rms = gl.rsqrt(gl.sum(squares, axis=0) / (4 * HIDDEN_SIZE) + RMS_EPS)

    out_rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, matrix_layout))
    )[None, :, None]
    out_cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, matrix_layout))
    )[None, None, :]
    out_tokens = (
        gl.program_id(0) * TOKENS
        + gl.arange(
            0, TOKENS, layout=gl.SliceLayout(1, gl.SliceLayout(2, matrix_layout))
        )[:, None, None]
    )
    out_matrix = out_rows * 4 + out_cols
    out_live = out_tokens < num_tokens
    head_scale = gl.where(out_rows == 0, gl.load(hc_scale), gl.load(hc_scale + 1))
    head_base = gl.load(hc_base + out_matrix, mask=out_rows < 2, other=0.0)
    head = 1.0 / (1.0 + gl.exp(-(head * inverse_rms * head_scale + head_base)))
    gl.store(
        pre_mix + out_tokens * 4 + out_matrix,
        head + HC_EPS,
        mask=out_live & (out_rows == 0),
    )
    gl.store(
        post_mix + out_tokens * 4 + out_matrix - 4,
        head * 2.0,
        mask=out_live & (out_rows == 1),
    )

    comb = comb * inverse_rms * gl.load(hc_scale + 2) + gl.load(
        hc_base + 8 + out_matrix
    )
    # The Sinkhorn chain is latency-bound on one element per lane; dividing
    # through the hardware reciprocal (~1 ulp) instead of the IEEE division
    # sequence shortens each of its 40 steps and stays far inside the mixes'
    # tolerance.
    row_max = gl.max(comb, axis=2)
    comb = gl.exp(comb - row_max[:, :, None])
    row_sum = gl.sum(comb, axis=2)
    comb = comb * _reciprocal(row_sum)[:, :, None] + HC_EPS
    col_sum = gl.sum(comb, axis=1)
    comb = comb * _reciprocal(col_sum + HC_EPS)[:, None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=2)
        comb = comb * _reciprocal(row_sum + HC_EPS)[:, :, None]
        col_sum = gl.sum(comb, axis=1)
        comb = comb * _reciprocal(col_sum + HC_EPS)[:, None, :]
    gl.store(comb_mix + out_tokens * 16 + out_matrix, comb, mask=out_live)


def _mhc_mixes_config(num_tokens: int, k_tiles: int) -> tuple[int, int, int]:
    """Return (block_m, num_warps, n_splits) for a batch.

    Block shapes are two compile-time buckets; the split count only reaches
    runtime arguments. Splits divide the K tiles and give at least
    ``min_ctas`` CTAs. Decode tiles are latency-bound, so small batches spread
    over more CTAs than one wave of the 256 CUs.
    """
    if num_tokens <= 1024:
        block_m, num_warps = _MIXES_SMALL
        min_ctas = 160 if num_tokens <= 256 else 512
    else:
        block_m, num_warps = _MIXES_LARGE
        min_ctas = 256
    row_blocks = triton.cdiv(num_tokens, block_m)
    divisors = [d for d in range(1, k_tiles + 1) if k_tiles % d == 0]
    splits = next((d for d in divisors if row_blocks * d >= min_ctas), k_tiles)
    return block_m, num_warps, splits


def _launch_mhc_mixes_project(
    residual: torch.Tensor,
    weight: torch.Tensor,
    block_m: int,
    num_warps: int,
    splits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-K projection partials ``[splits, T, 24]`` and squared sums
    ``[splits, T]`` of contiguous BF16 streams ``[T, 4, H]`` (T > 0), with
    ``splits`` dividing the 64-wide K tiles."""
    tokens, _, hidden_size = residual.shape
    k = 4 * hidden_size
    k_tiles = k // _MIXES_BLOCK_K
    device = residual.device
    projection = torch.empty((splits, tokens, 24), device=device, dtype=torch.float32)
    square_sum = torch.empty((splits, tokens), device=device, dtype=torch.float32)
    gluon_mhc_mixes_project_gfx950[(splits, triton.cdiv(tokens, block_m))](
        residual,
        weight,
        projection,
        square_sum,
        tokens,
        k_tiles // splits,
        K=k,
        BLOCK_M=block_m,
        BLOCK_K=_MIXES_BLOCK_K,
        NUM_WARPS=num_warps,
        num_warps=num_warps,
        # Interleaving the four-wave tile's MFMAs with the next K tile's loads
        # makes it faster from 65 to 1024 tokens.
        **({"schedule_hint": "mfma-schedule"} if num_warps == 4 else {}),
    )
    return projection, square_sum


def launch_gluon_mhc_mixes_gfx950(
    residual: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute hc=4 mHC pre/post/combination coefficients on gfx950.

    Args:
        residual: Contiguous BF16 residual streams ``[T, 4, H]``.
        weight: Contiguous FP32 mixing projection ``[24, 4 * H]``.
        scale: FP32 pre/post/combination scales ``[3]``.
        base: FP32 mixing biases ``[24]``.
        rms_eps: Epsilon of the residual RMS normalization.
        hc_eps: Epsilon of the pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.

    Returns:
        FP32 pre ``[T, 4]``, post ``[T, 4]`` and combination ``[T, 4, 4]``
        indexed [input stream, output stream].
    """
    tokens, hc_mult, hidden_size = residual.shape
    k = 4 * hidden_size
    if hc_mult != 4 or k % _MIXES_BLOCK_K:
        raise ValueError("GFX950 mHC mixes requires [T, 4, H] with 4 * H % 64 == 0")
    if residual.numel() >= 2**31:
        raise ValueError("GFX950 mHC mixes exceeds 32-bit buffer offsets")
    device = residual.device
    pre = torch.empty((tokens, 4), device=device, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((tokens, 4, 4), device=device, dtype=torch.float32)
    if tokens == 0:
        return pre, post, comb
    projection, square_sum = _launch_mhc_mixes_project(
        residual, weight, *_mhc_mixes_config(tokens, k // _MIXES_BLOCK_K)
    )
    splits = projection.shape[0]
    # Splits sit in registers for prefill, and also spread over lanes (and
    # waves when there are few tokens) as the split count grows.
    if splits <= 8:
        split_regs, split_lanes, split_warps = 8, 1, 1
    elif tokens > 256:
        split_regs, split_lanes, split_warps = 8, 4, 1
    else:
        split_regs, split_lanes, split_warps = 8, 4, 4
    tokens_per_cta = (4 // split_lanes) * (_MIXES_REDUCE_WARPS // split_warps)
    gluon_mhc_mixes_reduce_gfx950[(triton.cdiv(tokens, tokens_per_cta),)](
        projection,
        square_sum,
        scale,
        base,
        pre,
        post,
        comb,
        tokens,
        splits,
        HIDDEN_SIZE=hidden_size,
        RMS_EPS=rms_eps,
        HC_EPS=hc_eps,
        SINKHORN_ITERS=sinkhorn_iters,
        SPLIT_REGS=split_regs,
        SPLIT_LANES=split_lanes,
        SPLIT_WARPS=split_warps,
        NUM_WARPS=_MIXES_REDUCE_WARPS,
        num_warps=_MIXES_REDUCE_WARPS,
    )
    return pre, post, comb


# ===-----------------------------------------------------------------------===#
# DeepSeek V4.1 hc=4 sublayer boundary for prefill-sized batches, in one pass
# over the residual: the post-mapping, the collapse with the previous pre-mix,
# the next mixes' projection and squared sums; then a per-token finish (gates,
# Sinkhorn, the collapse RMSNorm and optional group-32 codes). The unfused path
# reads the new residual three times.
# ===-----------------------------------------------------------------------===#

_SHIFTED_BLOCK_K = 64
_SHIFTED_NUM_WARPS = 4
_SHIFTED_WARPS_M = 2
_SHIFTED_TERMS = 2
_SHIFTED_MIN_CTAS = 1024
# Above this many tokens, x and the residual streams use streaming accesses,
# which leave the collapse in cache for the finish.
_SHIFTED_STREAM_TOKENS = 2048
_SHIFTED_FINISH_WARPS = 4
_SHIFTED_FINISH_BLOCK = 1024
# Between the two bounds the unfused path, which can overlap its mixes with
# the sublayer, is faster. Decode-sized batches, at most
# SHIFTED_DECODE_MAX_TOKENS rows, are latency-bound: their launch config puts
# one K tile in each CTA and one token in each finish CTA.
SHIFTED_DECODE_MAX_TOKENS = 1536
SHIFTED_MIN_TOKENS = 4096


def _mhc_shifted_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        # Read the layer output and four streams; write four streams and the
        # collapse.
        "bytes": tokens * hidden * 2 * (1 + 4 + 4 + 1),
        "flops16": args["TERMS"] * 2 * tokens * 32 * 4 * hidden,
    }


@gluon.jit
def _mhc_shifted_stream(x, r0, r1, r2, r3, p, c0, c1, c2, c3):
    # Post-mapping of one output stream, rounded like gluon_mhc_post_gfx950:
    # post * x, then FMA over input streams 0..3.
    out = p[:, None] * x.to(gl.float32)
    out = gl.fma(c0[:, None], r0.to(gl.float32), out)
    out = gl.fma(c1[:, None], r1.to(gl.float32), out)
    out = gl.fma(c2[:, None], r2.to(gl.float32), out)
    out = gl.fma(c3[:, None], r3.to(gl.float32), out)
    return out.to(gl.bfloat16)


@gluon.jit
def _mhc_shifted_tile(
    x_raw,
    r0_raw,
    r1_raw,
    r2_raw,
    r3_raw,
    weights,
    residual_out,
    collapse,
    base,
    x_base,
    a_mask,
    p0,
    p1,
    p2,
    p3,
    q0,
    q1,
    q2,
    q3,
    c00,
    c01,
    c02,
    c03,
    c10,
    c11,
    c12,
    c13,
    c20,
    c21,
    c22,
    c23,
    c30,
    c31,
    c32,
    c33,
    acc,
    squares,
    collapse_squares,
    HIDDEN_SIZE: gl.constexpr,
    TERMS: gl.constexpr,
    a_layout: gl.constexpr,
    b_layout: gl.constexpr,
    STORE_CACHE: gl.constexpr,
):
    """Process one K tile of one row block of the shifted boundary.

    Args:
        x_raw: Sublayer output tile of the BLOCK_M rows, blocked layout.
        r0_raw, r1_raw, r2_raw, r3_raw: Old residual tiles of streams 0..3.
        weights: Shared-memory buffer of this tile's BF16 weight terms
            ``[4 * TERMS, BLOCK_K, 32]``.
        residual_out: New residual, written for the four streams at ``base``
            plus the stream offset.
        collapse: BF16 collapse ``[T, H]``, written at ``x_base``.
        base: Element offsets of stream 0 of this tile in ``residual_out``.
        x_base: Element offsets of this tile in ``collapse``.
        a_mask: Row and column mask of this tile.
        p0..p3: Post mixes of the four output streams.
        q0..q3: Previous pre mixes that collapse the four new streams.
        c00..c33: Combination mix ``c[input][output]`` of each stream pair.
        acc: Projection accumulator ``[BLOCK_M, 32]`` of the MFMA layout.
        squares: Per-lane sums of squares of the new residual.
        collapse_squares: Per-lane sums of squares of the BF16 collapse.
        HIDDEN_SIZE: H, the stride between streams.
        TERMS: Number of BF16 weight terms.
        a_layout, b_layout: MFMA operand layouts of the stream and weights.
        STORE_CACHE: Cache modifier of the residual stores.

    Returns:
        A tuple (acc, squares, collapse_squares) of the updated projection
        accumulator and the two updated per-lane sums of squares. The new
        residual and the collapse are stored as a side effect.
    """
    # One K tile: post-mapping, BF16 stores, collapse, squared sums, and the
    # projection of each new stream right after it is formed. ``weights``
    # holds this tile's [4 * TERMS, BLOCK_K, 32] terms.
    # BF16 inputs convert inside each stream's FMA chain (a shift each), so
    # no FP32 copy of the five tiles stays live across the four streams.
    x = x_raw
    r0 = r0_raw
    r1 = r1_raw
    r2 = r2_raw
    r3 = r3_raw
    n0 = _mhc_shifted_stream(x, r0, r1, r2, r3, p0, c00, c10, c20, c30)
    cdna4.buffer_store(n0, residual_out, base, mask=a_mask, cache=STORE_CACHE)
    f = n0.to(gl.float32)
    squares += f * f
    y = q0 * f
    m = gl.convert_layout(n0, a_layout)
    for term in gl.static_range(TERMS):
        acc = cdna4.mfma(m, weights.index(term).load(b_layout), acc)
    n1 = _mhc_shifted_stream(x, r0, r1, r2, r3, p1, c01, c11, c21, c31)
    cdna4.buffer_store(
        n1, residual_out, base + HIDDEN_SIZE, mask=a_mask, cache=STORE_CACHE
    )
    f = n1.to(gl.float32)
    squares += f * f
    y = gl.fma(q1, f, y)
    m = gl.convert_layout(n1, a_layout)
    for term in gl.static_range(TERMS):
        acc = cdna4.mfma(m, weights.index(TERMS + term).load(b_layout), acc)
    n2 = _mhc_shifted_stream(x, r0, r1, r2, r3, p2, c02, c12, c22, c32)
    cdna4.buffer_store(
        n2, residual_out, base + 2 * HIDDEN_SIZE, mask=a_mask, cache=STORE_CACHE
    )
    f = n2.to(gl.float32)
    squares += f * f
    y = gl.fma(q2, f, y)
    m = gl.convert_layout(n2, a_layout)
    for term in gl.static_range(TERMS):
        acc = cdna4.mfma(m, weights.index(2 * TERMS + term).load(b_layout), acc)
    n3 = _mhc_shifted_stream(x, r0, r1, r2, r3, p3, c03, c13, c23, c33)
    cdna4.buffer_store(
        n3, residual_out, base + 3 * HIDDEN_SIZE, mask=a_mask, cache=STORE_CACHE
    )
    f = n3.to(gl.float32)
    squares += f * f
    y = gl.fma(q3, f, y)
    m = gl.convert_layout(n3, a_layout)
    for term in gl.static_range(TERMS):
        acc = cdna4.mfma(m, weights.index(3 * TERMS + term).load(b_layout), acc)
    yb = y.to(gl.bfloat16)
    cdna4.buffer_store(yb, collapse, x_base, mask=a_mask)
    yf = yb.to(gl.float32)
    collapse_squares += yf * yf
    return acc, squares, collapse_squares


@gluon.jit
def _mhc_shifted_copy_weights(
    buffer, fn, w_offsets, w_mask, HIDDEN_SIZE: gl.constexpr, TERMS: gl.constexpr
):
    # Async copies of one K tile's BF16 weight terms for the four streams.
    K: gl.constexpr = 4 * HIDDEN_SIZE
    for stream in gl.static_range(4):
        for term in gl.static_range(TERMS):
            async_copy.buffer_load_to_shared(
                buffer.index(stream * TERMS + term),
                fn,
                w_offsets + term * 24 * K + stream * HIDDEN_SIZE,
                mask=w_mask,
                other=0.0,
            )
    async_copy.commit_group()


@gluon.jit(
    launch_metadata=_mhc_shifted_metadata,
    do_not_specialize=("num_tokens", "tiles_per_split"),
)
def gluon_mhc_shifted_post_pre_norm_gfx950(
    hidden_states,
    residual,
    pre_mix,
    post_mix,
    comb_mix,
    fn,
    residual_out,
    collapse,
    out_mul,
    out_sqrsum,
    out_collapse_sqrsum,
    num_tokens,
    tiles_per_split,
    HIDDEN_SIZE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    TERMS: gl.constexpr,
    WARPS_M: gl.constexpr,
    LOAD_CACHE: gl.constexpr,
    STORE_CACHE: gl.constexpr,
    SINGLE_TILE: gl.constexpr,
):
    """Post-mapping, collapse and projection partials of the shifted boundary.

    The grid is ``(splits, cdiv(num_tokens, BLOCK_M))``. A CTA handles
    ``tiles_per_split`` K tiles of BLOCK_K columns, which must be even unless
    SINGLE_TILE is set, and ``splits * tiles_per_split * BLOCK_K`` must equal
    HIDDEN_SIZE.

    Args:
        hidden_states: BF16 sublayer output ``[T, H]``.
        residual: BF16 old residual ``[T, 4, H]``.
        pre_mix: FP32 previous pre mix ``[T, 4]``.
        post_mix: FP32 post mix ``[T, 4]``.
        comb_mix: FP32 combination mix ``[T, 4, 4]``.
        fn: BF16 weight terms ``[TERMS, 24, 4 * H]``.
        residual_out: Written with the new BF16 residual ``[T, 4, H]``.
        collapse: Written with the BF16 collapse ``[T, H]``.
        out_mul: Written with FP32 projection partials ``[splits, T, 24]``.
        out_sqrsum: Written with FP32 sums of squares of the new residual
            ``[splits, T]``.
        out_collapse_sqrsum: Written with FP32 sums of squares of the
            collapse ``[splits, T]``.
        num_tokens: T.
        tiles_per_split: Even number of K tiles a split.
        HIDDEN_SIZE: H, a multiple of 2 * BLOCK_K.
        BLOCK_M: Rows a CTA, 16 * WARPS_M.
        BLOCK_K: Columns a tile.
        NUM_WARPS: Warps a CTA.
        TERMS: Number of BF16 weight terms.
        WARPS_M: MFMA warps along the rows.
        LOAD_CACHE: Cache modifier of the input loads.
        STORE_CACHE: Cache modifier of the residual stores.
        SINGLE_TILE: A CTA handles one K tile (``tiles_per_split`` is 1).
    """
    # A CTA owns BLOCK_M rows and one split of the hidden columns of all four
    # streams. Each K tile loads x and the four old streams once (blocked
    # layout, 128-byte row segments, next tile prefetched), writes the four
    # new streams and the BF16 collapse, keeps the squared sums per lane, and
    # feeds each new stream to the 24-output projection right after forming
    # it. The weight's BF16 terms ([TERMS, 24, 4H], from
    # prepare_gluon_mhc_shifted_weight_gfx950) are copied asynchronously into a
    # double LDS buffer and never occupy registers; the loop runs tile pairs so
    # the buffer indices stay static (tiles_per_split must be even). MFMA warps
    # are WARPS_M x (NUM_WARPS / WARPS_M): 16 * WARPS_M rows, one row a lane in
    # the blocked layout when 16 * WARPS_M == 8 * NUM_WARPS.
    K: gl.constexpr = 4 * HIDDEN_SIZE
    split = gl.program_id(0)
    row_block = gl.program_id(1)
    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        # WARPS_M warps along the rows and the rest along the 32 outputs:
        # BLOCK_M = 16 * WARPS_M rows, one blocked-layout row a lane when
        # BLOCK_M = 8 * NUM_WARPS.
        warps_per_cta=[WARPS_M, NUM_WARPS // WARPS_M],
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    b_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    ew_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 * 8 // BLOCK_K, BLOCK_K // 8], [NUM_WARPS, 1], [1, 0]
    )
    W_PER_LANE: gl.constexpr = 8
    w_layout: gl.constexpr = gl.BlockedLayout(
        [W_PER_LANE, 1],
        [BLOCK_K // W_PER_LANE, 64 * W_PER_LANE // BLOCK_K],
        [1, NUM_WARPS],
        [0, 1],
    )
    w_shared_layout: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, order=[0, 1])
    w_even = gl.allocate_shared_memory(
        gl.bfloat16, [4 * TERMS, BLOCK_K, 32], w_shared_layout
    )
    w_odd = gl.allocate_shared_memory(
        gl.bfloat16, [4 * TERMS, BLOCK_K, 32], w_shared_layout
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, ew_layout)

    rows = row_block * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    live = rows < num_tokens
    a_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, ew_layout))
    w_k = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, w_layout))
    w_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, w_layout))
    a_mask = live[:, None]
    w_mask = (w_cols[None, :] < 24) & (w_k[:, None] < BLOCK_K)

    # Buffer loads: masked global loads branch and wait one at a time.
    p0 = cdna4.buffer_load(post_mix, rows * 4, mask=live, other=0.0)
    p1 = cdna4.buffer_load(post_mix, rows * 4 + 1, mask=live, other=0.0)
    p2 = cdna4.buffer_load(post_mix, rows * 4 + 2, mask=live, other=0.0)
    p3 = cdna4.buffer_load(post_mix, rows * 4 + 3, mask=live, other=0.0)
    q0 = cdna4.buffer_load(pre_mix, rows * 4, mask=live, other=0.0)[:, None]
    q1 = cdna4.buffer_load(pre_mix, rows * 4 + 1, mask=live, other=0.0)[:, None]
    q2 = cdna4.buffer_load(pre_mix, rows * 4 + 2, mask=live, other=0.0)[:, None]
    q3 = cdna4.buffer_load(pre_mix, rows * 4 + 3, mask=live, other=0.0)[:, None]
    c00 = cdna4.buffer_load(comb_mix, rows * 16, mask=live, other=0.0)
    c01 = cdna4.buffer_load(comb_mix, rows * 16 + 1, mask=live, other=0.0)
    c02 = cdna4.buffer_load(comb_mix, rows * 16 + 2, mask=live, other=0.0)
    c03 = cdna4.buffer_load(comb_mix, rows * 16 + 3, mask=live, other=0.0)
    c10 = cdna4.buffer_load(comb_mix, rows * 16 + 4, mask=live, other=0.0)
    c11 = cdna4.buffer_load(comb_mix, rows * 16 + 5, mask=live, other=0.0)
    c12 = cdna4.buffer_load(comb_mix, rows * 16 + 6, mask=live, other=0.0)
    c13 = cdna4.buffer_load(comb_mix, rows * 16 + 7, mask=live, other=0.0)
    c20 = cdna4.buffer_load(comb_mix, rows * 16 + 8, mask=live, other=0.0)
    c21 = cdna4.buffer_load(comb_mix, rows * 16 + 9, mask=live, other=0.0)
    c22 = cdna4.buffer_load(comb_mix, rows * 16 + 10, mask=live, other=0.0)
    c23 = cdna4.buffer_load(comb_mix, rows * 16 + 11, mask=live, other=0.0)
    c30 = cdna4.buffer_load(comb_mix, rows * 16 + 12, mask=live, other=0.0)
    c31 = cdna4.buffer_load(comb_mix, rows * 16 + 13, mask=live, other=0.0)
    c32 = cdna4.buffer_load(comb_mix, rows * 16 + 14, mask=live, other=0.0)
    c33 = cdna4.buffer_load(comb_mix, rows * 16 + 15, mask=live, other=0.0)

    h_start = split * tiles_per_split * BLOCK_K
    x_offsets = rows[:, None] * HIDDEN_SIZE + h_start + a_k[None, :]
    r_offsets = rows[:, None] * K + h_start + a_k[None, :]
    w_offsets = w_cols[None, :] * K + h_start + w_k[:, None]

    acc = gl.zeros([BLOCK_M, 32], gl.float32, mfma_layout)
    squares = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, ew_layout)
    collapse_squares = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, ew_layout)

    _mhc_shifted_copy_weights(w_even, fn, w_offsets, w_mask, HIDDEN_SIZE, TERMS)
    x_raw = cdna4.buffer_load(hidden_states, x_offsets, mask=a_mask, cache=LOAD_CACHE)
    r0_raw = cdna4.buffer_load(residual, r_offsets, mask=a_mask, cache=LOAD_CACHE)
    r1_raw = cdna4.buffer_load(
        residual, r_offsets + HIDDEN_SIZE, mask=a_mask, cache=LOAD_CACHE
    )
    r2_raw = cdna4.buffer_load(
        residual, r_offsets + 2 * HIDDEN_SIZE, mask=a_mask, cache=LOAD_CACHE
    )
    r3_raw = cdna4.buffer_load(
        residual, r_offsets + 3 * HIDDEN_SIZE, mask=a_mask, cache=LOAD_CACHE
    )
    if SINGLE_TILE:
        async_copy.wait_group(0)
        acc, squares, collapse_squares = _mhc_shifted_tile(
            x_raw, r0_raw, r1_raw, r2_raw, r3_raw, w_even, residual_out, collapse,
            r_offsets, x_offsets, a_mask,
            p0, p1, p2, p3, q0, q1, q2, q3,
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
            acc, squares, collapse_squares,
            HIDDEN_SIZE, TERMS, a_layout, b_layout, STORE_CACHE,
        )  # fmt: skip
    # SINGLE_TILE compiles the pair loop out.
    for pair in range(0 if SINGLE_TILE else tiles_per_split // 2):
        # Even tile: its weights are in w_even; refill w_odd and prefetch the
        # odd tile's x and streams.
        offset = pair * 2 * BLOCK_K
        _mhc_shifted_copy_weights(
            w_odd, fn, w_offsets + offset + BLOCK_K, w_mask, HIDDEN_SIZE, TERMS
        )
        odd_tile_offsets = r_offsets + offset + BLOCK_K
        x_next = cdna4.buffer_load(
            hidden_states, x_offsets + offset + BLOCK_K, mask=a_mask, cache=LOAD_CACHE
        )
        r0_next = cdna4.buffer_load(
            residual, odd_tile_offsets, mask=a_mask, cache=LOAD_CACHE
        )
        r1_next = cdna4.buffer_load(
            residual, odd_tile_offsets + HIDDEN_SIZE, mask=a_mask, cache=LOAD_CACHE
        )
        r2_next = cdna4.buffer_load(
            residual, odd_tile_offsets + 2 * HIDDEN_SIZE, mask=a_mask, cache=LOAD_CACHE
        )
        r3_next = cdna4.buffer_load(
            residual, odd_tile_offsets + 3 * HIDDEN_SIZE, mask=a_mask, cache=LOAD_CACHE
        )
        async_copy.wait_group(1)
        acc, squares, collapse_squares = _mhc_shifted_tile(
            x_raw, r0_raw, r1_raw, r2_raw, r3_raw, w_even, residual_out, collapse,
            r_offsets + offset, x_offsets + offset, a_mask,
            p0, p1, p2, p3, q0, q1, q2, q3,
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
            acc, squares, collapse_squares,
            HIDDEN_SIZE, TERMS, a_layout, b_layout, STORE_CACHE,
        )  # fmt: skip
        # Odd tile: refill w_even with the next pair's even tile (masked off
        # past the end) and prefetch its x and streams.
        more = pair + 1 < tiles_per_split // 2
        _mhc_shifted_copy_weights(
            w_even,
            fn,
            w_offsets + offset + 2 * BLOCK_K,
            w_mask & more,
            HIDDEN_SIZE,
            TERMS,
        )
        next_pair_offsets = r_offsets + offset + 2 * BLOCK_K
        a_more = a_mask & more
        x_raw = cdna4.buffer_load(
            hidden_states,
            x_offsets + offset + 2 * BLOCK_K,
            mask=a_more,
            cache=LOAD_CACHE,
        )
        r0_raw = cdna4.buffer_load(
            residual, next_pair_offsets, mask=a_more, cache=LOAD_CACHE
        )
        r1_raw = cdna4.buffer_load(
            residual, next_pair_offsets + HIDDEN_SIZE, mask=a_more, cache=LOAD_CACHE
        )
        r2_raw = cdna4.buffer_load(
            residual, next_pair_offsets + 2 * HIDDEN_SIZE, mask=a_more, cache=LOAD_CACHE
        )
        r3_raw = cdna4.buffer_load(
            residual, next_pair_offsets + 3 * HIDDEN_SIZE, mask=a_more, cache=LOAD_CACHE
        )
        async_copy.wait_group(1)
        acc, squares, collapse_squares = _mhc_shifted_tile(
            x_next, r0_next, r1_next, r2_next, r3_next, w_odd, residual_out,
            collapse, odd_tile_offsets, x_offsets + offset + BLOCK_K, a_mask,
            p0, p1, p2, p3, q0, q1, q2, q3,
            c00, c01, c02, c03, c10, c11, c12, c13,
            c20, c21, c22, c23, c30, c31, c32, c33,
            acc, squares, collapse_squares,
            HIDDEN_SIZE, TERMS, a_layout, b_layout, STORE_CACHE,
        )  # fmt: skip
    async_copy.wait_group(0)

    square_sum = gl.sum(squares, axis=1)
    collapse_square_sum = gl.sum(collapse_squares, axis=1)
    out_rows = row_block * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, mfma_layout)
    )
    out_cols = gl.arange(0, 32, layout=gl.SliceLayout(0, mfma_layout))
    cdna4.buffer_store(
        acc,
        out_mul,
        (split * num_tokens + out_rows[:, None]) * 24 + out_cols[None, :],
        mask=(out_rows[:, None] < num_tokens) & (out_cols[None, :] < 24),
    )
    cdna4.buffer_store(square_sum, out_sqrsum, split * num_tokens + rows, mask=live)
    cdna4.buffer_store(
        collapse_square_sum,
        out_collapse_sqrsum,
        split * num_tokens + rows,
        mask=live,
    )


def _mhc_shifted_finish_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        # Split partials in; the collapse read and written; codes and scales.
        "bytes": tokens * (args["n_splits"] * 26 * 4 + 16 * 4 + hidden * 4)
        + (tokens * hidden * 33 // 32 if args["QUANT"] else 0),
    }


@gluon.jit(
    launch_metadata=_mhc_shifted_finish_metadata,
    do_not_specialize=("num_tokens", "n_splits"),
)
def gluon_mhc_shifted_post_pre_norm_finish_gfx950(
    projection,
    square_sum,
    hc_scale,
    hc_base,
    pre_mix,
    post_mix,
    comb_mix,
    collapse,
    collapse_square_sum,
    norm_weight,
    codes,
    scales,
    num_tokens,
    n_splits,
    HIDDEN_SIZE: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    SPLIT_REGS: gl.constexpr,
    SPLIT_LANES: gl.constexpr,
    SPLIT_WARPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    NORM_EPS: gl.constexpr,
    NORM_BLOCK: gl.constexpr,
    QUANT: gl.constexpr,
):
    """Next coefficients, collapse RMSNorm and optional FP8 codes of a boundary.

    The grid is ``cdiv(num_tokens, TOKENS)``. It sums the split partials of
    ``gluon_mhc_shifted_post_pre_norm_gfx950``, forms the gates and the
    Sinkhorn-normalized combination mix, then normalizes the collapse in place.

    Args:
        projection: FP32 projection partials ``[n_splits, T, 24]``.
        square_sum: FP32 sums of squares of the new residual ``[n_splits, T]``.
        hc_scale: FP32 next scales ``[3]``.
        hc_base: FP32 next biases ``[24]``.
        pre_mix: Written with the FP32 next pre mix ``[T, 4]``.
        post_mix: Written with the FP32 next post mix ``[T, 4]``.
        comb_mix: Written with the FP32 next combination mix ``[T, 4, 4]``.
        collapse: BF16 collapse ``[T, H]``, replaced by its RMSNorm.
        collapse_square_sum: FP32 sums of squares of the collapse
            ``[n_splits, T]``.
        norm_weight: BF16 RMSNorm weight ``[H]``.
        codes: Written with E4M3 codes ``[T, H]`` when QUANT is set.
        scales: Written with uint8 UE8M0 group-32 scales ``[T, H // 32]`` when
            QUANT is set.
        num_tokens: T.
        n_splits: Number of split partials a token.
        HIDDEN_SIZE: H.
        RMS_EPS: Epsilon of the next mixes' RMS normalization.
        HC_EPS: Epsilon of the pre-mix and Sinkhorn normalization.
        SINKHORN_ITERS: Number of Sinkhorn iterations.
        SPLIT_REGS, SPLIT_LANES, SPLIT_WARPS: Distribution of the split
            partials over registers, lanes and warps.
        NUM_WARPS: Warps a CTA.
        NORM_EPS: Epsilon of the collapse RMSNorm.
        NORM_BLOCK: Columns of one normalization pass.
        QUANT: Also write the codes and scales.
    """
    # gluon_mhc_mixes_reduce_gfx950's gates and Sinkhorn for this CTA's
    # tokens, then their collapse RMSNorm (and optional group-32 codes).
    # Sixteen lanes own one 4x4 element each of a token's coefficients; split
    # partials spread over registers, lane groups and waves. After the split
    # sum, the Sinkhorn row and column sums are two-step lane reductions.
    # Prefill keeps splits in registers (no redundant Sinkhorn work); decode
    # has many splits per token and spreads them over lanes and waves.
    TOKEN_LANES: gl.constexpr = 4 // SPLIT_LANES
    TOKEN_WARPS: gl.constexpr = NUM_WARPS // SPLIT_WARPS
    TOKENS: gl.constexpr = TOKEN_LANES * TOKEN_WARPS
    SPLIT_BLOCK: gl.constexpr = SPLIT_REGS * SPLIT_LANES * SPLIT_WARPS
    layout: gl.constexpr = gl.BlockedLayout(
        [SPLIT_REGS, 1, 1, 1],
        [SPLIT_LANES, TOKEN_LANES, 4, 4],
        [SPLIT_WARPS, TOKEN_WARPS, 1, 1],
        [3, 2, 1, 0],
    )
    matrix_layout: gl.constexpr = gl.SliceLayout(0, layout)
    splits = gl.arange(
        0,
        SPLIT_BLOCK,
        layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, layout))),
    )
    tokens = gl.program_id(0) * TOKENS + gl.arange(
        0,
        TOKENS,
        layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, layout))),
    )
    rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, layout)))
    )
    cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    )
    matrix = rows[None, None, :, None] * 4 + cols[None, None, None, :]
    token_live = (tokens < num_tokens)[None, :, None, None]

    # ``head`` covers projection columns 0..15 (pre, post and two comb rows,
    # only the first two rows are used); ``comb`` covers columns 8..23.
    head = gl.zeros([SPLIT_BLOCK, TOKENS, 4, 4], gl.float32, layout)
    comb = gl.zeros([SPLIT_BLOCK, TOKENS, 4, 4], gl.float32, layout)
    squares = gl.zeros([SPLIT_BLOCK, TOKENS, 4, 4], gl.float32, layout)
    for split_start in range(0, n_splits, SPLIT_BLOCK):
        split = (split_start + splits)[:, None, None, None]
        live = (split < n_splits) & token_live
        row = split * num_tokens + tokens[None, :, None, None]
        head += gl.load(projection + row * 24 + matrix, mask=live, other=0.0)
        comb += gl.load(projection + row * 24 + 8 + matrix, mask=live, other=0.0)
        squares += gl.load(square_sum + row + matrix * 0, mask=live, other=0.0)
    head = gl.sum(head, axis=0)
    comb = gl.sum(comb, axis=0)
    inverse_rms = gl.rsqrt(gl.sum(squares, axis=0) / (4 * HIDDEN_SIZE) + RMS_EPS)

    out_rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, matrix_layout))
    )[None, :, None]
    out_cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, matrix_layout))
    )[None, None, :]
    out_tokens = (
        gl.program_id(0) * TOKENS
        + gl.arange(
            0, TOKENS, layout=gl.SliceLayout(1, gl.SliceLayout(2, matrix_layout))
        )[:, None, None]
    )
    out_matrix = out_rows * 4 + out_cols
    out_live = out_tokens < num_tokens
    head_scale = gl.where(out_rows == 0, gl.load(hc_scale), gl.load(hc_scale + 1))
    head_base = gl.load(hc_base + out_matrix, mask=out_rows < 2, other=0.0)
    head = 1.0 / (1.0 + gl.exp(-(head * inverse_rms * head_scale + head_base)))
    gl.store(
        pre_mix + out_tokens * 4 + out_matrix,
        head + HC_EPS,
        mask=out_live & (out_rows == 0),
    )
    gl.store(
        post_mix + out_tokens * 4 + out_matrix - 4,
        head * 2.0,
        mask=out_live & (out_rows == 1),
    )

    comb = comb * inverse_rms * gl.load(hc_scale + 2) + gl.load(
        hc_base + 8 + out_matrix
    )
    # The Sinkhorn chain is latency-bound on one element per lane; dividing
    # through the hardware reciprocal (~1 ulp) instead of the IEEE division
    # sequence shortens each of its 40 steps and stays far inside the mixes'
    # tolerance.
    row_max = gl.max(comb, axis=2)
    comb = gl.exp(comb - row_max[:, :, None])
    row_sum = gl.sum(comb, axis=2)
    comb = comb * _reciprocal(row_sum)[:, :, None] + HC_EPS
    col_sum = gl.sum(comb, axis=1)
    comb = comb * _reciprocal(col_sum + HC_EPS)[:, None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=2)
        comb = comb * _reciprocal(row_sum + HC_EPS)[:, :, None]
        col_sum = gl.sum(comb, axis=1)
        comb = comb * _reciprocal(col_sum + HC_EPS)[:, None, :]
    gl.store(comb_mix + out_tokens * 16 + out_matrix, comb, mask=out_live)

    # The CTA's tokens' collapse RMSNorm (rounded like
    # gluon_mhc_apply_pre_gfx950), a [TOKENS, NORM_BLOCK] tile a pass over the
    # hidden columns.
    norm_layout: gl.constexpr = gl.BlockedLayout(
        [1, NORM_BLOCK // 64],
        [1, 64],
        [NUM_WARPS, 1],
        [1, 0],
    )
    norm_tokens = gl.program_id(0) * TOKENS + gl.arange(
        0, TOKENS, layout=gl.SliceLayout(1, norm_layout)
    )
    norm_live = norm_tokens < num_tokens
    collapse_squares = gl.zeros([TOKENS], gl.float32, gl.SliceLayout(1, norm_layout))
    for split in range(n_splits):
        collapse_squares += gl.load(
            collapse_square_sum + split * num_tokens + norm_tokens,
            mask=norm_live,
            other=0.0,
        )
    norm_scale = gl.rsqrt(collapse_squares / HIDDEN_SIZE + NORM_EPS)[:, None]
    columns = gl.arange(0, NORM_BLOCK, layout=gl.SliceLayout(0, norm_layout))
    norm_offsets = norm_tokens[:, None] * HIDDEN_SIZE + columns[None, :]
    for start in gl.static_range(0, HIDDEN_SIZE, NORM_BLOCK):
        # The last pass masks the columns past H (H need not divide by it).
        live_columns = columns + start < HIDDEN_SIZE
        live = norm_live[:, None] & live_columns[None, :]
        values = cdna4.buffer_load(collapse, norm_offsets + start, mask=live).to(
            gl.float32
        )
        weight = cdna4.buffer_load(norm_weight, columns + start, mask=live_columns).to(
            gl.float32
        )
        normed = (values * norm_scale * weight[None, :]).to(gl.bfloat16)
        cdna4.buffer_store(normed, collapse, norm_offsets + start, mask=live)
        if QUANT:
            # Group-32 E4M3 codes with UE8M0 scales of the BF16 output, rounded
            # like gluon_mhc_apply_pre_gfx950's QUANT path.
            groups = gl.reshape(normed.to(gl.float32), [TOKENS, NORM_BLOCK // 32, 32])
            amax = gl.maximum(gl.max(gl.abs(groups), 2), 1.0e-4)
            bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
            exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
            inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
            quantized = gl.convert_layout(
                gl.reshape(
                    (groups * inverse[:, :, None]).to(gl.float8e4nv),
                    [TOKENS, NORM_BLOCK],
                ),
                norm_layout,
            )
            cdna4.buffer_store(quantized, codes, norm_offsets + start, mask=live)
            scale_tokens = gl.program_id(0) * TOKENS + gl.arange(
                0, TOKENS, layout=gl.SliceLayout(1, exponent.type.layout)
            )
            scale_groups = gl.arange(
                0, NORM_BLOCK // 32, layout=gl.SliceLayout(0, exponent.type.layout)
            )
            cdna4.buffer_store(
                exponent.to(gl.uint8),
                scales,
                scale_tokens[:, None] * (HIDDEN_SIZE // 32)
                + start // 32
                + scale_groups[None, :],
                mask=(scale_tokens < num_tokens)[:, None]
                & (start // 32 + scale_groups < HIDDEN_SIZE // 32)[None, :],
            )


# Split partials of one token, summed in one masked pass without a loop:
# decode-sized boundaries have at most this many splits (H <= 8192).
_SHIFTED_TOKEN_SPLITS = 128
_SHIFTED_TOKEN_SPLITS_GL = gl.constexpr(_SHIFTED_TOKEN_SPLITS)


@gluon.constexpr_function
def _token_split_layout(num_warps):
    """Layout of a token's split partials: the splits over 8 registers, 4
    lanes and the warps, and the 4x4 coefficient block over 16 lanes, as
    gluon_mhc_pre_decode_gfx950 spreads them."""
    return gl.BlockedLayout(
        [_SHIFTED_TOKEN_SPLITS // 4 // num_warps, 1, 1],
        [4, 4, 4],
        [num_warps, 1, 1],
        [2, 1, 0],
    )


@gluon.jit
def _mhc_shifted_token_load(
    projection,
    square_sum,
    token,
    live,
    num_tokens,
    n_splits,
    NUM_WARPS: gl.constexpr,
    LOAD_CACHE: gl.constexpr,
):
    """Load one token's split partials, at most _SHIFTED_TOKEN_SPLITS splits,
    with the LOAD_CACHE modifier; nothing loads unless ``live``. Returns the
    projection's columns 0..15 and 8..23 and the squared sums as
    ``[splits, 4, 4]`` blocks for _mhc_shifted_token_mixes."""
    SPLITS: gl.constexpr = _SHIFTED_TOKEN_SPLITS_GL
    split_layout: gl.constexpr = _token_split_layout(NUM_WARPS)
    splits = gl.arange(
        0, SPLITS, layout=gl.SliceLayout(1, gl.SliceLayout(2, split_layout))
    )[:, None, None]
    split_rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, split_layout))
    )
    split_cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, split_layout))
    )
    split_matrix = split_rows[None, :, None] * 4 + split_cols[None, None, :]
    mask = (splits < n_splits) & (split_matrix >= 0) & live
    row = splits * num_tokens + token
    head = cdna4.buffer_load(
        projection, row * 24 + split_matrix, mask=mask, other=0.0, cache=LOAD_CACHE
    )
    comb = cdna4.buffer_load(
        projection, row * 24 + 8 + split_matrix, mask=mask, other=0.0, cache=LOAD_CACHE
    )
    squares = cdna4.buffer_load(
        square_sum, row + split_matrix * 0, mask=mask, other=0.0, cache=LOAD_CACHE
    )
    return head, comb, squares


@gluon.jit
def _mhc_shifted_token_mixes(
    head,
    comb,
    squares,
    hc_scale,
    hc_base,
    pre_mix,
    post_mix,
    comb_mix,
    token,
    HIDDEN_SIZE: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Sum one token's partials from _mhc_shifted_token_load and store its
    next pre, post and Sinkhorn-normalized combination mixes, with the
    arithmetic of gluon_mhc_mixes_reduce_gfx950 (the hardware reciprocal in
    the Sinkhorn divisions)."""
    matrix_layout: gl.constexpr = gl.SliceLayout(0, _token_split_layout(NUM_WARPS))
    # Row 0 of ``head`` is the pre mix and row 1 the post mix. The scales and
    # biases are buffer loads issued before the sums.
    rows = gl.arange(0, 4, layout=gl.SliceLayout(1, matrix_layout))[:, None]
    cols = gl.arange(0, 4, layout=gl.SliceLayout(0, matrix_layout))[None, :]
    matrix = rows * 4 + cols
    head_scale = cdna4.buffer_load(hc_scale, gl.where(rows == 0, 0, 1) + cols * 0)
    head_base = cdna4.buffer_load(hc_base, matrix, mask=rows < 2, other=0.0)
    comb_scale = cdna4.buffer_load(hc_scale, matrix * 0 + 2)
    comb_base = cdna4.buffer_load(hc_base, 8 + matrix)
    head = gl.sum(head, axis=0)
    comb = gl.sum(comb, axis=0)
    inverse_rms = gl.rsqrt(gl.sum(squares, axis=0) / (4 * HIDDEN_SIZE) + RMS_EPS)
    head = 1.0 / (1.0 + gl.exp(-(head * inverse_rms * head_scale + head_base)))
    gl.store(pre_mix + token * 4 + matrix, head + HC_EPS, mask=rows == 0)
    gl.store(post_mix + token * 4 + matrix - 4, head * 2.0, mask=rows == 1)

    comb = comb * inverse_rms * comb_scale + comb_base
    row_max = gl.max(comb, axis=1)
    comb = gl.exp(comb - row_max[:, None])
    row_sum = gl.sum(comb, axis=1)
    comb = comb * _reciprocal(row_sum)[:, None] + HC_EPS
    col_sum = gl.sum(comb, axis=0)
    comb = comb * _reciprocal(col_sum + HC_EPS)[None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=1)
        comb = comb * _reciprocal(row_sum + HC_EPS)[:, None]
        col_sum = gl.sum(comb, axis=0)
        comb = comb * _reciprocal(col_sum + HC_EPS)[None, :]
    gl.store(comb_mix + token * 16 + matrix, comb)


def _mhc_shifted_finish_decode_metadata(grid, kernel, args):
    """Proton metadata of the decode finish: its name and the bytes it moves
    (the split partials, the collapse read and written, codes and scales)."""
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        "bytes": tokens * (args["n_splits"] * 25 * 4 + 24 * 4 + hidden * 4)
        + (tokens * hidden * 33 // 32 if args["QUANT"] else 0),
    }


@gluon.jit(
    launch_metadata=_mhc_shifted_finish_decode_metadata,
    do_not_specialize=("num_tokens", "n_splits"),
)
def gluon_mhc_shifted_finish_decode_gfx950(
    projection,
    square_sum,
    hc_scale,
    hc_base,
    pre_mix,
    post_mix,
    comb_mix,
    collapse,
    norm_weight,
    codes,
    scales,
    num_tokens,
    n_splits,
    HIDDEN_SIZE: gl.constexpr,
    BLOCK_H: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    NORM_EPS: gl.constexpr,
    QUANT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """The finish of a decode-sized shifted boundary, one token a CTA.

    The grid is ``num_tokens``. The contract is that of
    ``gluon_mhc_shifted_post_pre_norm_finish_gfx950``, except that the
    collapse RMSNorm reads the token's whole collapse row and sums its
    squares itself.
    """
    # The collapse row and the norm weight load while the split partials are
    # summed. Each lane moves eight contiguous BF16 values.
    token = gl.program_id(0)
    hidden_layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    dims = gl.arange(0, BLOCK_H, layout=hidden_layout)
    dims_live = dims < HIDDEN_SIZE
    values = cdna4.buffer_load(collapse, token * HIDDEN_SIZE + dims, mask=dims_live)
    weight = cdna4.buffer_load(norm_weight, dims, mask=dims_live)

    head, comb, squares = _mhc_shifted_token_load(
        projection, square_sum, token, True, num_tokens, n_splits, NUM_WARPS, ""
    )

    # The collapse RMSNorm, rounded like the finish kernel's.
    collapse_values = values.to(gl.float32)
    norm_scale = gl.rsqrt(
        gl.sum(collapse_values * collapse_values, axis=0) / HIDDEN_SIZE + NORM_EPS
    )
    normed = (collapse_values * norm_scale * weight.to(gl.float32)).to(gl.bfloat16)
    cdna4.buffer_store(normed, collapse, token * HIDDEN_SIZE + dims, mask=dims_live)
    if QUANT:
        # Group-32 E4M3 codes with UE8M0 scales of the BF16 output, as the
        # finish kernel writes them.
        groups = gl.reshape(normed.to(gl.float32), [BLOCK_H // 32, 32])
        amax = gl.maximum(gl.max(gl.abs(groups), 1), 1.0e-4)
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        quantized = gl.convert_layout(
            gl.reshape((groups * inverse[:, None]).to(gl.float8e4nv), [BLOCK_H]),
            hidden_layout,
        )
        cdna4.buffer_store(quantized, codes, token * HIDDEN_SIZE + dims, mask=dims_live)
        group = gl.arange(
            0, BLOCK_H // 32, layout=gl.SliceLayout(1, groups.type.layout)
        )
        cdna4.buffer_store(
            exponent.to(gl.uint8),
            scales,
            token * (HIDDEN_SIZE // 32) + group,
            mask=group < HIDDEN_SIZE // 32,
        )

    # The next mixes once the input's stores are issued.
    _mhc_shifted_token_mixes(
        head,
        comb,
        squares,
        hc_scale,
        hc_base,
        pre_mix,
        post_mix,
        comb_mix,
        token,
        HIDDEN_SIZE,
        RMS_EPS,
        HC_EPS,
        SINKHORN_ITERS,
        NUM_WARPS,
    )


# ===-----------------------------------------------------------------------===#
# mega_mhc: a decode-sized shifted boundary in one launch, as distributed
# split tiles. The 16-token blocks are split over H; a block's splits run
# on one XCD (CTA b goes to XCD b % 8), so they exchange partials through its
# L2. Wave (g, s) owns residual stream s of group g's columns. A split
# publishes its partials, counts itself in, and waits until all the block's
# splits are in; split s then runs the gates of the block's tokens s,
# s + SPLIT, ..., and every split normalizes its own columns.
# ===-----------------------------------------------------------------------===#

_MEGA_MHC_STREAM = gl.constexpr(cdna4.CachePolicy(nontemporal=True))
# (most rows, SPLIT, G, NC, residual store, PAIR) for H = 5120, without and
# with FP8 codes: a block's splits fill one XCD's 32 CUs at most once. PAIR
# takes the normalization off the gate splits; it pays where the gates and
# the normalization (with codes) are both long.
_MEGA_MHC_CONFIGS = (
    (128, 32, 1, 5, "nt", True),
    (256, 16, 1, 5, ".wt", True),
    (384, 10, 1, 8, ".wt", False),
    (512, 8, 1, 4, ".wt", False),
    (768, 5, 2, 4, ".wt", False),
)
_MEGA_MHC_FP8_CONFIGS = (
    (128, 32, 1, 5, "nt", True),
    (256, 16, 1, 5, ".wt", True),
    (384, 10, 1, 4, ".wt", True),
    (512, 8, 1, 4, ".wt", False),
    (768, 5, 2, 4, ".wt", False),
)
_MEGA_MHC_MAX_TOKENS = 768
_MEGA_MHC_COUNTERS: dict[torch.device, torch.Tensor] = {}
_MEGA_MHC_COUNTERS_REGION: Callable[[], AbstractContextManager[object]] = nullcontext


@gluon.jit
def _mega_mhc_poll(counter):
    """Load the arrival counter at device scope (sc1).

    A volatile load would bypass the L2 where the arrivals land; a
    workgroup-scope one can keep reading a stale L1 line.
    """
    return gl.inline_asm(
        "global_load_dword $0, $1, $2 sc1\ns_waitcnt vmcnt(0)",
        "=v,v,s",
        [0, counter],
        gl.int32,
        is_pure=False,
    )


@gluon.jit
def _quad_sum(x):
    """Sum x over a lane's quad (lanes 4 k .. 4 k + 3), in every lane."""
    return gl.inline_asm_elementwise(
        "s_nop 1\n"
        + "v_add_f32_dpp $0, $1, $1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n"
        + "s_nop 1\n"
        + "v_add_f32_dpp $0, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "=&v,v",
        [x],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _stride4_sum(x):
    """Sum x over lanes l, l + 4, l + 8, l + 12 of a row of 16, in every
    lane."""
    return gl.inline_asm_elementwise(
        "s_nop 1\n"
        + "v_add_f32_dpp $0, $1, $1 row_ror:4 row_mask:0xf bank_mask:0xf\n"
        + "s_nop 1\n"
        + "v_add_f32_dpp $0, $0, $0 row_ror:8 row_mask:0xf bank_mask:0xf",
        "=&v,v",
        [x],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.constexpr_function
def _mega_mhc_split_pad(split):
    """The split count padded to a power of two, at least 4."""
    if split > 16:
        return 32
    elif split > 8:
        return 16
    elif split > 4:
        return 8
    else:
        return 4


@gluon.jit
def _mega_mhc_store_residual(value, residual_out, offsets, mask, CACHE: gl.constexpr):
    """Store new residual values with the configured cache policy: "nt" as a
    nontemporal stream, else the given buffer-store cache modifier."""
    if CACHE == "nt":
        cdna4.buffer.store(
            value,
            cdna4.buffer.make_buffer_descriptor(residual_out, 0x7FFFFFFE),
            offsets,
            mask=mask,
            cache_policy=_MEGA_MHC_STREAM,
        )
    else:
        cdna4.buffer_store(value, residual_out, offsets, mask=mask, cache=CACHE)


def _mega_mhc_metadata(grid, kernel, args):
    """Proton metadata of mega_mhc: its name and the bytes it moves (the
    residual streams and sublayer output, every block's projection weight,
    and the codes and scales)."""
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        "bytes": tokens * hidden * 22
        + 24 * 4 * hidden * 2 * triton.cdiv(tokens, 16)
        + (tokens * hidden * 33 // 32 if args["QUANT"] else 0),
    }


@gluon.jit(launch_metadata=_mega_mhc_metadata, do_not_specialize=("num_tokens",))
def gluon_mega_mhc_gfx950(
    num_tokens,
    residual,
    hidden_states,
    post_mix,
    comb_mix,
    weight,
    pre_mix,
    residual_out,
    x,
    codes,
    scales,
    partials,
    collapse_squares,
    counters,
    hc_scale,
    hc_base,
    next_pre,
    next_post,
    next_comb,
    norm_weight,
    HIDDEN_SIZE: gl.constexpr,
    SPLIT: gl.constexpr,
    G: gl.constexpr,
    NC: gl.constexpr,
    ITERS: gl.constexpr,
    RESIDUAL_CACHE: gl.constexpr,
    PAIR: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    NORM_EPS: gl.constexpr,
    QUANT: gl.constexpr,
):
    """One decode-sized shifted boundary: the contract of
    ``launch_gluon_mhc_shifted_post_pre_norm_gfx950``.

    The grid is 8 * SPLIT * ceil(blocks / 8) CTAs of 4 * G waves, and all
    of a block's splits must be resident at once. ``weight`` is the packed
    projection of ``prepare_gluon_mhc_shifted_weight_gfx950``. ``partials``
    ``[SPLIT, T, 32]`` and ``collapse_squares`` ``[SPLIT, ceil(T / 32) * 32]``
    are scratch;
    ``counters`` (a block's arrival count in its low 8 bits, its generation
    above) start and end each launch with no arrivals.
    """
    H: gl.constexpr = HIDDEN_SIZE
    BM: gl.constexpr = 16
    B: gl.constexpr = 4 * G
    HPG: gl.constexpr = ITERS * NC * 32
    gl.static_assert(H == SPLIT * G * HPG)
    NCP: gl.constexpr = 4 if NC <= 4 else 8
    SPLIT_P: gl.constexpr = _mega_mhc_split_pad(SPLIT)
    # PAIR: split s < GS runs the gates of tokens s, s + GS, ... and split
    # s + GS normalizes split s's columns besides its own. Else split s runs
    # the gates of tokens s, s + SPLIT, ... and normalizes its own columns.
    GS: gl.constexpr = SPLIT // 2 if PAIR else SPLIT
    TG: gl.constexpr = (BM + GS - 1) // GS
    bid = gl.program_id(0)
    j = bid // 8
    split = j % SPLIT
    block = (j // SPLIT) * 8 + bid % 8
    if block * BM >= num_tokens:
        return
    begin = split * (G * HPG)
    tok0 = block * BM

    # [group, stream (wave), input stream (registers), token, column]; lane =
    # 4 * token + column / 8, eight columns a lane.
    L5: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4, 1, 8], [1, 1, 1, 16, 4], [G, 4, 1, 1, 1], [4, 3, 2, 1, 0]
    )
    C4: gl.constexpr = gl.SliceLayout(2, L5)
    OLD: gl.constexpr = gl.SliceLayout(1, L5)
    MF: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=False, warps_per_cta=[B, 1, 1]
    )
    A_L: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=MF, k_width=8)
    B_L: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MF, k_width=8)
    # The collapse: [chunk, group, input stream, token, column]; wave w of a
    # group holds chunks w and w + 4.
    CLC: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4, 1, 8], [1, 1, 1, 16, 4], [4, G, 1, 1, 1], [4, 3, 2, 1, 0]
    )
    CL: gl.constexpr = gl.SliceLayout(2, CLC)
    SH: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [3, 2, 1, 0])
    SH3: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [2, 1, 0])

    S4: gl.constexpr = gl.SliceLayout(3, C4)
    gg = gl.arange(0, G, layout=gl.SliceLayout(1, gl.SliceLayout(2, S4)))
    gg = gg[:, None, None, None]
    st = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, S4)))
    st = st[None, :, None, None]
    rr = gl.arange(0, BM, layout=gl.SliceLayout(0, gl.SliceLayout(1, S4)))
    rr = rr[None, None, :, None]
    cc = gl.arange(
        0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, C4)))
    )
    cc = cc[None, None, None, :]
    tok = tok0 + rr
    live = (tok < num_tokens) & (st < 4) & (gg < G)
    gcol = begin + gg * HPG + cc
    stream_offsets = tok * (4 * H) + st * H + gcol
    input_offsets = tok * H + gcol + st * 0

    S5: gl.constexpr = gl.SliceLayout(4, L5)
    m_g = gl.arange(
        0, G, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, S5)))
    )
    m_s = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, S5)))
    )
    m_h = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, S5)))
    )
    m_t = gl.arange(
        0, BM, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, S5)))
    )
    m_g = m_g[:, None, None, None, None]
    m_s = m_s[None, :, None, None, None]
    m_h = m_h[None, None, :, None, None]
    m_tok = tok0 + m_t[None, None, None, :, None]

    a_b = gl.arange(0, B, layout=gl.SliceLayout(1, gl.SliceLayout(2, A_L)))[
        :, None, None
    ]
    a_row = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, A_L)))
    a_k = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, A_L)))
    a_row = a_row[None, :, None]
    a_k = a_k[None, None, :]
    a_off = (
        (a_b // 4) * (HPG // 32 * 6144)
        + (a_b % 4) * 1536
        + (a_k // 8) * 128
        + a_row * 8
        + (a_k % 8)
    )

    # Loads in the order of use: the residual streams and the sublayer output,
    # the mixes, then the projection weights. Masked lanes read zero.
    rs = ()
    xs = ()
    for c in gl.static_range(NC):
        rs = rs + (cdna4.buffer_load(residual, stream_offsets + c * 32, mask=live),)
        xs = xs + (cdna4.buffer_load(hidden_states, input_offsets + c * 32, mask=live),)
    post = cdna4.buffer_load(post_mix, tok * 4 + st + gg * 0, mask=live)
    comb = cdna4.buffer_load(
        comb_mix,
        m_tok * 16 + m_h * 4 + m_s + m_g * 0,
        mask=(m_tok < num_tokens) & (m_h < 4) & (m_s < 4) & (m_g < G),
    )
    fn = ()
    for c in gl.static_range(NC):
        for op in gl.static_range(3):
            fn = fn + (
                cdna4.buffer_load(weight, (begin // 32 + c) * 6144 + op * 512 + a_off),
            )

    S3: gl.constexpr = gl.SliceLayout(3, CL)
    x_c = gl.arange(0, NCP, layout=gl.SliceLayout(1, gl.SliceLayout(2, S3)))
    x_g = gl.arange(0, G, layout=gl.SliceLayout(0, gl.SliceLayout(2, S3)))
    x_r = gl.arange(0, BM, layout=gl.SliceLayout(0, gl.SliceLayout(1, S3)))
    x_j = gl.arange(
        0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, CL)))
    )
    x_c = x_c[:, None, None, None]
    x_g = x_g[None, :, None, None]
    x_tok = tok0 + x_r[None, None, :, None]
    x_live = (x_tok < num_tokens) & (x_c < NC) & (x_g < G)
    x_col = begin + x_g * HPG + x_c * 32 + x_j[None, None, None, :]
    P5: gl.constexpr = gl.SliceLayout(4, CLC)
    p_h = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, P5)))
    )
    p_t = gl.arange(
        0, BM, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, P5)))
    )
    p_h = p_h[None, None, :, None, None]
    p_tok = tok0 + p_t[None, None, None, :, None]
    pre = cdna4.buffer_load(
        pre_mix, p_tok * 4 + p_h, mask=(p_tok < num_tokens) & (p_h < 4)
    )

    old_s = gl.allocate_shared_memory(gl.bfloat16, [NCP * G, 4, BM, 32], SH)
    new_s = gl.allocate_shared_memory(gl.bfloat16, [NCP * B, BM, 32], SH3)
    acc0 = gl.zeros([B, 16, BM], gl.float32, MF)
    acc1 = gl.zeros([B, 16, BM], gl.float32, MF)
    sq_r = gl.zeros([G, 4, BM, 32], gl.float32, C4)
    sq_x = gl.zeros([NCP, G, BM], gl.float32, S3)
    news = ()
    xcs = ()
    for it in gl.static_range(ITERS):
        cur_r = rs
        cur_x = xs
        if it > 0:
            fn = ()
            for c in gl.static_range(NC):
                for op in gl.static_range(3):
                    chunk = begin // 32 + it * NC + c
                    fn = fn + (
                        cdna4.buffer_load(weight, chunk * 6144 + op * 512 + a_off),
                    )
        cur_fn = fn
        if it + 1 < ITERS:
            rs = ()
            xs = ()
            for c in gl.static_range(NC):
                off = ((it + 1) * NC + c) * 32
                rs = rs + (
                    cdna4.buffer_load(residual, stream_offsets + off, mask=live),
                )
                xs = xs + (
                    cdna4.buffer_load(hidden_states, input_offsets + off, mask=live),
                )
        if it > 0:
            gl.barrier()
        # Post: a wave needs its group's four old streams of its rows.
        for c in gl.static_range(NC):
            old_s.slice(c * G, G, 0).store(cur_r[c])
        gl.barrier()
        for c in gl.static_range(NC):
            old = old_s.slice(c * G, G, 0).load(OLD)
            mixed = gl.sum(comb * gl.expand_dims(old, 1).to(gl.float32), axis=2)
            new = (cur_x[c].to(gl.float32) * post + mixed).to(gl.bfloat16)
            if ITERS == 1:
                news = news + (new,)
            else:
                _mega_mhc_store_residual(
                    new,
                    residual_out,
                    stream_offsets + (it * NC + c) * 32,
                    live,
                    RESIDUAL_CACHE,
                )
            newf = new.to(gl.float32)
            sq_r += newf * newf
            new_s.slice(c * B, B, 0).store(gl.reshape(new, [B, BM, 32]))
        gl.barrier()
        # The collapse with the previous pre, kept for the normalization.
        streams = new_s.reshape([NCP, G, 4, BM, 32]).load(CLC).to(gl.float32)
        xc = gl.where(x_live, gl.sum(streams * pre, axis=2).to(gl.bfloat16), 0.0)
        xcs = xcs + (xc,)
        if PAIR:
            if split < GS:
                # Staged for the partner split's normalization.
                cdna4.buffer_store(xc, x, x_tok * H + x_col + it * NC * 32, mask=x_live)
        xcf = xc.to(gl.float32)
        sq_x += gl.sum(xcf * xcf, axis=3)
        # Projection: wave (g, s) multiplies stream s's [32, 16] tiles.
        for c in gl.static_range(NC):
            b = new_s.slice(c * B, B, 0).permute((0, 2, 1)).load(B_L)
            acc0 = cdna4.mfma(cur_fn[3 * c], b, acc0)
            acc0 = cdna4.mfma(cur_fn[3 * c + 1], b, acc0)
            acc1 = cdna4.mfma(cur_fn[3 * c + 2], b, acc1)

    # Partials [split, token, 32]: 0-15 combination logits, 16-19 pre, 20-23
    # post (operand 2's high and low halves), 24 residual squares, 25 collapse
    # squares. Every wave writes its sums to LDS, and each thread adds the
    # waves' values of two slots.
    RED: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    red = gl.allocate_shared_memory(gl.float32, [B, BM, 32], RED)
    red.slice(0, 16, 2).permute((0, 2, 1)).store(acc0)
    folded = gl.sum(gl.reshape(acc1, [B, 2, 8, BM]), axis=1)
    red.slice(16, 8, 2).permute((0, 2, 1)).store(folded)
    red.slice(24, 1, 2).store(gl.reshape(gl.sum(sq_r, axis=3), [B, BM, 1]))
    sq_w = gl.sum(gl.reshape(sq_x, [NCP // 4, 4, G, BM]), axis=0)
    red.slice(25, 1, 2).store(gl.reshape(gl.permute(sq_w, (1, 0, 2)), [B, BM, 1]))
    gl.barrier()
    RL: gl.constexpr = gl.BlockedLayout([B, 1, 2], [1, 16, 4], [1, 1, B], [2, 1, 0])
    psum = gl.sum(red.load(RL), axis=0)
    PSL: gl.constexpr = gl.SliceLayout(0, RL)
    q_tok = tok0 + gl.arange(0, BM, layout=gl.SliceLayout(1, PSL))[:, None]
    q_slot = gl.arange(0, 32, layout=gl.SliceLayout(0, PSL))[None, :]
    q_live = q_tok < num_tokens
    # Rows of whole 128-byte lines: the blocks of one XCD (8 apart) never
    # share a line, so no CU can cache another block's squares before they
    # land.
    sq_stride = (num_tokens + 31) // 32 * 32
    gl.store(partials + (split * num_tokens + q_tok) * 32 + q_slot, psum, mask=q_live)
    gl.store(
        collapse_squares + split * sq_stride + q_tok + q_slot * 0,
        psum,
        mask=q_live & (q_slot == 25),
    )

    # Publish: every wave's stores land, then one arrival.
    _extern.release_wait_vmem()
    gl.barrier()
    counter = counters + block * 32
    arrived = gl.atomic_add(counter, 1, sem="relaxed", scope="gpu")
    if ITERS == 1:
        # The new residual has no consumer here: stored after the arrival, so
        # the publishing wait covers only the partials.
        for c in gl.static_range(NC):
            _mega_mhc_store_residual(
                news[c], residual_out, stream_offsets + c * 32, live, RESIDUAL_CACHE
            )
    norm = ()
    for it in gl.static_range(ITERS):
        norm = norm + (
            cdna4.buffer_load(
                norm_weight, x_col + it * NC * 32 + x_tok * 0, mask=x_live
            ),
        )
    # The gate constants, before the wait.
    GL: gl.constexpr = gl.BlockedLayout([1, 1, 1], [4, 4, 4], [B, 1, 1], [2, 1, 0])
    gk = gl.arange(0, TG, layout=gl.SliceLayout(1, gl.SliceLayout(2, GL)))[
        :, None, None
    ]
    gr = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, GL)))[None, :, None]
    gc = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, GL)))[None, None, :]
    pre_scale = cdna4.buffer_load(hc_scale, gc * 0)
    post_scale = cdna4.buffer_load(hc_scale, gc * 0 + 1)
    comb_scale = cdna4.buffer_load(hc_scale, gr * 0 + gc * 0 + 2)
    pre_base = cdna4.buffer_load(hc_base, gc)
    post_base = cdna4.buffer_load(hc_base, 4 + gc)
    comb_base = cdna4.buffer_load(hc_base, 8 + gr * 4 + gc)

    # The last split re-arms the counter (arrivals back to zero, generation
    # + 1); the others wait until all arrived or the generation moved.
    if (arrived & 255) == SPLIT - 1:
        gl.atomic_add(counter, 256 - SPLIT, sem="relaxed", scope="gpu")
    else:
        seen = _mega_mhc_poll(counter)
        while ((seen & 255) != SPLIT) & ((seen >> 8) == (arrived >> 8)):
            _extern.sleep_one()
            seen = _mega_mhc_poll(counter)

    # Split s runs the gates of tokens s, s + SPLIT, ... from every split's 32
    # slots of them (the waves repeat the sum over splits).
    gate = (split < GS) & (split < BM) & (tok0 + split < num_tokens)
    GP: gl.constexpr = gl.BlockedLayout(
        [SPLIT_P // 8 if SPLIT_P >= 8 else 1, 1, 4],
        [8 if SPLIT_P >= 8 else SPLIT_P, 1, 8 if SPLIT_P >= 8 else 64 // SPLIT_P],
        [1, TG if B >= TG else B, B // TG if B >= TG else 1],
        [2, 1, 0],
    )
    gp_s = gl.arange(0, SPLIT_P, layout=gl.SliceLayout(1, gl.SliceLayout(2, GP)))
    gp_k = gl.arange(0, TG, layout=gl.SliceLayout(0, gl.SliceLayout(2, GP)))
    gp_l = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, GP)))
    gp_s = gp_s[:, None, None]
    gp_t = split + gp_k[None, :, None] * GS
    gparts = cdna4.buffer_load(
        partials,
        (gp_s * num_tokens + tok0 + gp_t) * 32 + gp_l[None, None, :],
        mask=(gp_s < SPLIT) & (gp_t < BM) & (tok0 + gp_t < num_tokens),
    )
    # The block's collapse squares [token, split]: lane 4 * token + split
    # group, as the collapse rows.
    SQ: gl.constexpr = gl.BlockedLayout([1, SPLIT_P // 4], [16, 4], [B, 1], [1, 0])
    qt = tok0 + gl.arange(0, BM, layout=gl.SliceLayout(1, SQ))[:, None]
    qs = gl.arange(0, SPLIT_P, layout=gl.SliceLayout(0, SQ))[None, :]
    squares = cdna4.buffer_load(
        collapse_squares, qs * sq_stride + qt, mask=(qt < num_tokens) & (qs < SPLIT)
    )
    partner = (split >= GS) & (split - GS < GS)
    p_col = x_col - GS * (G * HPG)
    staged = ()
    p_norm = ()
    if PAIR:
        p_live = x_live & partner
        for it in gl.static_range(ITERS):
            staged = staged + (
                cdna4.buffer_load(x, x_tok * H + p_col + it * NC * 32, mask=p_live),
            )
            p_norm = p_norm + (
                cdna4.buffer_load(
                    norm_weight, p_col + it * NC * 32 + x_tok * 0, mask=p_live
                ),
            )
    if gate:
        tot_s = gl.allocate_shared_memory(
            gl.float32, [TG, 32], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
        tot_s.store(gl.sum(gparts, axis=0))
        gl.barrier()
        tot = tot_s.reshape([TG, 8, 4])
        g_t = split + gk * GS
        g_tok = tok0 + g_t
        g_ok = (g_t < BM) & (g_tok < num_tokens)
        sums = tot.slice(6, 1, 1).load(GL)
        sum_r = gl.sum(gl.where(gc == 0, sums, 0.0), axis=2, keep_dims=True)
        inverse_rms = gl.rsqrt(sum_r / (4 * H) + RMS_EPS)
        head = tot.slice(4, 1, 1).load(GL) * inverse_rms * pre_scale + pre_base
        tail = tot.slice(5, 1, 1).load(GL) * inverse_rms * post_scale + post_base
        gl.store(
            next_pre + g_tok * 4 + gc,
            _reciprocal(1.0 + gl.exp(-head)) + HC_EPS,
            mask=g_ok,
        )
        gl.store(
            next_post + g_tok * 4 + gc,
            2.0 * _reciprocal(1.0 + gl.exp(-tail)),
            mask=g_ok,
        )
        m = tot.slice(0, 4, 1).load(GL) * inverse_rms * comb_scale + comb_base
        m = gl.exp(m - gl.max(m, axis=2, keep_dims=True))
        m = m * _reciprocal(gl.sum(m, axis=2, keep_dims=True)) + HC_EPS
        # A normalization's epsilon rides in the sum: e = m + HC_EPS / 4,
        # formed with m (one FMA) off the chain of dependent steps.
        # A lane holds one entry: lane = 16 token + 4 row + column, so a row
        # sum is a quad's and a column sum one of lanes 4 apart (DPP).
        r = _reciprocal(gl.sum(m, axis=1, keep_dims=True) + HC_EPS)
        e = m * r + HC_EPS * 0.25
        m = m * r
        for _ in gl.static_range(1, SINKHORN_ITERS):
            r = _reciprocal(_quad_sum(e))
            e = m * r + HC_EPS * 0.25
            m = m * r
            r = _reciprocal(_stride4_sum(e))
            e = m * r + HC_EPS * 0.25
            m = m * r
        gl.store(next_comb + g_tok * 16 + gr * 4 + gc, m, mask=g_ok)
    if PAIR:
        if split >= GS:
            rstd = gl.rsqrt(gl.sum(squares, axis=1) / H + NORM_EPS)
            rstd = gl.convert_layout(rstd, gl.SliceLayout(0, gl.SliceLayout(1, S3)))
            rstd = rstd[None, None, :, None]
            _mega_mhc_normalize(
                xcs,
                norm,
                rstd,
                x,
                codes,
                scales,
                x_tok,
                x_col,
                x_live,
                begin,
                tok0,
                num_tokens,
                H,
                NC,
                NCP,
                G,
                HPG,
                BM,
                ITERS,
                S3,
                QUANT,
            )
            if partner:
                _mega_mhc_normalize(
                    staged,
                    p_norm,
                    rstd,
                    x,
                    codes,
                    scales,
                    x_tok,
                    p_col,
                    x_live,
                    begin - GS * (G * HPG),
                    tok0,
                    num_tokens,
                    H,
                    NC,
                    NCP,
                    G,
                    HPG,
                    BM,
                    ITERS,
                    S3,
                    QUANT,
                )
    else:
        rstd = gl.rsqrt(gl.sum(squares, axis=1) / H + NORM_EPS)
        rstd = gl.convert_layout(rstd, gl.SliceLayout(0, gl.SliceLayout(1, S3)))
        rstd = rstd[None, None, :, None]
        _mega_mhc_normalize(
            xcs,
            norm,
            rstd,
            x,
            codes,
            scales,
            x_tok,
            x_col,
            x_live,
            begin,
            tok0,
            num_tokens,
            H,
            NC,
            NCP,
            G,
            HPG,
            BM,
            ITERS,
            S3,
            QUANT,
        )


@gluon.jit
def _mega_mhc_normalize(
    values,
    weights,
    rstd,
    x,
    codes,
    scales,
    x_tok,
    x_col,
    x_live,
    begin,
    tok0,
    num_tokens,
    H: gl.constexpr,
    NC: gl.constexpr,
    NCP: gl.constexpr,
    G: gl.constexpr,
    HPG: gl.constexpr,
    BM: gl.constexpr,
    ITERS: gl.constexpr,
    S3: gl.constexpr,
    QUANT: gl.constexpr,
):
    """Store the RMSNorm of a split's collapse columns and, with QUANT, their
    group-32 E4M3 codes and UE8M0 scales."""
    for it in gl.static_range(ITERS):
        out = values[it].to(gl.float32) * rstd * weights[it].to(gl.float32)
        out = out.to(gl.bfloat16)
        offsets = x_tok * H + x_col + it * NC * 32
        cdna4.buffer_store(out, x, offsets, mask=x_live)
        if QUANT:
            # Group-32 E4M3 codes with UE8M0 scales, as the finish kernels.
            outf = out.to(gl.float32)
            amax = gl.maximum(gl.max(gl.abs(outf), axis=3), 1.0e-4)
            bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
            exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
            # 1 / 2 ** (exponent - 127) is exact: its exponent field is
            # 254 - exponent.
            inverse = ((254 - exponent) << 23).to(gl.float32, bitcast=True)
            quantized = (outf * inverse[:, :, :, None]).to(gl.float8e4nv)
            cdna4.buffer_store(quantized, codes, offsets, mask=x_live)
            s_c = gl.arange(0, NCP, layout=gl.SliceLayout(1, gl.SliceLayout(2, S3)))
            s_g = gl.arange(0, G, layout=gl.SliceLayout(0, gl.SliceLayout(2, S3)))
            s_t = tok0 + gl.arange(
                0, BM, layout=gl.SliceLayout(0, gl.SliceLayout(1, S3))
            )
            s_c = s_c[:, None, None]
            s_g = s_g[None, :, None]
            s_t = s_t[None, None, :]
            group = (begin + s_g * HPG + (it * NC + s_c) * 32) // 32
            gl.store(
                scales + s_t * (H // 32) + group,
                exponent.to(gl.uint8),
                mask=(s_t < num_tokens) & (s_c < NC) & (s_g < G),
            )


class _MegaMhcConfig(NamedTuple):
    """A row range's mega_mhc launch: splits over H, wave groups, column
    chunks a pass, passes, the residual store's cache policy, and PAIR."""

    split: int
    groups: int
    chunks: int
    iters: int
    cache: str
    pair: bool


def _mega_mhc_config(
    tokens: int, hidden_size: int, quantize: bool, device: torch.device
) -> _MegaMhcConfig | None:
    """Return the launch configuration of mega_mhc, or None where the device
    or the shape has none."""
    if hidden_size != 5120 or tokens > _MEGA_MHC_MAX_TOKENS:
        return None
    # Eight XCDs of 32 CUs: a block's splits all resident on one XCD.
    if torch.cuda.get_device_properties(device).multi_processor_count != 256:
        return None
    configs = _MEGA_MHC_FP8_CONFIGS if quantize else _MEGA_MHC_CONFIGS
    for most, split, groups, chunks, cache, pair in configs:
        if tokens <= most:
            iters = hidden_size // (split * groups * chunks * 32)
            return _MegaMhcConfig(split, groups, chunks, iters, cache, pair)
    return None


def set_mega_mhc_counters_region(
    region: Callable[[], AbstractContextManager[object]],
) -> None:
    """Allocate mega_mhc's arrival counters inside ``region()``.

    The counters are process-wide and keep their values across launches, so a
    runtime that releases memory passes a scope that preserves their storage,
    before the first decode.

    Args:
        region: Zero-argument factory returning the context manager entered
            when the counters are first allocated.
    """
    global _MEGA_MHC_COUNTERS_REGION
    _MEGA_MHC_COUNTERS_REGION = region


def _mega_mhc_counters(device: torch.device) -> torch.Tensor | None:
    """Return the device's mega_mhc arrival counters, else None.

    They are allocated once, at the first eager launch, inside the region
    set_mega_mhc_counters_region registered; a capture before it gets None
    and takes the two-kernel join.
    """
    counters = _MEGA_MHC_COUNTERS.get(device)
    if counters is None and not torch.cuda.is_current_stream_capturing():
        # A block's counter, 32 ints apart; every launch leaves them as found.
        with _MEGA_MHC_COUNTERS_REGION():
            counters = torch.zeros(
                (triton.cdiv(_MEGA_MHC_MAX_TOKENS, 16) * 32,),
                dtype=torch.int32,
                device=device,
            )
        _MEGA_MHC_COUNTERS[device] = counters
    return counters


def _pack_mega_mhc_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack the two BF16 weight terms as MFMA operands, combination rows
    first: [H / 32, stream, operand, lane, 8], operand 2 holding the pre and
    post rows' high and low halves; a lane's eight values are an MFMA A
    operand."""
    hidden = weight.shape[1] // 4
    weight = torch.cat([weight[8:], weight[:8]])
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    hi = hi.view(24, 4, hidden)
    lo = lo.view(24, 4, hidden)
    operands = torch.stack([hi[:16], lo[:16], torch.cat([hi[16:], lo[16:]])])
    return operands.view(3, 16, 4, hidden // 32, 4, 8).permute(3, 2, 0, 4, 1, 5)


def prepare_gluon_mhc_shifted_weight_gfx950(weight: torch.Tensor) -> torch.Tensor:
    """Split an FP32 mixer into the shifted boundary's BF16 weight terms.

    Args:
        weight: Contiguous FP32 mixing projection ``[24, 4 * H]``.

    Returns:
        BF16 ``[4, 24, 4 * H]``: the rounded weight and the rounded remainder
        (their sum keeps 16 significant bits of each FP32 weight), then the
        same two terms packed for mega_mhc.
    """
    if weight.dim() != 2 or weight.shape[0] != 24 or weight.dtype != torch.float32:
        raise ValueError("GFX950 shifted mHC boundary needs an FP32 [24, 4 * H] mixer")
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    packed = _pack_mega_mhc_weight(weight).reshape(2, 24, weight.shape[1])
    return torch.cat((torch.stack((hi, lo)), packed)).contiguous()


def _mhc_shifted_splits(num_tokens: int, k_tiles: int, block_m: int) -> int:
    """Return the smallest split count that reaches the CTA target.

    Each split must hold an even number of K tiles. When no valid count
    reaches the target, return the largest valid count.
    """
    row_blocks = triton.cdiv(num_tokens, block_m)
    divisors = [
        d for d in range(1, k_tiles + 1) if k_tiles % d == 0 and k_tiles // d % 2 == 0
    ]
    return next(
        (d for d in divisors if row_blocks * d >= _SHIFTED_MIN_CTAS), divisors[-1]
    )


def launch_gluon_mhc_shifted_post_pre_norm_gfx950(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    weight_terms: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: torch.Tensor,
    norm_eps: float,
    quantize: bool,
) -> tuple[torch.Tensor, ...]:
    """Fuse the hc=4 post-mapping, shifted input RMSNorm and next mixes.

    All tensors must be contiguous and on one device. ``residual`` is
    ``[T, 4, H]`` with H a positive multiple of 128 and fewer than 2**31
    elements. Unsupported inputs raise ``ValueError``.

    Args:
        hidden_states: BF16 sublayer output ``[T, H]``.
        residual: BF16 residual streams before that sublayer ``[T, 4, H]``.
        pre: FP32 previous pre-mix ``[T, 4]`` that collapses the new streams.
        post: FP32 sublayer output mix ``[T, 4]``.
        comb: FP32 residual mix ``[T, 4, 4]`` indexed [input, output].
        weight_terms: BF16 next mixing projection terms ``[4, 24, 4 * H]``
            from ``prepare_gluon_mhc_shifted_weight_gfx950``.
        scale: FP32 next pre/post/combination scales ``[3]``.
        base: FP32 next mixing biases ``[24]``.
        rms_eps: Epsilon of the next mixes' residual RMS normalization.
        hc_eps: Epsilon of the pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: BF16 input RMSNorm weight ``[H]``.
        norm_eps: Input RMSNorm epsilon.
        quantize: Also return group-32 E4M3 codes ``[T, H]`` and uint8 UE8M0
            scales ``[T, H // 32]`` of the normalized input.

    Returns:
        One tuple. Its first five elements are the new BF16 residual
        ``[T, 4, H]``, the BF16 normalized input ``[T, H]``, and the FP32 next
        pre ``[T, 4]``, post ``[T, 4]`` and combination ``[T, 4, 4]``. When
        ``quantize`` is set, it has seven elements: the E4M3 codes
        ``[T, H]`` and the uint8 UE8M0 scales ``[T, H // 32]`` follow.
    """
    tokens, hc_mult, hidden_size = residual.shape
    if hc_mult != 4 or hidden_size % (2 * _SHIFTED_BLOCK_K):
        raise ValueError(
            "GFX950 shifted mHC boundary requires [T, 4, H] with H % 128 == 0"
        )
    if weight_terms.shape != (2 * _SHIFTED_TERMS, 24, 4 * hidden_size):
        raise ValueError(
            "GFX950 shifted mHC boundary needs the prepared BF16 weight terms"
        )
    tensors = (
        hidden_states,
        residual,
        pre,
        post,
        comb,
        weight_terms,
        scale,
        base,
        norm_weight,
    )
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("GFX950 shifted mHC boundary tensors must be contiguous")
    if any(tensor.device != residual.device for tensor in tensors):
        raise ValueError("GFX950 shifted mHC boundary tensors must share a device")
    if residual.numel() >= 2**31:
        raise ValueError("GFX950 shifted mHC boundary exceeds 32-bit buffer offsets")
    device = residual.device
    residual_out = torch.empty_like(residual)
    x = torch.empty_like(hidden_states)
    next_pre = torch.empty((tokens, 4), device=device, dtype=torch.float32)
    next_post = torch.empty_like(next_pre)
    next_comb = torch.empty((tokens, 4, 4), device=device, dtype=torch.float32)
    codes = scales = x
    if quantize:
        codes = torch.empty(
            (tokens, hidden_size), dtype=torch.float8_e4m3fn, device=device
        )
        scales = torch.empty(
            (tokens, hidden_size // 32), dtype=torch.uint8, device=device
        )
    outputs = (residual_out, x, next_pre, next_post, next_comb)
    if quantize:
        outputs += (codes, scales)
    if tokens == 0:
        return outputs
    config = _mega_mhc_config(tokens, hidden_size, quantize, device)
    counters = _mega_mhc_counters(device) if config is not None else None
    if counters is not None:
        gluon_mega_mhc_gfx950[(8 * config.split * triton.cdiv(tokens, 128),)](
            tokens,
            residual,
            hidden_states,
            post,
            comb,
            weight_terms[_SHIFTED_TERMS:],
            pre,
            residual_out,
            x,
            codes,
            scales,
            torch.empty((config.split, tokens, 32), device=device, dtype=torch.float32),
            torch.empty(
                (config.split, triton.cdiv(tokens, 32) * 32),
                device=device,
                dtype=torch.float32,
            ),
            counters,
            scale,
            base,
            next_pre,
            next_post,
            next_comb,
            norm_weight,
            HIDDEN_SIZE=hidden_size,
            SPLIT=config.split,
            G=config.groups,
            NC=config.chunks,
            ITERS=config.iters,
            RESIDUAL_CACHE=config.cache,
            PAIR=config.pair,
            RMS_EPS=rms_eps,
            HC_EPS=hc_eps,
            SINKHORN_ITERS=sinkhorn_iters,
            NORM_EPS=norm_eps,
            QUANT=quantize,
            num_warps=4 * config.groups,
            **_extern.extern_compile_options(),
        )
        return outputs
    weight_terms = weight_terms[:_SHIFTED_TERMS]
    k_tiles = hidden_size // _SHIFTED_BLOCK_K
    block_m = 16 * _SHIFTED_WARPS_M
    # The decode finish sums a token's split partials in one pass.
    decode = tokens <= SHIFTED_DECODE_MAX_TOKENS and k_tiles <= _SHIFTED_TOKEN_SPLITS
    splits = k_tiles if decode else _mhc_shifted_splits(tokens, k_tiles, block_m)
    projection = torch.empty((splits, tokens, 24), device=device, dtype=torch.float32)
    square_sum = torch.empty((splits, tokens), device=device, dtype=torch.float32)
    collapse_square_sum = torch.empty_like(square_sum)
    cache = ".cs" if tokens > _SHIFTED_STREAM_TOKENS else ""
    gluon_mhc_shifted_post_pre_norm_gfx950[(splits, triton.cdiv(tokens, block_m))](
        hidden_states,
        residual,
        pre,
        post,
        comb,
        weight_terms,
        residual_out,
        x,
        projection,
        square_sum,
        collapse_square_sum,
        tokens,
        k_tiles // splits,
        HIDDEN_SIZE=hidden_size,
        BLOCK_M=block_m,
        BLOCK_K=_SHIFTED_BLOCK_K,
        NUM_WARPS=_SHIFTED_NUM_WARPS,
        TERMS=_SHIFTED_TERMS,
        WARPS_M=_SHIFTED_WARPS_M,
        LOAD_CACHE=cache,
        STORE_CACHE=cache,
        SINGLE_TILE=decode,
        num_warps=_SHIFTED_NUM_WARPS,
    )
    if decode:
        gluon_mhc_shifted_finish_decode_gfx950[(tokens,)](
            projection,
            square_sum,
            scale,
            base,
            next_pre,
            next_post,
            next_comb,
            x,
            norm_weight,
            codes,
            scales,
            tokens,
            splits,
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            RMS_EPS=rms_eps,
            HC_EPS=hc_eps,
            SINKHORN_ITERS=sinkhorn_iters,
            NORM_EPS=norm_eps,
            QUANT=quantize,
            NUM_WARPS=_SHIFTED_FINISH_WARPS,
            num_warps=_SHIFTED_FINISH_WARPS,
        )
        return outputs
    # Split partials spread over four lanes: four tokens a CTA.
    gluon_mhc_shifted_post_pre_norm_finish_gfx950[(triton.cdiv(tokens, 4),)](
        projection,
        square_sum,
        scale,
        base,
        next_pre,
        next_post,
        next_comb,
        x,
        collapse_square_sum,
        norm_weight,
        codes,
        scales,
        tokens,
        splits,
        HIDDEN_SIZE=hidden_size,
        RMS_EPS=rms_eps,
        HC_EPS=hc_eps,
        SINKHORN_ITERS=sinkhorn_iters,
        SPLIT_REGS=8,
        SPLIT_LANES=4,
        SPLIT_WARPS=1,
        NUM_WARPS=_SHIFTED_FINISH_WARPS,
        NORM_EPS=norm_eps,
        NORM_BLOCK=_SHIFTED_FINISH_BLOCK,
        QUANT=quantize,
        num_warps=_SHIFTED_FINISH_WARPS,
    )
    return outputs


# ===-----------------------------------------------------------------------===#
# hc=4 pre-mapping of decode-sized batches (GLM-5.3-Flash): the mixes
# projection above, then one CTA per token that sums the partials, forms the
# pre/post/combination coefficients, collapses the streams and applies
# RMSNorm, optionally also writing group-128 FP8 codes of the layer input.
# The kernel boundary between the two launches is cheaper on gfx950 than a
# device-scope grid barrier inside one launch.
# ===-----------------------------------------------------------------------===#

_DECODE_NUM_WARPS = 4


def _mhc_pre_decode_metadata(grid, kernel, args):
    tokens = args["num_tokens"]
    hidden = args["HIDDEN_SIZE"]
    return {
        "name": kernel.name,
        # Read the streams and partials, write the layer input (and codes).
        "bytes": tokens * hidden * (8 + 2 + (1 if args["QUANT"] else 0))
        + args["n_splits"] * tokens * 25 * 4,
        "flops32": tokens * hidden * (8 + (4 if args["NORM"] else 0)),
    }


@gluon.jit(
    launch_metadata=_mhc_pre_decode_metadata,
    do_not_specialize=("num_tokens", "n_splits"),
)
def gluon_mhc_pre_decode_gfx950(
    residual,
    projection,
    square_sum,
    hc_scale,
    hc_base,
    norm_weight,
    layer_input,
    post_mix,
    comb_mix,
    codes,
    scales,
    num_tokens,
    n_splits,
    HIDDEN_SIZE: gl.constexpr,
    BLOCK_H: gl.constexpr,
    RMS_EPS: gl.constexpr,
    HC_EPS: gl.constexpr,
    SINKHORN_ITERS: gl.constexpr,
    NORM: gl.constexpr,
    NORM_EPS: gl.constexpr,
    QUANT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # One token per CTA so RMSNorm reduces in one pass. Each lane moves eight
    # contiguous BF16 values (16-byte accesses) of a stream; the streams and
    # the norm weight load while the partials are summed.
    token = gl.program_id(0)
    hidden_layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    dims = gl.arange(0, BLOCK_H, layout=hidden_layout)
    dims_live = dims < HIDDEN_SIZE
    stream_base = token * (4 * HIDDEN_SIZE) + dims
    s0 = cdna4.buffer_load(residual, stream_base, mask=dims_live)
    s1 = cdna4.buffer_load(residual, stream_base + HIDDEN_SIZE, mask=dims_live)
    s2 = cdna4.buffer_load(residual, stream_base + 2 * HIDDEN_SIZE, mask=dims_live)
    s3 = cdna4.buffer_load(residual, stream_base + 3 * HIDDEN_SIZE, mask=dims_live)
    if NORM:
        weight = cdna4.buffer_load(norm_weight, dims, mask=dims_live)

    # The partials' 4x4 blocks (projection columns 0..15 and 8..23, and the
    # squared sum) spread the splits over registers, lane groups and waves,
    # as gluon_mhc_mixes_reduce_gfx950 does for decode.
    SPLIT_REGS: gl.constexpr = 8
    SPLIT_LANES: gl.constexpr = 4
    SPLIT_BLOCK: gl.constexpr = SPLIT_REGS * SPLIT_LANES * NUM_WARPS
    split_layout: gl.constexpr = gl.BlockedLayout(
        [SPLIT_REGS, 1, 1], [SPLIT_LANES, 4, 4], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    matrix_layout: gl.constexpr = gl.SliceLayout(0, split_layout)
    splits = gl.arange(
        0, SPLIT_BLOCK, layout=gl.SliceLayout(1, gl.SliceLayout(2, split_layout))
    )
    split_rows = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, split_layout))
    )
    split_cols = gl.arange(
        0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, split_layout))
    )
    split_matrix = split_rows[None, :, None] * 4 + split_cols[None, None, :]
    head = gl.zeros([SPLIT_BLOCK, 4, 4], gl.float32, split_layout)
    comb = gl.zeros([SPLIT_BLOCK, 4, 4], gl.float32, split_layout)
    squares = gl.zeros([SPLIT_BLOCK, 4, 4], gl.float32, split_layout)
    for split_start in range(0, n_splits, SPLIT_BLOCK):
        split = (split_start + splits)[:, None, None]
        live = (split < n_splits) & (split_matrix >= 0)
        row = split * num_tokens + token
        head += cdna4.buffer_load(projection, row * 24 + split_matrix, mask=live)
        comb += cdna4.buffer_load(projection, row * 24 + 8 + split_matrix, mask=live)
        squares += cdna4.buffer_load(square_sum, row + split_matrix * 0, mask=live)
    head = gl.sum(head, axis=0)
    comb = gl.sum(comb, axis=0)
    inverse_rms = gl.rsqrt(gl.sum(squares, axis=0) / (4 * HIDDEN_SIZE) + RMS_EPS)

    # Row 0 of ``head`` is the pre mix and row 1 the post mix.
    rows = gl.arange(0, 4, layout=gl.SliceLayout(1, matrix_layout))[:, None]
    cols = gl.arange(0, 4, layout=gl.SliceLayout(0, matrix_layout))[None, :]
    matrix = rows * 4 + cols
    head_scale = gl.where(rows == 0, gl.load(hc_scale), gl.load(hc_scale + 1))
    head_base = gl.load(hc_base + matrix, mask=rows < 2, other=0.0)
    head = 1.0 / (1.0 + gl.exp(-(head * inverse_rms * head_scale + head_base)))
    gl.store(
        post_mix + token * 4 + matrix - 4, head * 2.0, mask=(rows == 1) & (cols < 4)
    )
    pre = gl.where(rows == 0, head + HC_EPS, 0.0)
    pre0 = gl.sum(gl.sum(gl.where(cols == 0, pre, 0.0), axis=1), axis=0)
    pre1 = gl.sum(gl.sum(gl.where(cols == 1, pre, 0.0), axis=1), axis=0)
    pre2 = gl.sum(gl.sum(gl.where(cols == 2, pre, 0.0), axis=1), axis=0)
    pre3 = gl.sum(gl.sum(gl.where(cols == 3, pre, 0.0), axis=1), axis=0)

    # The weighted stream sum is rounded to BF16 before RMSNorm reads it, as
    # in the unfused path.
    acc = pre0 * s0.to(gl.float32)
    acc += pre1 * s1.to(gl.float32)
    acc += pre2 * s2.to(gl.float32)
    acc += pre3 * s3.to(gl.float32)
    values = acc.to(gl.bfloat16)
    if NORM:
        normed = values.to(gl.float32)
        variance = gl.sum(normed * normed, axis=0) / HIDDEN_SIZE
        values = (normed * gl.rsqrt(variance + NORM_EPS) * weight.to(gl.float32)).to(
            gl.bfloat16
        )
    cdna4.buffer_store(values, layer_input, token * HIDDEN_SIZE + dims, mask=dims_live)
    if QUANT:
        # Group-128 E4M3 codes and FP32 scales of the BF16 output, the token
        # group quantizer's reciprocal form: scale max(amax, 1e-10) / 448 and
        # codes clamp(x * (1 / scale)).
        groups = gl.reshape(values.to(gl.float32), [BLOCK_H // 128, 128])
        amax = gl.max(gl.abs(groups), axis=1)
        scale = gl.maximum(amax, 1e-10) / 448.0
        inverse = 1.0 / scale
        quantized = gl.minimum(gl.maximum(groups * inverse[:, None], -448.0), 448.0)
        quantized = gl.convert_layout(
            gl.reshape(quantized.to(gl.float8e4nv), [BLOCK_H]), hidden_layout
        )
        cdna4.buffer_store(quantized, codes, token * HIDDEN_SIZE + dims, mask=dims_live)
        group = gl.arange(
            0, BLOCK_H // 128, layout=gl.SliceLayout(1, groups.type.layout)
        )
        cdna4.buffer_store(
            scale,
            scales,
            token * (HIDDEN_SIZE // 128) + group,
            mask=group < HIDDEN_SIZE // 128,
        )

    # The combination's Sinkhorn chain runs once the layer input's stores are
    # issued. It is latency-bound on one element per lane: divide through the
    # hardware reciprocal (~1 ulp), as gluon_mhc_mixes_reduce_gfx950 does.
    comb = comb * inverse_rms * gl.load(hc_scale + 2) + gl.load(hc_base + 8 + matrix)
    row_max = gl.max(comb, axis=1)
    comb = gl.exp(comb - row_max[:, None])
    row_sum = gl.sum(comb, axis=1)
    comb = comb * _reciprocal(row_sum)[:, None] + HC_EPS
    col_sum = gl.sum(comb, axis=0)
    comb = comb * _reciprocal(col_sum + HC_EPS)[None, :]
    for _ in gl.static_range(1, SINKHORN_ITERS):
        row_sum = gl.sum(comb, axis=1)
        comb = comb * _reciprocal(row_sum + HC_EPS)[:, None]
        col_sum = gl.sum(comb, axis=0)
        comb = comb * _reciprocal(col_sum + HC_EPS)[None, :]
    gl.store(comb_mix + token * 16 + matrix, comb)


def _mhc_pre_decode_splits(num_tokens: int, k_tiles: int) -> int:
    """Projection K splits for the decode pre-mapping. Up to 128 tokens, the
    most splits up to 128 that divide the K tiles: measured on MI355X at
    hidden 4096, 128 splits (two K tiles a CTA) beat the mixes heuristic's
    256 up to 64 tokens, because each token's CTA then sums half the
    partials. Larger batches keep the heuristic's count."""
    if num_tokens > 128:
        return _mhc_mixes_config(num_tokens, k_tiles)[2]
    return max(d for d in range(1, 129) if k_tiles % d == 0)


def launch_gluon_mhc_pre_decode_gfx950(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    quantize: bool,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run the hc=4 mHC pre-mapping in two launches: the mixes projection,
    then one CTA per token for the coefficients, the stream collapse and the
    optional RMSNorm and FP8 codes.

    Args:
        residual: Contiguous BF16 residual streams ``[..., 4, H]`` with ``H``
            a multiple of 128 (the FP8 groups and the projection's K tiles).
        fn: Contiguous FP32 mixing projection ``[24, 4 * H]``.
        hc_scale: FP32 pre/post/combination scales ``[3]``.
        hc_base: FP32 mixing biases ``[24]``.
        rms_eps: Epsilon of the residual RMS normalization.
        hc_eps: Epsilon of the pre mix and the Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: Optional BF16 or FP32 RMSNorm weight ``[H]`` applied to
            the BF16-rounded stream collapse.
        norm_eps: RMSNorm epsilon, given together with ``norm_weight``.
        quantize: Also return the layer input's group-128 E4M3 codes
            ``[tokens, H]`` and FP32 scales ``[tokens, H / 128]``, the token
            group quantizer's reciprocal form (``GroupFp8Rows``).

    Returns:
        BF16 layer input ``[..., H]``, FP32 post mix ``[..., 4, 1]`` and
        combination ``[..., 4, 4]`` indexed [input, output], plus the codes
        and scales when ``quantize`` is set.
    """
    if (norm_weight is None) != (norm_eps is None):
        raise ValueError("norm_weight and norm_eps must be provided together")
    hidden_size = residual.shape[-1]
    if residual.shape[-2] != 4 or hidden_size % 128:
        raise ValueError(
            "GFX950 mHC decode pre requires [..., 4, H] with H a multiple of 128"
        )
    if residual.dtype != torch.bfloat16 or fn.dtype != torch.float32:
        raise ValueError("GFX950 mHC decode pre requires BF16 streams and FP32 fn")
    if (
        fn.shape != (24, 4 * hidden_size)
        or hc_scale.shape != (3,)
        or hc_base.shape != (24,)
    ):
        raise ValueError("GFX950 mHC decode pre projection/scale/base shapes")
    if norm_weight is not None and norm_weight.shape != (hidden_size,):
        raise ValueError("GFX950 mHC decode pre norm weight shape mismatch")
    if sinkhorn_iters < 1:
        raise ValueError("GFX950 mHC decode pre needs a Sinkhorn iteration")
    tensors = (residual, fn, hc_scale, hc_base) + (
        () if norm_weight is None else (norm_weight,)
    )
    if not all(t.is_contiguous() and t.device == residual.device for t in tensors):
        raise ValueError("GFX950 mHC decode pre tensors must be contiguous, colocated")
    # Buffer offsets are 32-bit; the streams are the largest buffer.
    if residual.numel() >= 2**31:
        raise ValueError("GFX950 mHC decode pre exceeds 32-bit buffer offsets")
    outer_shape = residual.shape[:-2]
    num_tokens = residual.numel() // (4 * hidden_size)
    device = residual.device
    layer_input = residual.new_empty((num_tokens, hidden_size))
    post = torch.empty((num_tokens, 4), device=device, dtype=torch.float32)
    comb = torch.empty((num_tokens, 16), device=device, dtype=torch.float32)
    codes = scales = layer_input
    if quantize:
        codes = torch.empty(
            (num_tokens, hidden_size), device=device, dtype=torch.float8_e4m3fn
        )
        scales = torch.empty(
            (num_tokens, hidden_size // 128), device=device, dtype=torch.float32
        )
    if num_tokens:
        streams = residual.view(num_tokens, 4, hidden_size)
        k_tiles = 4 * hidden_size // _MIXES_BLOCK_K
        block_m, num_warps, _ = _mhc_mixes_config(num_tokens, k_tiles)
        projection, square_sum = _launch_mhc_mixes_project(
            streams,
            fn,
            block_m,
            num_warps,
            _mhc_pre_decode_splits(num_tokens, k_tiles),
        )
        norm = norm_weight is not None
        gluon_mhc_pre_decode_gfx950[(num_tokens,)](
            streams,
            projection,
            square_sum,
            hc_scale,
            hc_base,
            norm_weight if norm else fn,
            layer_input,
            post,
            comb,
            codes,
            scales,
            num_tokens,
            projection.shape[0],
            HIDDEN_SIZE=hidden_size,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            RMS_EPS=rms_eps,
            HC_EPS=hc_eps,
            SINKHORN_ITERS=sinkhorn_iters,
            NORM=norm,
            NORM_EPS=norm_eps if norm else 0.0,
            QUANT=quantize,
            NUM_WARPS=_DECODE_NUM_WARPS,
            num_warps=_DECODE_NUM_WARPS,
        )
    outputs = (
        layer_input.view(*outer_shape, hidden_size),
        post.view(*outer_shape, 4, 1),
        comb.view(*outer_shape, 4, 4),
    )
    return (*outputs, codes, scales) if quantize else outputs
