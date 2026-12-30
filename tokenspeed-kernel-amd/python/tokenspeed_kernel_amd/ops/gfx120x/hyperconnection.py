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

"""Qwen4 gated hyper-connection mix on RDNA4.

Three launches replace two GEMMs and two epilogues. The down projection is
split along K, so enough programs stream its weight at once at any row count;
a second launch sums the splits and applies the scale, SiLU and inject
epilogue. The up projection gates and averages the branches behind its WMMA,
so the ``[rows, 4 * H]`` gate never reaches memory.
"""

import torch
from tokenspeed_kernel_amd._triton import tl, triton

__all__ = ["launch_triton_hyperconnection_mix_gfx120x"]

# One tiling for every row count, swept from 1 to 4096 rows on cold weights
# (81 rotating pairs, 0.7 GB, as in one Qwen4-35B-A3B step). The reduction
# shares the tiles: one-row programs (nine waves per row) are 0.5 us faster at
# few rows but 12 us slower near 227 rows, just below 2048 waves.
_SPLITS = 4
_BLOCK_M = 32
_BLOCK_N = 64
_BLOCK_H = 32
_BLOCK_K = 256
_NUM_WARPS = 4


def _down_launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    m, n, k = args["rows"], args["N"], args["K"]
    return {
        "name": kernel.name,
        "flops16": 2 * m * n * k,
        "bytes": 2 * (m * k + n * k) + 4 * m * n * args["SPLITS"],
    }


def _reduce_launch_metadata(grid, kernel, args):
    """Expose the split sums, the scale and the SiLU to Proton."""
    m, n = args["rows"], args["N"]
    return {
        "name": kernel.name,
        "flops32": m * (n * args["SPLITS"] + 2 * args["R"]),
        "bytes": 4 * m * n * args["SPLITS"] + 2 * m * n,
    }


def _up_launch_metadata(grid, kernel, args):
    """Expose the up projection and the gated branch mean to Proton."""
    m, r, wide = args["rows"], args["R"], args["HC"] * args["H"]
    return {
        "name": kernel.name,
        "flops16": 2 * m * r * wide,
        "flops32": 3 * m * wide,
        "bytes": 2 * (m * r + wide * r + m * wide + m * args["H"]),
    }


# Row offsets grow with the token count: each kernel advances its base
# pointers to its row tile in int64 once and stays in int32 inside the tile.
@triton.jit(launch_metadata=_down_launch_metadata, do_not_specialize=["rows"])
def triton_hyperconnection_mix_gfx120x(
    x_ptr,
    weight_ptr,
    partial_ptr,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Down projection: store one tile's FP32 sum of one K split of
    ``x @ weight.T``."""
    split = tl.program_id(1)
    first_row = tl.program_id(2) * BLOCK_M
    x_ptr += first_row.to(tl.int64) * K
    partial_ptr += (split.to(tl.int64) * rows + first_row) * N
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = split * (K // SPLITS) + tl.arange(0, BLOCK_K)
    row_mask = (offs_m < rows - first_row)[:, None]
    column_mask = offs_n < N
    x_tile = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    weight_tile = weight_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k in range(0, K // SPLITS, BLOCK_K):
        x = tl.load(x_tile + k, mask=row_mask, other=0.0)
        weight = tl.load(weight_tile + k, mask=column_mask[:, None], other=0.0)
        acc = tl.dot(x, weight.T, acc)
    tl.store(
        partial_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=row_mask & column_mask[None, :],
    )


@triton.jit(launch_metadata=_reduce_launch_metadata, do_not_specialize=["rows"])
def triton_hyperconnection_mix_reduce_gfx120x(
    partial_ptr,
    activated_ptr,
    inject_ptr,
    projection_scale,
    rows,
    N: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sum a tile's splits in order and round to the input dtype as a GEMM
    would, then write the scaled SiLU of the first ``R`` columns and the
    scaled inject logits after them."""
    first_row = tl.program_id(1) * BLOCK_M
    partial_ptr += first_row.to(tl.int64) * N
    activated_ptr += first_row.to(tl.int64) * R
    inject_ptr += first_row.to(tl.int64) * HC
    split_stride = rows.to(tl.int64) * N
    offs_n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N))[None, :]
    offs_m = tl.arange(0, BLOCK_M)[:, None]
    mask = (offs_m < rows - first_row) & (offs_n < N)
    tile = offs_m * N + offs_n
    acc = tl.load(partial_ptr + tile, mask=mask, other=0.0)
    for _ in tl.static_range(1, SPLITS):
        partial_ptr += split_stride
        acc += tl.load(partial_ptr + tile, mask=mask, other=0.0)
    projected = acc.to(activated_ptr.dtype.element_ty)
    value = projected.to(tl.float32) * projection_scale
    tl.store(
        activated_ptr + offs_m * R + offs_n,
        value * tl.sigmoid(value),
        mask=mask & (offs_n < R),
    )
    if N > R:
        tl.store(
            inject_ptr + offs_m * HC + offs_n - R, value, mask=mask & (offs_n >= R)
        )


@triton.jit(launch_metadata=_up_launch_metadata, do_not_specialize=["rows"])
def triton_hyperconnection_mix_up_gfx120x(
    activated_ptr,
    weight_ptr,
    normalized_ptr,
    out_ptr,
    rows,
    H: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute the gate logits of ``BLOCK_H`` hidden columns of every branch,
    round them as a GEMM would, and store the mean of the gated branches."""
    first_row = tl.program_id(1) * BLOCK_M
    activated_ptr += first_row.to(tl.int64) * R
    normalized_ptr += first_row.to(tl.int64) * (HC * H)
    out_ptr += first_row.to(tl.int64) * H
    offs_h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_m = tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, R)
    mask = (offs_m < rows - first_row)[:, None]
    activated = tl.load(
        activated_ptr + offs_m[:, None] * R + offs_r[None, :], mask=mask, other=0.0
    )
    mixed = tl.zeros([BLOCK_M, BLOCK_H], dtype=tl.float32)
    for branch in tl.static_range(HC):
        columns = branch * H + offs_h
        weight = tl.load(weight_ptr + columns[:, None] * R + offs_r[None, :])
        gate = tl.dot(activated, weight.T).to(out_ptr.dtype.element_ty)
        value = tl.load(
            normalized_ptr + offs_m[:, None] * (HC * H) + columns[None, :],
            mask=mask,
            other=0.0,
        )
        mixed += tl.sigmoid(gate.to(tl.float32)) * value.to(tl.float32)
    tl.store(out_ptr + offs_m[:, None] * H + offs_h[None, :], mixed / HC, mask=mask)


def launch_triton_hyperconnection_mix_gfx120x(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mix normalized hyper-connection branches.

    Args:
        normalized: Contiguous BF16 branches ``[rows, hc_count * hidden_size]``,
            that width a multiple of 1024.
        projection_weight: Contiguous fused down/inject weight
            ``[stored_rows, hc_count * hidden_size]``. Rows from
            ``projection_rows`` on are padding and never read.
        up_weight: Contiguous weight ``[hc_count * hidden_size, lowrank]``.
        hc_count: Number of branches.
        hidden_size: Width of one branch, a multiple of 32.
        lowrank: Rank of the mix gate bottleneck, a power of two.
        projection_rows: ``lowrank``, or ``lowrank + hc_count`` with inject logits.
        projection_scale: Scale of the down and inject projections.

    Returns:
        BF16 mixed ``[rows, hidden_size]`` and inject logits
        ``[rows, hc_count]`` (``None`` without inject rows).
    """
    rows, wide = normalized.shape
    tensors = (normalized, projection_weight, up_weight)
    if (
        any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in tensors)
        or wide % (_SPLITS * _BLOCK_K)
        or hidden_size % _BLOCK_H
        or lowrank & (lowrank - 1)
    ):
        raise ValueError(
            "The gfx120x hyper-connection mix requires contiguous BF16 tensors, a "
            f"wide dimension divisible by {_SPLITS * _BLOCK_K}, a hidden size "
            f"divisible by {_BLOCK_H} and a power-of-two rank"
        )
    partial = normalized.new_empty(
        (_SPLITS, rows, projection_rows), dtype=torch.float32
    )
    activated = normalized.new_empty((rows, lowrank))
    inject = (
        normalized.new_empty((rows, hc_count)) if projection_rows > lowrank else None
    )
    mixed = normalized.new_empty((rows, hidden_size))
    row_tiles = triton.cdiv(rows, _BLOCK_M)
    column_tiles = triton.cdiv(projection_rows, _BLOCK_N)
    triton_hyperconnection_mix_gfx120x[(column_tiles, _SPLITS, row_tiles)](
        normalized,
        projection_weight,
        partial,
        rows,
        K=wide,
        N=projection_rows,
        SPLITS=_SPLITS,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
    )
    triton_hyperconnection_mix_reduce_gfx120x[(column_tiles, row_tiles)](
        partial,
        activated,
        activated if inject is None else inject,
        projection_scale,
        rows,
        N=projection_rows,
        R=lowrank,
        HC=hc_count,
        SPLITS=_SPLITS,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        num_warps=_NUM_WARPS,
    )
    triton_hyperconnection_mix_up_gfx120x[(hidden_size // _BLOCK_H, row_tiles)](
        activated,
        up_weight,
        normalized,
        mixed,
        rows,
        H=hidden_size,
        R=lowrank,
        HC=hc_count,
        BLOCK_M=_BLOCK_M,
        BLOCK_H=_BLOCK_H,
        num_warps=_NUM_WARPS,
    )
    return mixed, inject
