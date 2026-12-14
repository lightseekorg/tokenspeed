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

"""TileKernels adapters for Ascend 950."""

import torch
from tile_kernels.quant import norm_forward_and_per_token_cast, per_token_cast
from tile_kernels.transform import apply_rotary


def ascend_tile_rmsnorm_fp8_group32(x, weight, eps, *, scale_layout, return_normalized):
    """Read strided Q rows, returning BF16 rows, FP8 codes and UE8M0 scales."""
    if x.ndim != 2 or x.stride(-1) != 1 or eps <= 0 or weight.dtype != x.dtype:
        raise ValueError(
            "Expected BF16 rows with unit inner stride, BF16 weight and positive epsilon"
        )
    if scale_layout not in ("canonical", "packed_int16"):
        raise ValueError(f"Unsupported Ascend scale layout {scale_layout!r}")
    packed = scale_layout == "packed_int16"
    (codes, scales), normalized, _, _ = norm_forward_and_per_token_cast(
        x,
        weight,
        eps,
        "e4m3",
        32,
        round_sf=True,
        use_tma_aligned_col_major_sf=packed,
        use_packed_ue8m0=True,
        with_out_bf16=return_normalized,
    )
    return normalized, codes, scales if packed else scales.view(torch.uint8)


def ascend_tile_index_query_rope_quant(
    query,
    head_weights,
    positions,
    cos_sin_cache,
    weight_scale,
    output_dtype,
    num_live_rows,
):
    """Rotate index Q and return row-major E2M1 codes and per-32 UE8M0 scales."""
    if query.ndim != 3 or query.shape[2] != 128 or query.dtype != torch.bfloat16:
        raise ValueError("Index Q must be BF16 [tokens, heads, 128]")
    if head_weights.shape != query.shape[:2] or head_weights.dtype != torch.bfloat16:
        raise ValueError("Index weights must be BF16 [tokens, heads]")
    if positions.shape != query.shape[:1] or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Index positions must be integer [tokens]")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.size(1) != 64
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError(
            "Index Q requires an FP32 cosine/sine table with 64 contiguous columns"
        )
    if any(t.device != query.device for t in (head_weights, positions, cos_sin_cache)):
        raise ValueError(
            "Index Q and its weights, positions and frequencies must share a device"
        )
    if output_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Index weight output must be BF16 or FP32")
    if num_live_rows is not None and (
        num_live_rows.numel() != 1
        or num_live_rows.dtype != torch.int64
        or num_live_rows.device != query.device
    ):
        raise ValueError("num_live_rows must be one int64 on the query device")
    tokens, heads, _ = query.shape
    # apply_rotary writes in place. The caller may share the projection with
    # other windows, and per_token_cast needs contiguous channels in each row.
    values = query.clone(memory_format=torch.contiguous_format)
    weights = (head_weights * weight_scale).to(output_dtype)
    if tokens == 0:
        return (
            query.new_empty((0, heads, 64), dtype=torch.uint8),
            query.new_empty((0, heads), dtype=torch.int32),
        ), weights
    positions = positions.clamp_min(0)
    if num_live_rows is not None:
        padded = torch.arange(tokens, device=query.device) >= num_live_rows
        positions = positions.masked_fill(padded, 0)
    apply_rotary(
        values[..., -64:],
        cos_sin_cache,
        positions=positions,
        interleaved=True,
    )
    data, scales = per_token_cast(
        values.view(tokens, heads * 128),
        "e2m1",
        32,
        round_sf=True,
        use_packed_ue8m0=True,
    )
    data = data.view(torch.uint8).view(tokens, heads, 64)
    scales = scales.view(torch.int32).view(tokens, heads)
    if num_live_rows is not None:
        # Ascend masked_fill accepts int8; zero has the same packed bytes.
        data.view(torch.int8).masked_fill_(padded[:, None, None], 0)
        scales.masked_fill_(padded[:, None], 0x01010101)
        weights.masked_fill_(padded[:, None], 0)
    return (data, scales), weights
