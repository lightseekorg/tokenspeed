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

"""DeepSeek V4.1 in-place interleaved RoPE for GFX950."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

_NUM_WARPS = 4

__all__ = ["launch_gluon_dsv41_rope_inplace_gfx950"]


def _rope_metadata(grid, kernel, args):
    rows = grid[0] * args["heads"]
    return {
        "name": kernel.name,
        # Each row's rotated values are read and written in place.
        "bytes": 2 * rows * args["ROTARY_DIM"] * args["x"].element_size(),
    }


@gluon.jit(
    launch_metadata=_rope_metadata,
    do_not_specialize=("x_token_stride", "x_head_stride", "heads"),
)
def gluon_dsv41_rope_inplace_gfx950(
    x,
    positions,
    cos_sin,
    weights,
    x_token_stride,
    x_head_stride,
    heads,
    weight_token_stride,
    weight_head_stride,
    weight_scale,
    POSITION_STRIDE: gl.constexpr,
    COS_SIN_STRIDE: gl.constexpr,
    ROTARY_DIM: gl.constexpr,
    MAX_POSITIONS: gl.constexpr,
    PAIRS: gl.constexpr,
    HEADS: gl.constexpr,
    SCALE_WEIGHTS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # One token and HEADS heads a program. A thread holds one (even, odd)
    # pair, so both halves of a pair load and store together.
    LANES: gl.constexpr = PAIRS if PAIRS < 64 else 64
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2], [64 // LANES, LANES, 1], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    head_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, layout))
    pair_layout: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, layout))
    token = gl.program_id(0).to(gl.int64)
    head = gl.program_id(1) * HEADS + gl.arange(0, HEADS, layout=head_layout)
    live = head < heads
    if SCALE_WEIGHTS:
        weight_ptr = weights + token * weight_token_stride + head * weight_head_stride
        weight = gl.load(weight_ptr, mask=live).to(gl.float32)
        gl.store(weight_ptr, weight * weight_scale, mask=live)
    # Negative (padding) positions take the identity row 0.
    position = gl.maximum(gl.load(positions + token * POSITION_STRIDE).to(gl.int64), 0)
    valid = position < MAX_POSITIONS
    gl.device_assert(valid, "RoPE position is outside the cosine/sine table")
    pair = gl.arange(0, PAIRS, layout=pair_layout)
    pair_live = (pair < ROTARY_DIM // 2) & valid
    half = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    offsets = (
        head[:, None, None] * x_head_stride
        + 2 * pair[None, :, None]
        + half[None, None, :]
    )
    mask = live[:, None, None] & pair_live[None, :, None] & (half[None, None, :] < 2)
    values = gl.load(x + token * x_token_stride + offsets, mask=mask, other=0.0)
    even, odd = gl.split(values)
    table = cos_sin + position * COS_SIN_STRIDE
    cosine = gl.load(table + pair, mask=pair_live, other=0.0)[None, :]
    sine = gl.load(table + ROTARY_DIM // 2 + pair, mask=pair_live, other=0.0)[None, :]
    even32 = even.to(gl.float32)
    odd32 = odd.to(gl.float32)
    # Products round separately before the add, as the Triton kernel does
    # without FP contraction.
    out_even = (even32 * cosine - odd32 * sine).to(values.dtype)
    out_odd = (odd32 * cosine + even32 * sine).to(values.dtype)
    gl.store(
        x + token * x_token_stride + offsets,
        gl.convert_layout(gl.join(out_even, out_odd), layout),
        mask=mask,
    )


def launch_gluon_dsv41_rope_inplace_gfx950(
    values: torch.Tensor,
    positions: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor | None,
    weight_scale: float,
) -> torch.Tensor:
    """Rotate the interleaved RoPE tail of ``values`` in place.

    Args:
        values: BF16/FP16 ``[tokens, dim]`` or ``[tokens, heads, dim]``; the
            last ``cache.shape[1]`` channels are rotated, pairs interleaved.
        positions: Int32/int64 ``[tokens]``; negative positions use row 0.
        cache: FP32 ``[max_positions, rotary_dim]``, cosine then sine halves.
        weights: Optional ``[tokens, heads]`` to scale by ``weight_scale`` in
            place (the indexer's head weights), or None.
        weight_scale: The FP32 scale of ``weights``.

    Returns:
        ``values``, rotated in place, as ``triton`` ``rope_inplace`` and
        ``rope_weights_inplace`` write it.
    """
    if values.numel() == 0:
        return values
    rotary_dim = cache.shape[1]
    heads = 1 if values.ndim == 2 else values.shape[1]
    # As the Triton launch: larger grids scale the weights with a tensor op.
    scale_separately = weights is not None and values.shape[0] * heads > 4096
    fused = None if scale_separately else weights
    heads_per_program = min(triton.next_power_of_2(heads), 8)
    tail = values[..., -rotary_dim:]
    gluon_dsv41_rope_inplace_gfx950[
        (values.shape[0], triton.cdiv(heads, heads_per_program))
    ](
        tail,
        positions,
        cache,
        fused,
        values.stride(0),
        0 if values.ndim == 2 else values.stride(1),
        heads,
        0 if fused is None else fused.stride(0),
        0 if fused is None else fused.stride(1),
        weight_scale,
        POSITION_STRIDE=positions.stride(0),
        COS_SIN_STRIDE=cache.stride(0),
        ROTARY_DIM=rotary_dim,
        MAX_POSITIONS=cache.shape[0],
        PAIRS=max(triton.next_power_of_2(rotary_dim // 2), 16),
        HEADS=heads_per_program,
        SCALE_WEIGHTS=fused is not None,
        NUM_WARPS=_NUM_WARPS,
        num_warps=_NUM_WARPS,
        enable_fp_fusion=False,
        debug=True,
    )
    if scale_separately:
        weights.mul_(weight_scale)
    return values
