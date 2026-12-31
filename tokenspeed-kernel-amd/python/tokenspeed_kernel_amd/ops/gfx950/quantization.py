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

"""GFX950 E4M3 activation quantization: group-32 with UE8M0 scales, and
SwiGLU fused with group-128 FP32-scale quantization."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.launch_cache import cached_launch

cdna4 = gl.amd.cdna4

# Groups per CTA tile. Each lane owns eight contiguous values (one 16-byte
# load) and four lanes share a group, so a four-wave CTA covers 64 groups per
# pass and four passes per tile.
_GROUPS_PER_CTA = 256
_NUM_WARPS = 4

__all__ = [
    "launch_gluon_quantize_fp8_group32_ue8m0_gfx950",
    "launch_gluon_silu_and_mul_fp8_group128_gfx950",
]


def _quantize_metadata(grid, kernel, args):
    groups = args["num_groups"]
    return {
        "name": kernel.name,
        # BF16 in, E4M3 out, one UE8M0 byte per group.
        "bytes": groups * (32 * 2 + 32 + 1),
    }


@cached_launch
@gluon.jit(launch_metadata=_quantize_metadata, do_not_specialize=("num_groups",))
def gluon_quantize_fp8_group32_ue8m0_gfx950(
    x,
    q,
    scales,
    num_groups,
    K: gl.constexpr,
    X_STRIDE: gl.constexpr,
    GROUPS_PER_CTA: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [NUM_WARPS, 1], [1, 0])
    group = gl.program_id(0) * GROUPS_PER_CTA + gl.arange(
        0, GROUPS_PER_CTA, layout=gl.SliceLayout(1, layout)
    )
    column = gl.arange(0, 32, layout=gl.SliceLayout(0, layout))
    live = group < num_groups
    row = group // (K // 32)
    k = (group % (K // 32)) * 32
    values = cdna4.buffer_load(
        x,
        row[:, None] * X_STRIDE + k[:, None] + column[None, :],
        mask=live[:, None],
        other=0.0,
    ).to(gl.float32)
    amax = gl.maximum(gl.max(gl.abs(values), 1), 1.0e-4)
    # Round max(amax, 1e-4) / 448 up to a power of two by its FP32 bits; the
    # exponent byte is the UE8M0 scale. See ``v41_quantize_fp8``.
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    # A power-of-two scale has an exact reciprocal for every finite input, so
    # one multiply per value rounds exactly like the reference division.
    # Infinite inputs keep the reference's x / inf semantics through 1 / inf.
    inverse = 1.0 / scale
    codes = (values * inverse[:, None]).to(gl.float8e4nv)
    cdna4.buffer_store(
        codes,
        q,
        group[:, None] * 32 + column[None, :],
        mask=live[:, None],
    )
    cdna4.buffer_store(exponent.to(gl.uint8), scales, group, mask=live)


def launch_gluon_quantize_fp8_group32_ue8m0_gfx950(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]`` BF16/FP16 rows to E4M3 with UE8M0 group-32 scales.

    Args:
        x: ``[M, K]`` input whose last dimension is contiguous and divisible
            by 32.

    Returns:
        Contiguous E4M3 values ``[M, K]`` and uint8 UE8M0 scales
        ``[M, K // 32]``.
    """
    if x.ndim != 2 or x.shape[1] % 32 or x.stride(1) != 1:
        raise ValueError(
            "group-32 quantization requires [M, K] with contiguous K % 32 == 0"
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("group-32 quantization requires BF16 or FP16 input")
    rows, k = x.shape
    if max(rows * x.stride(0), rows * k) >= 2**31:
        raise ValueError("group-32 quantization exceeds 32-bit buffer offsets")
    q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, k // 32), dtype=torch.uint8, device=x.device)
    num_groups = rows * (k // 32)
    if num_groups:
        gluon_quantize_fp8_group32_ue8m0_gfx950[
            (triton.cdiv(num_groups, _GROUPS_PER_CTA),)
        ](
            x,
            q,
            scales,
            num_groups,
            K=k,
            X_STRIDE=x.stride(0),
            GROUPS_PER_CTA=_GROUPS_PER_CTA,
            NUM_WARPS=_NUM_WARPS,
            num_warps=_NUM_WARPS,
        )
    return q, scales


# Output columns per CTA of the fused SwiGLU quantization: one wave, eight
# contiguous values (16-byte loads) a lane, four 128-column groups.
_SWIGLU_BLOCK = 512


def _silu_and_mul_metadata(grid, kernel, args):
    rows = grid[0]
    inner = args["I"]
    return {
        "name": kernel.name,
        # BF16 gate and up in, E4M3 out, one FP32 scale per group.
        "bytes": rows * inner * (4 + 1) + rows * (inner // 128) * 4,
    }


@gluon.jit(launch_metadata=_silu_and_mul_metadata, do_not_specialize=("x_stride",))
def gluon_silu_and_mul_fp8_group128_gfx950(
    x,
    q,
    scales,
    x_stride,
    I: gl.constexpr,
    LIMIT: gl.constexpr,
    HAS_LIMIT: gl.constexpr,
    BLOCK: gl.constexpr,
):
    # silu(gate) * up rounded to BF16 as the Triton silu_and_mul kernel does,
    # then each 128-column group quantized as the token-group quantizer's
    # reciprocal form: scale max(amax, 1e-10) / 448, codes clamp(x / scale).
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [1], [0])
    row = gl.program_id(0).to(gl.int64)
    column = gl.program_id(1) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    live = column < I
    gate = cdna4.buffer_load(x + row * x_stride, column, mask=live).to(gl.float32)
    up = cdna4.buffer_load(x + row * x_stride, column + I, mask=live).to(gl.float32)
    if HAS_LIMIT:
        gate = gl.minimum(gate, LIMIT)
        up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
    values = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
    groups = gl.reshape(values.to(gl.float32), [BLOCK // 128, 128])
    amax = gl.max(gl.abs(groups), axis=1)
    scale = gl.maximum(amax, 1e-10) / 448.0
    inverse = 1.0 / scale
    codes = gl.minimum(gl.maximum(groups * inverse[:, None], -448.0), 448.0)
    codes = gl.convert_layout(gl.reshape(codes.to(gl.float8e4nv), [BLOCK]), layout)
    cdna4.buffer_store(codes, q + row * I, column, mask=live)
    group = gl.program_id(1) * (BLOCK // 128) + gl.arange(
        0, BLOCK // 128, layout=gl.SliceLayout(1, groups.type.layout)
    )
    cdna4.buffer_store(scale, scales + row * (I // 128), group, mask=group < I // 128)


def launch_gluon_silu_and_mul_fp8_group128_gfx950(
    x: torch.Tensor, limit: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU of BF16 gate/up rows, quantized for a block-FP8 projection.

    Args:
        x: BF16 ``[M, 2 * I]`` rows (gate columns, then up columns) with a
            contiguous last axis and ``I`` a multiple of 128.
        limit: Positive SwiGLU clamp (``min(gate, limit)``,
            ``clamp(up, -limit, limit)``), or None for no clamp.

    Returns:
        Contiguous E4M3 codes ``[M, I]`` and FP32 scales ``[M, I / 128]``,
        bit-identical to ``silu_and_mul`` followed by the token-group
        quantizer's reciprocal form at 128 columns.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError("SwiGLU quantization requires BF16 [M, 2I] contiguous rows")
    rows, inner = x.shape[0], x.shape[1] // 2
    if x.shape[1] % 256:
        raise ValueError("SwiGLU group-128 quantization requires I % 128 == 0")
    if limit is not None and limit <= 0:
        raise ValueError("The SwiGLU clamp must be positive")
    # Per-row bases are 64-bit; in-row offsets stay below 2 * I.
    q = torch.empty((rows, inner), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, inner // 128), dtype=torch.float32, device=x.device)
    if rows:
        gluon_silu_and_mul_fp8_group128_gfx950[
            (rows, triton.cdiv(inner, _SWIGLU_BLOCK))
        ](
            x,
            q,
            scales,
            x.stride(0),
            I=inner,
            LIMIT=0.0 if limit is None else limit,
            HAS_LIMIT=limit is not None,
            BLOCK=_SWIGLU_BLOCK,
            num_warps=1,
        )
    return q, scales
