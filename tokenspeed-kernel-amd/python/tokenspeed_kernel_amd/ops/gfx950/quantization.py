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

"""GFX950 E4M3 activation quantization: group-32 with UE8M0 scales (alone,
after RMSNorm, or after SwiGLU), and SwiGLU fused with group-128 FP32-scale
quantization."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton

cdna4 = gl.amd.cdna4

# Groups per CTA tile. Each lane owns eight contiguous values (one 16-byte
# load) and four lanes share a group, so a four-wave CTA covers 64 groups per
# pass and four passes per tile.
_GROUPS_PER_CTA = 256
_NUM_WARPS = 4

__all__ = [
    "launch_gluon_quantize_fp8_group32_ue8m0_gfx950",
    "launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950",
    "launch_gluon_silu_and_mul_fp8_group128_gfx950",
    "launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950",
]


def _quantize_metadata(grid, kernel, args):
    groups = args["num_groups"]
    return {
        "name": kernel.name,
        # BF16 in, E4M3 out, one UE8M0 byte per group.
        "bytes": groups * (32 * 2 + 32 + 1),
    }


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


@gluon.jit
def _ue8m0_group32_codes(groups):
    """E4M3 codes and UE8M0 exponents of FP32 ``[G, 32]`` groups.

    The scale is max(amax, 1e-4) / 448 rounded up to a power of two by its
    FP32 bits, as ``gluon_quantize_fp8_group32_ue8m0_gfx950`` computes it.
    """
    amax = gl.maximum(gl.max(gl.abs(groups), 1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
    return (groups * inverse[:, None]).to(gl.float8e4nv), exponent


def _silu_and_mul_group32_metadata(grid, kernel, args):
    rows = grid[0]
    inner = args["I"]
    return {
        "name": kernel.name,
        # BF16 gate and up in, E4M3 out, one UE8M0 byte per group.
        "bytes": rows * inner * (4 + 1) + rows * (inner // 32),
    }


@gluon.jit(
    launch_metadata=_silu_and_mul_group32_metadata, do_not_specialize=("x_stride",)
)
def gluon_silu_and_mul_fp8_group32_ue8m0_gfx950(
    x,
    q,
    scales,
    x_stride,
    I: gl.constexpr,
    LIMIT: gl.constexpr,
    HAS_LIMIT: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # silu(gate) * up rounded to BF16 as the Triton silu_and_mul kernel does,
    # then group-32 E4M3 codes with UE8M0 scales. A thread holds 8 values, so
    # four lanes hold a group and its reduction stays in the warp.
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [NUM_WARPS, 1], [1, 0])
    row = gl.program_id(0).to(gl.int64)
    group = gl.program_id(1) * (BLOCK // 32) + gl.arange(
        0, BLOCK // 32, layout=gl.SliceLayout(1, layout)
    )
    lane = gl.arange(0, 32, layout=gl.SliceLayout(0, layout))
    column = group[:, None] * 32 + lane[None, :]
    live = group < I // 32
    gate = cdna4.buffer_load(x + row * x_stride, column, mask=live[:, None]).to(
        gl.float32
    )
    up = cdna4.buffer_load(x + row * x_stride, column + I, mask=live[:, None]).to(
        gl.float32
    )
    if HAS_LIMIT:
        gate = gl.minimum(gate, LIMIT)
        up = gl.minimum(gl.maximum(up, -LIMIT), LIMIT)
    values = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
    codes, exponent = _ue8m0_group32_codes(values.to(gl.float32))
    cdna4.buffer_store(codes, q + row * I, column, mask=live[:, None])
    cdna4.buffer_store(
        exponent.to(gl.uint8), scales + row * (I // 32), group, mask=live
    )


def launch_gluon_silu_and_mul_fp8_group32_ue8m0_gfx950(
    x: torch.Tensor, limit: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU of BF16 gate/up rows, quantized to E4M3 with UE8M0 group-32 scales.

    Args:
        x: BF16 ``[M, 2 * I]`` rows (gate columns, then up columns) with a
            contiguous last axis and ``I`` a multiple of 32.
        limit: Positive SwiGLU clamp (``min(gate, limit)``,
            ``clamp(up, -limit, limit)``), or None for no clamp.

    Returns:
        Contiguous E4M3 codes ``[M, I]`` and uint8 UE8M0 scales ``[M, I / 32]``,
        bit-identical to ``triton_silu_and_mul_fp8_group32_ue8m0``.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError("SwiGLU quantization requires BF16 [M, 2I] contiguous rows")
    rows, inner = x.shape[0], x.shape[1] // 2
    if x.shape[1] % 64:
        raise ValueError("SwiGLU group-32 quantization requires I % 32 == 0")
    if limit is not None and limit <= 0:
        raise ValueError("The SwiGLU clamp must be positive")
    q = torch.empty((rows, inner), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, inner // 32), dtype=torch.uint8, device=x.device)
    block = min(1024, triton.next_power_of_2(inner))
    # A warp covers 16 groups; more warps would hold copies of the same groups.
    num_warps = max(1, min(_NUM_WARPS, block // 512))
    if rows:
        gluon_silu_and_mul_fp8_group32_ue8m0_gfx950[(rows, triton.cdiv(inner, block))](
            x,
            q,
            scales,
            x.stride(0),
            I=inner,
            LIMIT=0.0 if limit is None else limit,
            HAS_LIMIT=limit is not None,
            BLOCK=block,
            NUM_WARPS=num_warps,
            num_warps=num_warps,
        )
    return q, scales


def _rmsnorm_group32_metadata(grid, kernel, args):
    rows = grid[0]
    k = args["K"]
    normalized = 2 if args["STORE_NORMALIZED"] else 0
    return {
        "name": kernel.name,
        # BF16 rows and weight in; BF16 rows (when stored), E4M3 codes and one
        # UE8M0 byte per group out.
        "bytes": rows * k * (2 + normalized + 1) + k * 2 + rows * (k // 32),
    }


@gluon.jit(launch_metadata=_rmsnorm_group32_metadata, do_not_specialize=("x_stride",))
def gluon_rmsnorm_fp8_group32_ue8m0_gfx950(
    x,
    weight,
    normalized,
    q,
    scales,
    x_stride,
    K: gl.constexpr,
    EPS: gl.constexpr,
    STORE_NORMALIZED: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # One row a program: RMSNorm in FP32, rounded to BF16, then group-32 E4M3
    # codes with UE8M0 scales of the rounded values.
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [NUM_WARPS, 1], [1, 0])
    row = gl.program_id(0).to(gl.int64)
    group = gl.arange(0, BLOCK // 32, layout=gl.SliceLayout(1, layout))
    lane = gl.arange(0, 32, layout=gl.SliceLayout(0, layout))
    column = group[:, None] * 32 + lane[None, :]
    live = group < K // 32
    values = cdna4.buffer_load(
        x + row * x_stride, column, mask=live[:, None], other=0.0
    ).to(gl.float32)
    w = cdna4.buffer_load(weight, column, mask=live[:, None], other=0.0).to(gl.float32)
    inverse = gl.rsqrt(gl.sum(gl.sum(values * values, 1), 0) / K + EPS)
    rounded = (values * inverse * w).to(gl.bfloat16)
    if STORE_NORMALIZED:
        cdna4.buffer_store(rounded, normalized + row * K, column, mask=live[:, None])
    codes, exponent = _ue8m0_group32_codes(rounded.to(gl.float32))
    cdna4.buffer_store(codes, q + row * K, column, mask=live[:, None])
    cdna4.buffer_store(
        exponent.to(gl.uint8), scales + row * (K // 32), group, mask=live
    )


def launch_gluon_rmsnorm_fp8_group32_ue8m0_gfx950(
    x: torch.Tensor, weight: torch.Tensor, eps: float, return_normalized: bool
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """RMSNorm BF16 rows, then quantize them to E4M3 with UE8M0 group-32 scales.

    Args:
        x: BF16 ``[M, K]`` rows with a contiguous last axis, K divisible by 32.
        weight: Contiguous BF16 ``[K]`` RMSNorm weight.
        eps: Positive epsilon added to the row mean square.
        return_normalized: Whether to allocate and write the BF16 normalized
            rows; when False, None takes their slot.

    Returns:
        Contiguous BF16 normalized rows ``[M, K]`` (or None), E4M3 codes
        ``[M, K]`` and canonical uint8 UE8M0 scales ``[M, K / 32]``, as
        ``triton_rmsnorm_fp8_group32_ue8m0`` writes them.
    """
    m, k = x.shape
    normalized = (
        torch.empty((m, k), dtype=x.dtype, device=x.device)
        if return_normalized
        else None
    )
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    block = triton.next_power_of_2(k)
    # A warp covers 16 groups; more warps would hold copies of the same groups.
    num_warps = max(1, min(_NUM_WARPS, block // 512))
    if m:
        gluon_rmsnorm_fp8_group32_ue8m0_gfx950[(m,)](
            x,
            weight,
            x if normalized is None else normalized,
            q,
            scales,
            x.stride(0),
            K=k,
            EPS=eps,
            STORE_NORMALIZED=return_normalized,
            BLOCK=block,
            NUM_WARPS=num_warps,
            num_warps=num_warps,
        )
    return normalized, q, scales
