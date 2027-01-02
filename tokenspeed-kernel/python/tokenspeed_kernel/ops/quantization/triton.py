# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import math
from collections.abc import Sequence
from typing import NamedTuple, Optional

import torch
from tokenspeed_kernel._triton import cached_launch, tl, triton
from tokenspeed_kernel.compile_monitor import is_serving
from tokenspeed_kernel.ops._triton_ptx import rcp_approx_ftz_f32
from tokenspeed_kernel.ops.quantization._triton_fp8_rows import fp8_row_codes
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup


@triton.jit
def _fp8_quantize_kernel(
    x_ptr,
    out_ptr,
    scale,
    M,
    N,
    x_row_stride,
    out_row_stride,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    FP8_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SCALE_TENSOR: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    m_idx = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_idx < M
    n_idx = tl.arange(0, BLOCK_N)

    # PDL: wait for the producer kernel (e.g., kv_b_proj GEMM) to drain before
    # we read its output. No-op when disabled.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if EVEN_N:
        load_mask = m_mask[:, None]
    else:
        load_mask = m_mask[:, None] & (n_idx[None, :] < N)

    x_off = m_idx[:, None] * x_row_stride + n_idx[None, :]
    x = tl.load(x_ptr + x_off, mask=load_mask)

    x = x.to(tl.float32)
    if HAS_SCALE:
        if HAS_SCALE_TENSOR:
            scale = tl.load(scale)
        x = x * (1.0 / scale)
    x_fp8 = x.to(FP8_DTYPE)

    out_off = m_idx[:, None] * out_row_stride + n_idx[None, :]
    tl.store(out_ptr + out_off, x_fp8, mask=load_mask)

    # PDL: signal that dependents (e.g., FMHA) can begin their preamble.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _flatten_to_2d(x: torch.Tensor):
    """Flatten leading dims into a single M, returning (M, N, row_stride).

    Requires stride(-1) == 1 and that all leading dims pack contiguously
    onto the row stride — i.e. ``stride(d) == shape(d+1) * stride(d+1)`` for
    every ``d < ndim - 2``. This holds for fully-contiguous tensors and for
    last-dim slices like ``kv[..., qk_nope:]`` where the leading dims still
    pack onto a uniform row stride.
    """
    assert x.stride(-1) == 1, f"expected stride-1 inner dim, got stride={x.stride(-1)}"
    N = x.shape[-1]
    if x.ndim == 1:
        return 1, N, N
    M = x.numel() // N
    row_stride = x.stride(-2)
    # Validate that every leading dim packs onto the next.
    for d in range(x.ndim - 2):
        expected = x.shape[d + 1] * x.stride(d + 1)
        if x.stride(d) != expected:
            raise ValueError(
                f"cannot flatten dim {d}: stride={x.stride(d)} but expected "
                f"shape[{d + 1}]*stride[{d + 1}]={expected}. Tensor shape={tuple(x.shape)}, "
                f"stride={tuple(x.stride())}."
            )
    return M, N, row_stride


def fp8_quantize(
    x: torch.Tensor,
    scale: float | torch.Tensor | None = None,
    out: Optional[torch.Tensor] = None,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """Cast a BF16/FP16 tensor to FP8 with an optional per-tensor scale.

    Computes ``out = saturate((x / scale) -> fp8)`` element-wise when scale is
    provided. When scale is omitted, this is a pure FP8 cast.

    Args:
        x: BF16 or FP16 tensor. Must have stride(-1) == 1; leading dims must
           pack uniformly onto the row stride (true for contiguous tensors and
           for last-dim slice views like ``kv[..., qk_nope:]``).
        scale: optional scalar divisor applied before the cast. Python values
           are passed as plain kernel args; scalar tensors are loaded on device.
        out: optional pre-allocated FP8 output. Same shape as ``x``. If not
           provided, allocated as contiguous.
        fp8_dtype: ``torch.float8_e4m3fn`` (default) or ``torch.float8_e5m2``.
        enable_pdl: opt into Programmatic Dependent Launch (Hopper+), defaulting
           to the platform setting. Caller must also enable PDL upstream /
           downstream as needed.

    Returns:
        FP8 tensor with the same shape as ``x``.
    """
    assert x.dtype in (
        torch.bfloat16,
        torch.float16,
    ), f"fp8_quantize input must be bf16/fp16, got {x.dtype}"
    assert fp8_dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ), f"fp8_quantize unsupported fp8 dtype: {fp8_dtype}"
    has_scale = scale is not None
    has_scale_tensor = isinstance(scale, torch.Tensor)
    if has_scale_tensor:
        assert scale.numel() == 1, "scale tensor must be scalar"
        scale = scale.contiguous()

    M, N, x_row_stride = _flatten_to_2d(x)

    if out is None:
        out = torch.empty(x.shape, dtype=fp8_dtype, device=x.device)
    else:
        assert out.shape == x.shape and out.dtype == fp8_dtype
    out_M, _, out_row_stride = _flatten_to_2d(out)
    assert out_M == M

    if fp8_dtype is torch.float8_e4m3fn:
        fp8_dtype_const = tl.float8e4nv
    else:
        fp8_dtype_const = tl.float8e5

    # Block-size heuristic — picked from per-shape best configs in an
    # nsys-driven sweep on B200 (kv_a [s,512] and v [s,h,128] for K2.5).
    # Pattern: num_warps=4, num_stages=2 win universally; BLOCK_M ramps with
    # M to amortize launch as the grid grows.
    # See tasks/k2.5_optimization/{tune_fp8_quantize_nsys,parse_tune_fp8_quantize_nsys}.py
    if M <= 2048:
        block_m = 4
    elif M <= 16384:
        block_m = 16
    else:
        block_m = 32
    num_stages = 2

    block_n = max(1, triton.next_power_of_2(N))
    even_n = block_n == N
    # Wide rows spill registers at those tiles: cap elements per program, add warps.
    block_m = max(1, min(block_m, 16384 // block_n))
    num_warps = 8 if block_n >= 2048 else 4

    grid = (triton.cdiv(M, block_m),)

    # ``launch_pdl`` is a NVIDIA-only Triton runtime kwarg (Hopper+ Programmatic
    # Dependent Launch). The HIP backend rejects unknown kwargs, so only forward
    # it when PDL is actually requested.
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}

    _fp8_quantize_kernel[grid](
        x,
        out,
        1.0 if scale is None else scale,
        M,
        N,
        x_row_stride,
        out_row_stride,
        BLOCK_N=block_n,
        EVEN_N=even_n,
        FP8_DTYPE=fp8_dtype_const,
        BLOCK_M=block_m,
        HAS_SCALE=has_scale,
        HAS_SCALE_TENSOR=has_scale_tensor,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra_kwargs,
    )
    return out


# Dynamic per-token FP8 E4M3 activation quantization (compressed-tensors
# FP8_DYNAMIC), by TRT-LLM's rule (perTokenQuantization with FP8 min scaling,
# as its FP8 per-channel MoE quantizes its input): for a row with largest
# magnitude amax, the dequant scale is max(amax / 448, 1 / (448 * 512)) and the
# codes are RN(x * min(448 / amax, 448 * 512)), saturated to +-448; a zero row
# quantizes to zeros. Both divisions are IEEE-rounded (div_rn), so every kernel
# that inlines these helpers (the standalone quantizer below, the small-M FP8
# GEMM's prologue, the RMSNorm epilogue) writes the same scales and codes.
_FP8_E4M3_MAX = tl.constexpr(448.0)
_FP8_TOKEN_MIN_SCALE = tl.constexpr(1.0 / (448.0 * 512.0))
_FP8_TOKEN_MAX_MULTIPLIER = tl.constexpr(448.0 * 512.0)


@triton.jit
def fp8_token_scale(amax):
    """FP32 dequant scale of a row (or rows) whose largest magnitude is ``amax``."""
    return tl.maximum(tl.div_rn(amax, _FP8_E4M3_MAX), _FP8_TOKEN_MIN_SCALE)


@triton.jit
def fp8_token_multiplier(amax):
    """FP32 quantization multiplier of a row whose largest magnitude is ``amax``."""
    return tl.minimum(tl.div_rn(_FP8_E4M3_MAX, amax), _FP8_TOKEN_MAX_MULTIPLIER)


@triton.jit
def fp8_quantize_by_multiplier(x, multiplier):
    """FP8 E4M3 codes of FP32 ``x`` times its quantization ``multiplier``."""
    q = tl.clamp(x * multiplier, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    return q.to(tl.float8e4nv, fp_downcast_rounding="rtne")


@triton.jit
def fp8_dequantize_unscaled(raw, token_scale, channel_scale):
    """The scaled FP8 GEMM's output from an unscaled one, widened to FP32.

    ``raw`` is a 16-bit load of an FP8 GEMM run with unit scales (the codes'
    product, rounded once to the 16-bit output dtype); ``token_scale`` and
    ``channel_scale`` are the FP32 per-token and per-channel dequant scales it
    did not apply. The result is ``(raw * token_scale) * channel_scale`` in
    FP32 (token first, as the scaled GEMMs' epilogues multiply), rounded to
    ``raw``'s dtype as their output is, then widened back to FP32.
    """
    value = (raw.to(tl.float32) * token_scale) * channel_scale
    return value.to(raw.dtype).to(tl.float32)


def dequantize_unscaled_fp8(
    raw: torch.Tensor, token_scales: torch.Tensor, channel_scales: torch.Tensor
) -> torch.Tensor:
    """``fp8_dequantize_unscaled`` in PyTorch, for a whole ``[M, N]`` output.

    Args:
        raw: ``[M, N]`` 16-bit output of an FP8 GEMM run with unit scales.
        token_scales: FP32 ``[M]`` / ``[M, 1]`` per-token scales.
        channel_scales: FP32 ``[N]`` / ``[N, 1]`` per-channel scales.

    Returns:
        ``[M, N]`` tensor in ``raw``'s dtype: ``(raw * token) * channel`` in
        FP32, rounded once.
    """
    value = raw.float() * token_scales.reshape(-1, 1)
    return (value * channel_scales.reshape(1, -1)).to(raw.dtype)


@triton.jit
def _fp8_token_quantize_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    K,
    x_row_stride,
    q_row_stride,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    codes = fp8_quantize_by_multiplier(x, fp8_token_multiplier(amax))
    tl.store(q_ptr + row * q_row_stride + cols, codes, mask=mask)
    tl.store(scale_ptr + row, fp8_token_scale(amax))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fp8_quantize_per_token(
    x: torch.Tensor, enable_pdl: bool | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the rows of ``x`` to FP8 E4M3 with one FP32 scale each, in one launch.

    Args:
        x: ``[M, K]`` BF16 or FP16 activations with a contiguous last axis.
        enable_pdl: Launch with Programmatic Dependent Launch (Hopper+); None
            takes the platform setting.

    Returns:
        ``(codes, scales)``: contiguous ``[M, K]`` FP8 E4M3 codes and FP32
        ``[M, 1]`` dequant scales, ``x ~= codes * scales``.
    """
    if x.ndim != 2 or x.stride(-1) != 1:
        raise ValueError(
            f"x must be [M, K] with a contiguous last axis, got shape "
            f"{tuple(x.shape)} stride {x.stride()}"
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"x must be BF16 or FP16, got {x.dtype}")
    m, k = x.shape
    codes = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    if m == 0:
        return codes, scales
    block = triton.next_power_of_2(k)
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    _fp8_token_quantize_kernel[(m,)](
        x,
        codes,
        scales,
        k,
        x.stride(0),
        codes.stride(0),
        BLOCK=block,
        ENABLE_PDL=enable_pdl,
        num_warps=min(max(block // 512, 1), 8),
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return codes, scales


@triton.jit(do_not_specialize=["groups"])
def _fp8_token_group_quantize_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    groups,
    group_size,
    eps,
    bit8_min,
    bit8_max,
    BLOCK: tl.constexpr,
    GROUPS_PER_PROGRAM: tl.constexpr,
    USE_RECIPROCAL: tl.constexpr,
):
    # Each program quantizes GROUPS_PER_PROGRAM consecutive groups, one per
    # tile row; every group's arithmetic is independent of the tiling.
    group_ids = tl.program_id(0).to(tl.int64) * GROUPS_PER_PROGRAM + tl.arange(
        0, GROUPS_PER_PROGRAM
    )
    cols = tl.arange(0, BLOCK)
    mask = (cols < group_size)[None, :]
    # Only a multi-group tile can run past the last group.
    group_mask = None
    if GROUPS_PER_PROGRAM > 1:
        group_mask = group_ids < groups
        mask = mask & group_mask[:, None]
    offsets = group_ids[:, None] * group_size + cols[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), eps) / bit8_max
    if USE_RECIPROCAL:
        inverse_scale = 1.0 / scale
        normalized = x * inverse_scale[:, None]
    else:
        normalized = x / scale[:, None]
    out = tl.clamp(normalized, bit8_min, bit8_max).to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + offsets, out, mask=mask)
    tl.store(scale_ptr + group_ids, scale, mask=group_mask)


def _fp8_token_group_groups_per_cta(
    x: torch.Tensor, group_size: int, groups: int
) -> int | None:
    # The grouped launch was measured on gfx950 with 256 compute units. Its
    # crossover keeps at least two workgroups per compute unit on that device.
    if group_size != 128 or x.device.type != "cuda" or torch.version.hip is None:
        return None
    device_properties = torch.cuda.get_device_properties(x.device)
    if (
        not current_platform().is_cdna4
        or device_properties.multi_processor_count != 256
    ):
        return None
    return 16 if groups >= 32 * device_properties.multi_processor_count else 1


def _fp8_token_group_quantize(
    x: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[-1] % group_size != 0:
        raise ValueError(
            f"the last dimension of x must be divisible by group_size, got "
            f"shape={tuple(x.shape)}, group_size={group_size}"
        )
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")

    out_dtype = torch.float8_e4m3fn
    out = torch.empty_like(x, device=x.device, dtype=out_dtype)
    scales = torch.empty(
        x.shape[:-1] + (x.shape[-1] // group_size,),
        device=x.device,
        dtype=torch.float32,
    )

    groups = x.numel() // group_size
    groups_per_cta = _fp8_token_group_groups_per_cta(x, group_size, groups)
    block = triton.next_power_of_2(group_size)
    # Tile by input size, measured on GB300: one group per program below
    # 16 Ki padded elements, then tiles of consecutive groups, 1024 elements
    # below 1.75 Mi (7 << 18) padded elements and 8192 from there. Groups of
    # 1024 or more stay one per program. A program gets a warp per 256 tile
    # elements, up to 8. The group count is a runtime argument; of the input
    # size, only the tile is a compile-time choice.
    padded_elements = groups * block
    if padded_elements < 1 << 14 or block >= 1024:
        groups_per_program = 1
    elif padded_elements < 7 << 18:
        groups_per_program = 1024 // block
    else:
        groups_per_program = 8192 // block
    if groups_per_cta == 16:
        groups_per_program = groups_per_cta
    fp8_finfo = torch.finfo(out_dtype)
    args = (x, out, scales, groups, group_size, 1e-10)
    options = {
        "bit8_min": fp8_finfo.min,
        "bit8_max": fp8_finfo.max,
        "BLOCK": block,
        "num_stages": 1,
    }
    # Startup compiles every tile for this call's signature, so that a later
    # input of another size and the same signature compiles nothing while
    # serving.
    if not is_serving() and block < 1024:
        tiles = (
            (1, 8, 16)
            if groups_per_cta is not None
            else (1, 1024 // block, 8192 // block)
        )
        for tile in tiles:
            _fp8_token_group_quantize_kernel.warmup(
                *args,
                **options,
                GROUPS_PER_PROGRAM=tile,
                USE_RECIPROCAL=groups_per_cta is not None and tile == 16,
                num_warps=(
                    1
                    if groups_per_cta is not None and tile == 16
                    else min(max(tile * block // 256, 1), 8)
                ),
                grid=(1,),
            )
    _fp8_token_group_quantize_kernel[(triton.cdiv(groups, groups_per_program),)](
        *args,
        **options,
        GROUPS_PER_PROGRAM=groups_per_program,
        USE_RECIPROCAL=groups_per_cta == 16,
        num_warps=(
            1
            if groups_per_cta == 16
            else min(max(groups_per_program * block // 256, 1), 8)
        ),
    )
    return out, scales


@triton.jit
def _fp8_block_quantize_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    n,
    k,
    x_stride_n,
    scale_stride_n,
    block_n,
    block_k,
    eps,
    fp8_min,
    fp8_max,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    block_n_id = tl.program_id(0)
    block_k_id = tl.program_id(1)
    rows = tl.arange(0, BLOCK_N)
    columns = tl.arange(0, BLOCK_K)
    row_offsets = block_n_id * block_n + rows
    column_offsets = block_k_id * block_k + columns
    mask = (rows[:, None] < block_n) & (columns[None, :] < block_k)
    mask &= (row_offsets[:, None] < n) & (column_offsets[None, :] < k)
    offsets = row_offsets[:, None].to(tl.int64) * x_stride_n + column_offsets[None, :]

    values = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values)), eps) / fp8_max
    quantized = tl.clamp(values / scale, fp8_min, fp8_max).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, quantized, mask=mask)
    tl.store(scale_ptr + block_n_id * scale_stride_n + block_k_id, scale)


def _fp8_block_quantize(
    x: torch.Tensor,
    block_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"block FP8 quantization requires a 2-D tensor, got {x.ndim}D")
    block_n, block_k = block_size
    x = x.contiguous()
    n, k = x.shape
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        (triton.cdiv(n, block_n), triton.cdiv(k, block_k)),
        dtype=torch.float32,
        device=x.device,
    )
    fp8_finfo = torch.finfo(torch.float8_e4m3fn)
    _fp8_block_quantize_kernel[(scales.shape[0], scales.shape[1])](
        x,
        out,
        scales,
        n,
        k,
        x.stride(0),
        scales.stride(0),
        block_n,
        block_k,
        1e-10,
        fp8_finfo.min,
        fp8_finfo.max,
        BLOCK_N=triton.next_power_of_2(block_n),
        BLOCK_K=triton.next_power_of_2(block_k),
        num_warps=8,
    )
    return out, scales


@triton.jit
def _fp8_roundtrip_kernel(
    x_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    groups_per_row: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    group_id = tl.program_id(0)
    row = group_id // groups_per_row
    column_group = group_id - row * groups_per_row
    columns = column_group * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    x = tl.load(x_ptr + row * x_row_stride + columns).to(tl.float32)

    absmax = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-4)
    scale = tl.exp2(tl.ceil(tl.log2(absmax / 448.0)))
    quantized = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
    dequantized = quantized.to(tl.float32) * scale
    tl.store(out_ptr + row * out_row_stride + columns, dequantized)


@register_kernel(
    "quantization",
    "fp8",
    name="triton_quantize_fp8_roundtrip",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(
        "x", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    traits={
        "dequantize": frozenset({True}),
        "group_size": frozenset({64, 128}),
        "scale_encoding": frozenset({"ue8m0"}),
    },
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8_roundtrip(
    x: torch.Tensor,
    group_size: int,
    scale_encoding: str,
) -> torch.Tensor:
    if group_size not in {64, 128}:
        raise ValueError(f"unsupported FP8 round-trip group_size: {group_size}")
    if scale_encoding != "ue8m0":
        raise ValueError(
            f"unsupported FP8 round-trip scale encoding: {scale_encoding!r}"
        )

    rows, width, x_row_stride = _flatten_to_2d(x)
    if width % group_size != 0:
        raise ValueError(
            f"last dimension {width} must be divisible by group_size {group_size}"
        )
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    out_rows, _, out_row_stride = _flatten_to_2d(out)
    assert out_rows == rows
    groups_per_row = width // group_size
    _fp8_roundtrip_kernel[(rows * groups_per_row,)](
        x,
        out,
        x_row_stride,
        out_row_stride,
        groups_per_row=groups_per_row,
        GROUP_SIZE=group_size,
        num_warps=1,
        num_stages=1,
    )
    return out


@register_kernel(
    "quantization",
    "fp8",
    name="triton_quantize_fp8",
    solution="triton",
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "dequantize": frozenset({False}),
        "has_scale": frozenset({True, False}),
    },
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8(
    x: torch.Tensor,
    scale: float | torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    return fp8_quantize(x, scale=scale, enable_pdl=enable_pdl)


@register_kernel(
    "quantization",
    "fp8_with_scale",
    name="triton_quantize_fp8_block",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures(
        "x", "dense", {torch.bfloat16, torch.float16, torch.float32}
    ),
    traits={
        "granularity": frozenset({"block"}),
        "scale_encoding": frozenset({"float32"}),
    },
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8_block(
    x: torch.Tensor,
    *,
    granularity: str,
    group_size: int | None,
    block_size: tuple[int, int],
    scale_encoding: str,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if granularity != "block":
        raise ValueError("block FP8 quantization requires block granularity")
    if enable_pdl:
        raise ValueError("block FP8 quantization does not support enable_pdl=True")
    if scale_encoding != "float32":
        raise ValueError("block FP8 quantization requires float32 scales")
    return _fp8_block_quantize(x, block_size)


@register_kernel(
    "quantization",
    "fp8_with_scale",
    name="triton_quantize_fp8_with_scale",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "granularity": frozenset({"token", "token_group_32", "token_group_128"}),
        "scale_encoding": frozenset({"float32"}),
    },
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8_with_scale(
    x: torch.Tensor,
    granularity: str = "token",
    group_size: int | None = None,
    scale_encoding: str = "float32",
    enable_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scale_encoding != "float32":
        raise ValueError(
            "triton FP8 dynamic quantization currently requires "
            f"scale_encoding='float32', got {scale_encoding!r}."
        )
    if granularity == "token":
        width = x.shape[-1]
        values, scales = _fp8_token_group_quantize(x.contiguous(), width)
        return values, scales
    if granularity == "token_group" and group_size in {32, 128}:
        return _fp8_token_group_quantize(x.contiguous(), group_size)
    raise ValueError(
        "triton FP8 dynamic quantization supports token or token_group "
        f"with group_size 32 or 128; got granularity={granularity!r}, "
        f"group_size={group_size}."
    )


# Up to this many rows, fp8_quantize_per_token takes about a third of the
# vendor token quantizer's time on GB200.
_FP8_PER_TOKEN_MAX_M = 64


@register_kernel(
    "quantization",
    "fp8_with_scale",
    name="triton_quantize_fp8_per_token",
    solution="triton",
    features={"token_fp8_min_scaling"},
    # SM100 and newer, where the per-token FP8 GEMMs that take its output run.
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        vendors=frozenset({"nvidia"}),
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "m_max": frozenset({_FP8_PER_TOKEN_MAX_M}),
        "granularity": frozenset({"token"}),
        "scale_encoding": frozenset({"float32"}),
    },
    priority=Priority.SPECIALIZED,
)
def triton_quantize_fp8_per_token(
    x: torch.Tensor,
    *,
    granularity: str,
    group_size: int | None,
    scale_encoding: str,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``quantize_fp8(x, granularity="token")`` by ``fp8_quantize_per_token``.

    Selected for a 2-D ``x`` of at most 64 rows (the ``m`` trait).

    Args:
        x: ``[M, K]`` BF16 or FP16 activations with a contiguous last axis.
        granularity: Must be ``"token"``.
        group_size: Must be None; a token is one group.
        scale_encoding: Must be ``"float32"``.
        enable_pdl: Launch with Programmatic Dependent Launch.

    Returns:
        FP8 E4M3 ``[M, K]`` codes and FP32 ``[M, 1]`` dequant scales.
    """
    if granularity != "token" or group_size is not None or scale_encoding != "float32":
        raise ValueError(
            "the per-token FP8 quantizer takes token granularity with float32 "
            f"scales, got granularity={granularity!r}, group_size={group_size}, "
            f"scale_encoding={scale_encoding!r}"
        )
    return fp8_quantize_per_token(x, enable_pdl=enable_pdl)


@register_kernel(
    "quantization",
    "fp8_with_scale",
    name="triton_quantize_fp8_per_token_portable",
    solution="triton",
    features={"token_fp8_min_scaling"},
    capability=CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "granularity": frozenset({"token"}),
        "scale_encoding": frozenset({"float32"}),
    },
    priority=Priority.PORTABLE + 1,
)
def triton_quantize_fp8_per_token_portable(
    x: torch.Tensor,
    *,
    granularity: str,
    group_size: int | None,
    scale_encoding: str,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Portable per-token E4M3 quantization with a minimum scale, for any row count.

    Args:
        x: BF16 or FP16 activations; the last dimension is one token.
        granularity: Must be ``"token"``.
        group_size: Must be None.
        scale_encoding: Must be ``"float32"``.
        enable_pdl: Launch with Programmatic Dependent Launch on Hopper+.

    Returns:
        FP8 E4M3 codes with the input shape and FP32 scales with a singleton
        last dimension. The scale
        floor and independently rounded reciprocal match the shared token
        quantizer, including zero and tiny rows.
    """
    if enable_pdl and not current_platform().is_hopper_plus:
        raise ValueError("this platform does not support enable_pdl")
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    values, scales = triton_quantize_fp8_per_token(
        rows,
        granularity=granularity,
        group_size=group_size,
        scale_encoding=scale_encoding,
        enable_pdl=enable_pdl,
    )
    return values.reshape(shape), scales.reshape(*shape[:-1], 1)


@triton.jit
def triton_quantize_fp8_per_token_amax_div_kernel(
    x_ptr, codes_ptr, scales_ptr, k, BLOCK: tl.constexpr
):
    # One program per row; the row is one block (k <= BLOCK).
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < k
    values = tl.load(x_ptr + row * k + offsets, mask=mask, other=0.0).to(tl.float32)
    codes, scale = fp8_row_codes(values, mask)
    tl.store(codes_ptr + row * k + offsets, codes, mask=mask)
    tl.store(scales_ptr + row, scale)


@register_kernel(
    "quantization",
    "fp8_with_scale",
    name="triton_quantize_fp8_per_token_amax_div",
    solution="triton",
    features={"token_fp8_amax_div"},
    capability=CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "granularity": frozenset({"token"}),
        "scale_encoding": frozenset({"float32"}),
    },
    # Below the shared token quantizer: only callers asking for this recipe
    # (required_features={"token_fp8_amax_div"}) select it.
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8_per_token_amax_div(
    x: torch.Tensor,
    *,
    granularity: str,
    group_size: int | None,
    scale_encoding: str,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The small-M FP8 GEMMs' quantize step, not a general token recipe.

    The scale is ``max(row amax / 448, 1e-12)`` and the codes are
    ``x / scale`` rounded once to nearest even, both by IEEE FP32 division
    (``_triton_fp8_rows.fp8_row_codes``), the row code the weight conversion
    and the layer boundary's FP8 copy share bit for bit; the shared token
    quantizer multiplies by a rounded reciprocal instead, so it could not
    match them. ``x`` must be finite; a row holding an infinite or NaN
    element gets an unspecified scale and codes.

    Args:
        x: ``[M, K]`` BF16 or FP16 activations, contiguous.
        granularity: Must be ``"token"``.
        group_size: Must be None.
        scale_encoding: Must be ``"float32"``.
        enable_pdl: Must be False.

    Returns:
        FP8 E4M3 ``[M, K]`` codes and FP32 ``[M, 1]`` dequant scales.
    """
    if (
        granularity != "token"
        or group_size is not None
        or scale_encoding != "float32"
        or enable_pdl
        or x.dim() != 2
        or not x.is_contiguous()
    ):
        raise ValueError(
            "the amax-division FP8 token quantizer takes a contiguous 2-D x, "
            "token granularity, float32 scales and no PDL"
        )
    m, k = x.shape
    codes = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    if m:
        triton_quantize_fp8_per_token_amax_div_kernel[(m,)](
            x, codes, scales, k, triton.next_power_of_2(k), num_warps=8
        )
    return codes, scales


# The widest SwiGLU half (intermediate size) one program holds: a row per
# program, for the per-token amax of the FP8 output.
_SILU_AND_MUL_FP8_MAX_INTERMEDIATE_SIZE = 16384


@triton.jit
def _silu_and_mul_quantize_fp8_kernel(
    y_ptr,
    token_scale_ptr,
    channel_scale_ptr,
    codes_ptr,
    scale_ptr,
    width,
    y_row_stride,
    codes_row_stride,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    # The channel scales are parameters nothing in the decode graph writes.
    gate_scale = tl.load(channel_scale_ptr + cols, mask=mask, other=0.0)
    up_scale = tl.load(channel_scale_ptr + width + cols, mask=mask, other=0.0)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token_scale = tl.load(token_scale_ptr + row)
    y_row = y_ptr + row * y_row_stride
    gate = fp8_dequantize_unscaled(
        tl.load(y_row + cols, mask=mask, other=0.0), token_scale, gate_scale
    )
    up = fp8_dequantize_unscaled(
        tl.load(y_row + width + cols, mask=mask, other=0.0), token_scale, up_scale
    )
    # silu_and_mul's FP32 SwiGLU, rounded once to the 16-bit dtype it stores.
    act = (gate * tl.sigmoid(gate) * up).to(y_ptr.dtype.element_ty).to(tl.float32)
    act = tl.where(mask, act, 0.0)
    amax = tl.max(tl.abs(act), axis=0)
    codes = fp8_quantize_by_multiplier(act, fp8_token_multiplier(amax))
    tl.store(codes_ptr + row * codes_row_stride + cols, codes, mask=mask)
    tl.store(scale_ptr + row, fp8_token_scale(amax))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def triton_silu_and_mul_quantize_fp8(
    x: torch.Tensor,
    token_scales: torch.Tensor,
    channel_scales: torch.Tensor,
    *,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``silu_and_mul_quantize_fp8`` in one launch with one program per row.

    Each element is the scaled GEMM's 16-bit output
    (``fp8_dequantize_unscaled``), the SwiGLU ``silu(gate) * up`` is evaluated
    in FP32 and rounded once to ``x``'s dtype as ``silu_and_mul`` stores it,
    and that row is quantized as ``fp8_quantize_per_token`` would quantize it.

    Args:
        x: ``[M, 2 * I]`` BF16 or FP16 unscaled GEMM output (gate columns,
            then up columns) with a contiguous last axis.
        token_scales: FP32 ``[M, 1]`` or ``[M]`` per-token scales of the
            GEMM's FP8 input.
        channel_scales: FP32 ``[2 * I, 1]`` or ``[2 * I]`` per-channel weight
            scales of the GEMM.
        enable_pdl: Launch with Programmatic Dependent Launch.

    Returns:
        ``(codes, scales)``: contiguous FP8 E4M3 ``[M, I]`` codes and FP32
        ``[M, 1]`` scales of the activation.

    Raises:
        ValueError: A layout or dtype outside the above, or ``I`` above 16384.
    """
    if x.ndim != 2 or x.stride(-1) != 1 or x.shape[-1] % 2:
        raise ValueError(
            "x must be [M, 2 * I] with a contiguous last axis, got shape "
            f"{tuple(x.shape)} stride {x.stride()}"
        )
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"x must be BF16 or FP16, got {x.dtype}")
    m, width = x.shape[0], x.shape[1] // 2
    if width > _SILU_AND_MUL_FP8_MAX_INTERMEDIATE_SIZE:
        raise ValueError(
            f"I={width} exceeds the one-row-per-program limit "
            f"{_SILU_AND_MUL_FP8_MAX_INTERMEDIATE_SIZE}"
        )
    for name, scales, count in (
        ("token_scales", token_scales, m),
        ("channel_scales", channel_scales, 2 * width),
    ):
        if (
            scales.dtype != torch.float32
            or scales.numel() != count
            or not scales.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be {count} contiguous FP32 values, got "
                f"{scales.dtype} {tuple(scales.shape)}"
            )
    codes = torch.empty((m, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    if m == 0:
        return codes, scales
    block = triton.next_power_of_2(width)
    _silu_and_mul_quantize_fp8_kernel[(m,)](
        x,
        token_scales,
        channel_scales,
        codes,
        scales,
        width,
        x.stride(0),
        codes.stride(0),
        BLOCK=block,
        ENABLE_PDL=enable_pdl,
        num_warps=min(max(block // 512, 1), 16),
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return codes, scales


def triton_rmsnorm_quantize_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    residual: torch.Tensor | None,
    round_residual_sum_bf16: bool,
    x_scale: float | None,
    residual_scale: float | None,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """``rmsnorm_quantize_fp8`` by the Triton RMSNorm, whose launch also writes
    the per-token FP8 codes and scales of its output (``token_fp8_out``).

    Arguments and returns are those of ``rmsnorm_quantize_fp8``.
    """
    # The Triton RMSNorm module imports this module's FP8 helpers.
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm

    rows = x.numel() // x.shape[-1]
    codes = torch.empty((rows, x.shape[-1]), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    normed = rmsnorm(
        x,
        weight,
        eps,
        residual,
        enable_pdl=enable_pdl,
        round_residual_sum_bf16=round_residual_sum_bf16,
        x_scale=x_scale,
        residual_scale=residual_scale,
        token_fp8_out=(codes, scales),
    )
    if residual is None:
        return normed, None, codes, scales
    out, residual_sum = normed
    return out, residual_sum, codes, scales


@triton.jit
def _mxfp8_quantize_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    x_row_stride,
    out_row_stride,
    scale_row_stride,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    offs = group * 32 + tl.arange(0, 32)

    x = tl.load(x_ptr + row * x_row_stride + offs).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    exp = tl.ceil(tl.log2(amax / 448.0))
    exp = tl.clamp(exp, -127.0, 127.0)
    exp = tl.where(amax > 0, exp, -127.0)
    q = x * tl.exp2(-exp)
    q8 = q.to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    tl.store(out_ptr + row * out_row_stride + offs, q8)
    tl.store(scale_ptr + row * scale_row_stride + group, (exp + 127.0).to(tl.uint8))


@register_kernel(
    "quantization",
    "mxfp8",
    name="triton_quantize_mxfp8",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_quantize_mxfp8(
    x: torch.Tensor,
    enable_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16/FP16 tensor to MXFP8.

    The last dimension is quantized in groups of 32 values. The returned data
    has the same shape as ``x`` and FP8-E4M3 storage; the returned scales have
    shape ``x.shape[:-1] + (x.shape[-1] // 32,)`` and E8M0 byte encoding.
    """
    assert x.dtype in (
        torch.bfloat16,
        torch.float16,
    ), f"triton_quantize_mxfp8 input must be bf16/fp16, got {x.dtype}"
    M, N, x_row_stride = _flatten_to_2d(x)
    if N % 32 != 0:
        raise ValueError(
            "triton_quantize_mxfp8 requires the last dimension divisible by 32"
        )

    out = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scale_dtype = getattr(torch, "float8_e8m0fnu", torch.uint8)
    scales = torch.empty((*x.shape[:-1], N // 32), dtype=scale_dtype, device=x.device)

    out_M, _, out_row_stride = _flatten_to_2d(out)
    scales_M, _, scale_row_stride = _flatten_to_2d(scales)
    assert out_M == M and scales_M == M
    # enable_pdl is accepted for launch-site parity with other backends and unused here.

    _mxfp8_quantize_kernel[(M, N // 32)](
        x,
        out.view(torch.uint8),
        scales.view(torch.uint8),
        x_row_stride,
        out_row_stride,
        scale_row_stride,
        num_warps=1,
    )
    return out, scales


@triton.jit
def _mxfp4_quantize_block(x):
    max_normal: tl.constexpr = 6
    min_normal: tl.constexpr = 1
    amax = tl.max(tl.abs(x), axis=0)
    amax = amax.to(tl.int32, bitcast=True)
    amax = (amax + 0x200000).to(tl.uint32, bitcast=True) & 0xFF800000
    amax = amax.to(tl.float32, bitcast=True)
    scale_e8m0_unbiased = tl.log2(amax).floor() - 2
    scale_e8m0_unbiased = tl.clamp(scale_e8m0_unbiased, min=-127, max=127)
    # Add the bias before narrowing: the unbiased exponent is negative for
    # small blocks, and converting a negative float to uint8 is undefined.
    scale_byte = (scale_e8m0_unbiased + 127).to(tl.uint8)
    qx = x * tl.exp2(-scale_e8m0_unbiased)
    qx = qx.to(tl.uint32, bitcast=True)

    sign = qx & 0x80000000
    qx = qx ^ sign
    qx_fp32 = qx.to(tl.float32, bitcast=True)
    saturate_mask = qx_fp32 >= max_normal
    denormal_mask = (not saturate_mask) & (qx_fp32 < min_normal)
    normal_mask = not (saturate_mask | denormal_mask)

    denorm_exp: tl.constexpr = (127 - 1) + (23 - 1) + 1
    denorm_mask_int: tl.constexpr = denorm_exp << 23
    denorm_mask_float: tl.constexpr = tl.cast(denorm_mask_int, tl.float32, bitcast=True)
    denormal_x = qx_fp32 + denorm_mask_float
    denormal_x = denormal_x.to(tl.uint32, bitcast=True)
    denormal_x -= denorm_mask_int
    denormal_x = denormal_x.to(tl.uint8)

    normal_x = qx
    mant_odd = (normal_x >> (23 - 1)) & 1
    normal_x += 0xC11FFFFF
    normal_x += mant_odd
    normal_x = normal_x >> (23 - 1)
    normal_x = normal_x.to(tl.uint8)

    e2m1 = tl.full(x.shape, 0x7, dtype=tl.uint8)
    e2m1 = tl.where(normal_mask, normal_x, e2m1)
    e2m1 = tl.where(denormal_mask, denormal_x, e2m1)
    sign_lp = sign >> (23 + 8 - 1 - 2)
    sign_lp = sign_lp.to(tl.uint8)
    e2m1 = e2m1 | sign_lp
    e2m1 = tl.reshape(e2m1, [16, 2])
    evens, odds = tl.split(e2m1)
    return evens | (odds << 4), scale_byte


@triton.jit
def _mxfp4_quantize_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    M,
    x_row_stride,
    out_row_stride,
    scale_row_stride,
    N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    offs_k = pid_g * 32 + tl.arange(0, 32)
    x = tl.load(x_ptr + pid_m * x_row_stride + offs_k).to(tl.float32)

    packed, scale_byte = _mxfp4_quantize_block(x)
    pack_idx = tl.arange(0, 16)
    tl.store(out_ptr + pid_m * out_row_stride + pid_g * 16 + pack_idx, packed)
    tl.store(scale_ptr + pid_m * scale_row_stride + pid_g, scale_byte)


def mxfp4_quantize(
    x: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16/FP16 tensor to packed MXFP4.

    The last dimension is quantized in groups of 32 values. The returned data
    packs two E2M1 values per byte and returns one uint8 E8M0 scale per group.
    """
    assert x.dtype in (
        torch.bfloat16,
        torch.float16,
    ), f"mxfp4_quantize input must be bf16/fp16, got {x.dtype}"
    M, N, x_row_stride = _flatten_to_2d(x)
    if N % 32 != 0:
        raise ValueError("mxfp4_quantize requires the last dimension divisible by 32")

    out_shape = (*x.shape[:-1], N // 2)
    scale_shape = (*x.shape[:-1], N // 32)
    if out is None:
        out = torch.empty(out_shape, dtype=torch.uint8, device=x.device)
    else:
        assert out.shape == out_shape and out.dtype == torch.uint8
    if scales is None:
        scales = torch.empty(scale_shape, dtype=torch.uint8, device=x.device)
    else:
        assert scales.shape == scale_shape and scales.dtype == torch.uint8

    out_M, _, out_row_stride = _flatten_to_2d(out)
    scales_M, _, scale_row_stride = _flatten_to_2d(scales)
    assert out_M == M and scales_M == M

    grid = (M, N // 32)
    _mxfp4_quantize_kernel[grid](
        x,
        out,
        scales,
        M,
        x_row_stride,
        out_row_stride,
        scale_row_stride,
        N=N,
        num_warps=1,
    )
    return out, scales


@register_kernel(
    "quantization",
    "mxfp4",
    name="triton_quantize_mxfp4",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "scale_size": frozenset({32}),
        "scale_layout": frozenset({"linear"}),
        "has_global_scale": frozenset({False}),
        "scale_encoding": frozenset({"ue8m0"}),
    },
    priority=Priority.PORTABLE,
)
def triton_quantize_mxfp4(
    x: torch.Tensor,
    global_scale: float | None = None,
    scale_size: int = 32,
    scale_layout: str = "linear",
    enable_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if global_scale is not None:
        raise ValueError("triton MXFP4 quantization does not support global_scale")
    if scale_size != 32:
        raise ValueError(
            f"triton MXFP4 quantization requires scale_size=32, got {scale_size}"
        )
    if scale_layout != "linear":
        raise ValueError(
            "triton MXFP4 quantization requires scale_layout='linear', "
            f"got {scale_layout!r}"
        )
    return mxfp4_quantize(x)


NVFP4_BLOCK = 16


@triton.jit
def _mailbox_row_dirty(halves, sentinel_half: tl.constexpr):
    """Whether any BF16 element of the row still holds the sentinel's half."""
    return tl.max((halves == sentinel_half).to(tl.int32), axis=0) != 0


@triton.jit
def _rmsnorm_nvfp4_quant_kernel(
    x_ptr,
    weight_ptr,
    global_scale_ptr,
    out_ptr,
    scale_ptr,
    width: tl.constexpr,
    eps: tl.constexpr,
    weight_offset: tl.constexpr,
    sentinel_word: tl.constexpr,
    sentinel_half: tl.constexpr,
    MAILBOX: tl.constexpr,
    MAILBOX_BLOCK_WIDTH: tl.constexpr,
    MAILBOX_BLOCK_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    SF_BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    # flashinfer: sf = e4m3(gs * amax * rcp(6)), y = e2m1(x * rcp(sf * rcp(gs))).
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < width
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Dependents may launch now; their own wait still covers this grid's completion.
        tl.extra.cuda.gdc_launch_dependents()
    if MAILBOX:
        # One row-wide poll load over the blocks keeps the plain path's variance sum order bitwise.
        element = (
            (offsets // MAILBOX_BLOCK_WIDTH) * MAILBOX_BLOCK_STRIDE
            + row * MAILBOX_BLOCK_WIDTH
            + offsets % MAILBOX_BLOCK_WIDTH
        )
        half_ptr = x_ptr.to(tl.pointer_type(tl.int16)) + element
        halves = tl.load(half_ptr, mask=mask, other=0, volatile=True)
        while _mailbox_row_dirty(halves, sentinel_half):
            halves = tl.load(half_ptr, mask=mask, other=0, volatile=True)
        values = halves.to(tl.bfloat16, bitcast=True).to(tl.float32)
        words = tl.arange(0, BLOCK // 2)
        word_ptr = x_ptr.to(tl.pointer_type(tl.int32)) + (
            (words // (MAILBOX_BLOCK_WIDTH // 2)) * (MAILBOX_BLOCK_STRIDE // 2)
            + row * (MAILBOX_BLOCK_WIDTH // 2)
            + words % (MAILBOX_BLOCK_WIDTH // 2)
        )
        tl.store(word_ptr, tl.full([BLOCK // 2], sentinel_word, tl.int32))
    else:
        values = tl.load(x_ptr + row * width + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
    variance = tl.sum(values * values, axis=0) / width
    values *= tl.rsqrt(variance + eps)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    values *= (weight + weight_offset).to(tl.bfloat16).to(tl.float32)
    values = values.to(tl.bfloat16).to(tl.float32)
    # flashinfer's quantizer is flush-to-zero: a subnormal input is a zero to it.
    values = tl.where(tl.abs(values) < 1.1754944e-38, 0.0, values)
    blocks = tl.reshape(values, [BLOCK // SF_BLOCK, SF_BLOCK])
    amax = tl.max(tl.abs(blocks), axis=1)
    global_scale = tl.load(global_scale_ptr) + tl.zeros_like(amax)
    rcp_six = rcp_approx_ftz_f32(tl.full(amax.shape, 6.0, tl.float32))
    sf_value = tl.where(amax != 0.0, global_scale * (amax * rcp_six), 0.0)
    sf_e4m3 = sf_value.to(tl.float8e4nv)
    sf_f32 = sf_e4m3.to(tl.float32)
    out_scale = rcp_approx_ftz_f32(sf_f32 * rcp_approx_ftz_f32(global_scale))
    # A block whose E4M3 scale rounds to zero encodes zero values.
    out_scale = tl.where(sf_f32 != 0.0, out_scale, 0.0)
    scaled = tl.reshape(blocks * out_scale[:, None], [BLOCK // 2, 2])
    low, high = tl.split(scaled)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; mov.b32 $0, {b, b, b, b}; }",
        "=r,f,f",
        [low, high],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    half = tl.arange(0, BLOCK // 2)
    tl.store(
        out_ptr + row * (width // 2) + half,
        (packed & 0xFF).to(tl.uint8),
        mask=half < width // 2,
    )
    sf_index = tl.arange(0, BLOCK // SF_BLOCK)
    tl.store(
        scale_ptr + row * (width // SF_BLOCK) + sf_index,
        sf_e4m3.to(tl.uint8, bitcast=True),
        mask=sf_index < width // SF_BLOCK,
    )


@register_kernel(
    "quantization",
    "rmsnorm_nvfp4",
    name="triton_rmsnorm_nvfp4_quant",
    solution="triton",
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    priority=Priority.PORTABLE,
)
def triton_rmsnorm_nvfp4_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_offset: float,
    global_scale: torch.Tensor,
    mailbox_sentinel: int | None,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton kernel of :func:`tokenspeed_kernel.ops.quantization.rmsnorm_nvfp4_quant`."""
    if x.ndim != (2 if mailbox_sentinel is None else 3):
        raise ValueError(
            "x must be [rows, width] rows or a [blocks, rows, block_width] mailbox"
        )
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("x must be a BF16 GPU tensor")
    if mailbox_sentinel is None:
        rows, width = x.shape
        block_width = block_stride = width
    else:
        blocks, rows, block_width = x.shape
        width = blocks * block_width
        block_stride = x.stride(0)
    if width % NVFP4_BLOCK:
        raise ValueError(f"width must be a multiple of {NVFP4_BLOCK}, got {width}")
    if weight.shape != (width,) or weight.device != x.device:
        raise ValueError("weight must be colocated and match x's final dimension")
    if global_scale.numel() != 1 or global_scale.dtype != torch.float32:
        raise ValueError("global_scale must be one FP32 value")
    if mailbox_sentinel is not None:
        if not 0 <= mailbox_sentinel <= 0xFFFFFFFF or (mailbox_sentinel & 0xFFFF) != (
            mailbox_sentinel >> 16
        ):
            raise ValueError("the mailbox sentinel is one word whose halves agree")
        if width & (width - 1) or block_width & (block_width - 1):
            raise ValueError("a mailbox needs power-of-two row and block widths")
        if x.stride()[1:] != (block_width, 1) or block_stride < rows * block_width:
            raise ValueError(
                "a mailbox must be the first rows of whole contiguous blocks"
            )
    values = x if mailbox_sentinel is not None else x.contiguous()
    packed = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    # flashinfer's consumers may touch the round_up(rows, 16) tail; keep that storage.
    padded_rows = (rows + 15) // 16 * 16
    scales = torch.empty(
        (padded_rows, width // NVFP4_BLOCK), dtype=torch.uint8, device=x.device
    )[:rows]
    if rows == 0:
        return packed, scales
    block = triton.next_power_of_2(width)
    if block > 65536:
        raise ValueError("the normalized dimension is too wide for one Triton block")
    use_pdl = enable_pdl and current_platform().is_hopper_plus
    launch = {"launch_pdl": True} if use_pdl else {}
    sentinel = 0 if mailbox_sentinel is None else mailbox_sentinel
    _rmsnorm_nvfp4_quant_kernel[(rows,)](
        values,
        weight,
        global_scale,
        packed,
        scales,
        width=width,
        eps=eps,
        weight_offset=weight_offset,
        # The kernel compares int16 halves and stores int32 words: signed images.
        sentinel_word=sentinel - (1 << 32) if sentinel >= 1 << 31 else sentinel,
        sentinel_half=(sentinel & 0xFFFF) - (1 << 16 if sentinel & 0x8000 else 0),
        MAILBOX=mailbox_sentinel is not None,
        MAILBOX_BLOCK_WIDTH=block_width,
        MAILBOX_BLOCK_STRIDE=block_stride,
        BLOCK=block,
        SF_BLOCK=NVFP4_BLOCK,
        ENABLE_PDL=use_pdl,
        num_warps=8,
        **launch,
    )
    return packed, scales


__all__ = [
    "fp8_quantize",
    "mxfp4_quantize",
    "triton_quantize_fp8_roundtrip",
    "triton_quantize_mxfp4",
    "triton_rmsnorm_nvfp4_quant",
    "triton_quantize_fp8_with_scale",
    "triton_quantize_fp8_group32_packed_ue8m0",
    "triton_quantize_fp8_group32_packed_concat",
]


@triton.jit
def _fp8_group32_ue8m0_quantize(X, Q, S, K: tl.constexpr, X0: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    row = group // (K // 32)
    column = (group % (K // 32)) * 32 + tl.arange(0, 32)
    values = tl.load(X + row * X0 + column).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(values), 0), 1.0e-4)
    raw = amax * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    inverse_scale = 1.0 / scale
    quantized = (values * inverse_scale).to(tl.float8e4nv)
    tl.store(Q + row * K + column, quantized)
    tl.store(S + group, exponent.to(tl.uint8))


@register_kernel(
    "quantization",
    "fp8_with_scale",
    name="triton_quantize_fp8_group32_ue8m0",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "granularity": frozenset({"token_group_32"}),
        "scale_encoding": frozenset({"ue8m0"}),
    },
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8_group32_ue8m0(
    x: torch.Tensor,
    granularity: str,
    group_size: int,
    scale_encoding: str,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize group-32 E4M3 data with UE8M0 scales, matching V4.1 act_quant.

    Args:
        x: [M,K] floating input with contiguous K divisible by 32.
        granularity: Must be ``token_group``.
        group_size: Must be 32.
        scale_encoding: Must be ``ue8m0``.
        enable_pdl: Accepted for the shared interface; this kernel has no PDL.

    Returns:
        FP8 [M,K] data and uint8 UE8M0 [M,K/32] scales.
    """
    if (
        x.ndim != 2
        or x.shape[1] % 32
        or x.stride(1) != 1
        or granularity != "token_group"
        or group_size != 32
        or scale_encoding != "ue8m0"
    ):
        raise ValueError(
            "FP8 UE8M0 quantization requires [M,K] with contiguous K divisible by 32"
        )
    quantized = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(
        (x.shape[0], x.shape[1] // 32), dtype=torch.uint8, device=x.device
    )
    if x.numel():
        _fp8_group32_ue8m0_quantize[(x.numel() // 32,)](
            x,
            quantized,
            scales,
            K=x.shape[1],
            X0=x.stride(0),
            num_warps=1,
            num_stages=1,
        )
    return quantized, scales


_FP8_GROUP32_PACKED_BLOCK_M: int = 16


@triton.jit(do_not_specialize=["rows", "s_col_stride"])
def _fp8_group32_ue8m0_quantize_packed_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    rows,
    x_row_stride,
    q_row_stride,
    s_col_stride,
    block_m: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Quantize [M, K] into E4M3 codes and MN-major packed UE8M0 scales.

    Each program handles a [block_m, 128] tile (four contiguous 32-element
    groups per row) and packs their four UE8M0 exponent bytes into one int32
    word stored coalesced across rows in MN-major layout.
    """
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row_block = tl.program_id(0).to(tl.int64)
    word = tl.program_id(1).to(tl.int64)
    row_idx = row_block * block_m + tl.arange(0, block_m).to(tl.int64)
    row_mask = row_idx < rows
    col = word * 128 + tl.arange(0, 128)
    values = tl.load(
        x_ptr + row_idx[:, None] * x_row_stride + col[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    grouped = tl.reshape(values, (block_m, 4, 32))
    amax = tl.maximum(tl.max(tl.abs(grouped), axis=2), 1.0e-4)
    raw = amax * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    inv_scale = 1.0 / scale
    quantized = tl.reshape(grouped * inv_scale[:, :, None], (block_m, 128)).to(
        tl.float8e4nv
    )
    tl.store(
        q_ptr + row_idx[:, None] * q_row_stride + col[None, :],
        quantized,
        mask=row_mask[:, None],
    )
    packed = tl.sum(
        exponent << (tl.arange(0, 4) * 8)[None, :],
        axis=1,
    )
    packed_out = tl.where(row_mask, packed, 0)
    tl.store(
        s_ptr + word * s_col_stride + row_idx,
        packed_out,
        mask=row_idx < s_col_stride,
    )


def _alloc_packed_fp8_group32_outputs(
    rows: int, width: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate contiguous E4M3 codes and MN-major packed int32 scales.

    Args:
        rows: Number of rows ``M``.
        width: Number of columns ``K`` (must be divisible by 128).
        device: Target tensor device.

    Returns:
        Tuple of ``(codes, scales, scale_stride)`` where ``codes`` is
        ``[rows, width]`` E4M3, ``scales`` is ``[rows, width // 128]`` int32
        strided ``(1, scale_stride)``, and ``scale_stride`` is
        ``round_up(rows, 4)``.
    """
    scale_stride = (rows + 3) // 4 * 4
    codes = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty(
        (width // 128 * scale_stride,), dtype=torch.int32, device=device
    ).as_strided((rows, width // 128), (1, scale_stride))
    return codes, scales, scale_stride


def _launch_fp8_group32_packed(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    scale_stride: int,
    *,
    enable_pdl: bool,
) -> None:
    """Launch the packed group-32 UE8M0 quantization kernel for one view.

    Writes quantized E4M3 codes into ``codes`` and packed int32 UE8M0 scale
    words into ``scales`` in place.

    Args:
        x: 2D ``[M, K]`` BF16/FP16 input view with unit inner stride and
            ``K % 128 == 0``.
        codes: Destination ``[M, K]`` E4M3 tensor slice written in place.
        scales: Destination ``[M, K // 128]`` MN-major int32 slice written in
            place.
        scale_stride: Column stride of ``scales`` (``round_up(M, 4)``).
        enable_pdl: Whether to enable Programmatic Dependent Launch.
    """
    rows, width = x.shape
    if rows == 0 or width == 0:
        return
    grid = (triton.cdiv(rows, _FP8_GROUP32_PACKED_BLOCK_M), width // 128)
    kernel_launcher(_fp8_group32_ue8m0_quantize_packed_kernel, grid)(
        x,
        codes,
        scales,
        rows,
        x.stride(0),
        codes.stride(0),
        scale_stride,
        block_m=_FP8_GROUP32_PACKED_BLOCK_M,
        enable_pdl=enable_pdl,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@register_kernel(
    "quantization",
    "fp8_with_scale",
    name="triton_quantize_fp8_group32_packed_ue8m0",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={
        "granularity": frozenset({"token_group_32"}),
        "scale_encoding": frozenset({"packed_ue8m0"}),
        "scale_layout": frozenset({"mn_major"}),
    },
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8_group32_packed_ue8m0(
    x: torch.Tensor,
    granularity: str,
    group_size: int,
    scale_encoding: str,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] rows to E4M3 with MN-major packed int32 UE8M0 scales.

    Produces the exact group-32 UE8M0 quantization of
    ``triton_quantize_fp8_group32_ue8m0`` in the TMA-aligned MN-major int32
    layout consumed directly by Blackwell ``fp8_projection`` (DeepGEMM).

    Args:
        x: ``[M, K]`` BF16 or FP16 tensor with unit inner stride and
            ``K % 128 == 0``.
        granularity: Must be ``"token_group"``.
        group_size: Must be ``32``.
        scale_encoding: Must be ``"packed_ue8m0"``.
        enable_pdl: Request Programmatic Dependent Launch when supported.

    Returns:
        Contiguous E4M3 codes ``[M, K]`` and MN-major int32 scales
        ``[M, K // 128]`` strided ``(1, round_up(M, 4))``.
    """
    if (
        not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.ndim != 2
        or x.shape[1] <= 0
        or x.shape[1] % 128
        or x.stride(1) != 1
        or granularity != "token_group"
        or group_size != 32
        or scale_encoding != "packed_ue8m0"
    ):
        raise ValueError(
            "Packed group-32 FP8 UE8M0 quantization requires 2D CUDA BF16/FP16 "
            "[M, K] with unit inner stride and positive K divisible by 128"
        )
    codes, scales, scale_stride = _alloc_packed_fp8_group32_outputs(
        x.shape[0], x.shape[1], x.device
    )
    use_pdl = enable_pdl and pdl_enabled()
    _launch_fp8_group32_packed(x, codes, scales, scale_stride, enable_pdl=use_pdl)
    return codes, scales


@register_kernel(
    "quantization",
    "fp8_group32_packed_concat",
    name="triton_quantize_fp8_group32_packed_concat",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16, torch.float16}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_quantize_fp8_group32_packed_concat(
    tensors: Sequence[torch.Tensor],
    *,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and concatenate 2D tensors into packed group-32 FP8 outputs.

    Writes each input tensor directly into its disjoint column slice of the
    shared E4M3 code buffer and MN-major packed int32 UE8M0 scale buffer,
    avoiding an intermediate BF16/FP16 ``torch.cat`` materialization.

    Args:
        tensors: Non-empty sequence of 2D ``[M, K_i]`` tensors sharing rows,
            dtype, and device, each with unit inner stride and positive
            ``K_i % 128 == 0``.
        enable_pdl: Request Programmatic Dependent Launch when supported.

    Returns:
        Contiguous E4M3 codes ``[M, sum(K_i)]`` and MN-major int32 scales
        ``[M, sum(K_i) // 128]`` strided ``(1, round_up(M, 4))``.
    """
    if not tensors:
        raise ValueError("quantize_fp8_group32_packed_concat requires >= 1 tensor")
    first = tensors[0]
    if (
        first.ndim != 2
        or first.dtype not in (torch.bfloat16, torch.float16)
        or not first.is_cuda
    ):
        raise ValueError(
            "quantize_fp8_group32_packed_concat requires 2D CUDA BF16/FP16 tensors"
        )
    rows = first.shape[0]
    total_width = 0
    for tensor in tensors:
        if (
            tensor.ndim != 2
            or tensor.shape[0] != rows
            or tensor.shape[1] <= 0
            or tensor.shape[1] % 128
            or tensor.stride(1) != 1
            or tensor.dtype != first.dtype
            or tensor.device != first.device
        ):
            raise ValueError(
                "quantize_fp8_group32_packed_concat requires matching rows, "
                "dtype, device, unit inner stride, and K_i divisible by 128"
            )
        total_width += tensor.shape[1]
    codes, scales, scale_stride = _alloc_packed_fp8_group32_outputs(
        rows, total_width, first.device
    )
    use_pdl = enable_pdl and pdl_enabled()
    col_offset = 0
    word_offset = 0
    for tensor in tensors:
        width = tensor.shape[1]
        words = width // 128
        _launch_fp8_group32_packed(
            tensor,
            codes[:, col_offset : col_offset + width],
            scales[:, word_offset : word_offset + words],
            scale_stride,
            enable_pdl=use_pdl,
        )
        col_offset += width
        word_offset += words
    return codes, scales


@triton.jit
def _gated_fp8_quantize_kernel(
    x_ptr,
    gate_ptr,
    norm_ptr,
    out_ptr,
    scale_ptr,
    x_stride,
    gate_stride,
    columns,
    eps,
    HEAD_DIM: tl.constexpr,
    HAS_NORM: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = columns // 128
    head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col = tl.arange(0, BLOCK_D)
    valid = (head[:, None] < columns // HEAD_DIM) & (col[None, :] < HEAD_DIM)
    offsets = head[:, None] * HEAD_DIM + col[None, :]
    gate = tl.load(gate_ptr + row * gate_stride + offsets, valid, 0).to(tl.float32)
    if HAS_NORM:
        weight = tl.load(norm_ptr + col, col < HEAD_DIM, 0).to(tl.float32)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    value = tl.load(x_ptr + row * x_stride + offsets, valid, 0).to(tl.float32)
    if HAS_NORM:
        variance = tl.sum(value * value, axis=1) / HEAD_DIM
        value = value * tl.rsqrt(variance + eps)[:, None] * weight[None, :]
    value = (value * tl.sigmoid(gate)).to(x_ptr.dtype.element_ty).to(tl.float32)
    if HEAD_DIM != BLOCK_D:
        # Remove per-head padding before forming the 128-element FP8 groups.
        linear = tl.arange(0, BLOCK_H * BLOCK_D)
        source = linear // HEAD_DIM * BLOCK_D + linear % HEAD_DIM
        value = tl.gather(
            value.reshape(BLOCK_H * BLOCK_D),
            tl.minimum(source, BLOCK_H * BLOCK_D - 1),
            axis=0,
        )
    value = value.reshape(BLOCK_H * BLOCK_D // 128, 128)
    # Match the native quantizer's input rounding and reciprocal scale convention.
    floor = tl.full((), 1e-10, tl.float32).to(x_ptr.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(value), axis=1), floor)
    quant_scale = tl.div_rn(448.0, amax)
    scale = tl.div_rn(1.0, quant_scale)
    quantized = tl.clamp(value * quant_scale[:, None], -448.0, 448.0)
    local_group = tl.arange(0, BLOCK_H * BLOCK_D // 128)
    group = tl.program_id(1) * (BLOCK_H * HEAD_DIM // 128) + local_group
    valid_group = (local_group < BLOCK_H * HEAD_DIM // 128) & (group < groups)
    offsets = group[:, None] * 128 + tl.arange(0, 128)[None, :]
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * columns + offsets, quantized, valid_group[:, None])
    tl.store(scale_ptr + row * groups + group, scale, valid_group)


@triton.jit(do_not_specialize=["M", "SA"])
def _rmsnorm_fp8_group32_ue8m0(
    X,
    W,
    N,
    Q,
    S,
    M,
    X0,
    SA,
    K: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    LAYOUT: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    RETURN_NORMALIZED: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    RSTD=None,
):
    # Padding-only programs wait too: the scale buffer may reuse memory the
    # upstream kernel still reads.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    _rmsnorm_fp8_group32_ue8m0_row(
        tl.program_id(0).to(tl.int64),
        X,
        W,
        N,
        Q,
        S,
        M,
        X0,
        SA,
        K,
        EPS,
        BLOCK,
        LAYOUT,
        PADDED_GROUPS,
        RETURN_NORMALIZED,
        RSTD,
    )


@triton.jit
def _rmsnorm_fp8_group32_ue8m0_row(
    row,
    X,
    W,
    N,
    Q,
    S,
    M,
    X0,
    SA,
    K: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    LAYOUT: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    RETURN_NORMALIZED: tl.constexpr,
    RSTD,
):
    """Row ``row`` of :func:`_rmsnorm_fp8_group32_ue8m0` (a padding row too)."""
    col = tl.arange(0, BLOCK)
    groups = tl.arange(0, BLOCK // 32)
    k_tiles: tl.constexpr = (K + 127) // 128
    if row < M:
        x = tl.load(X + row * X0 + col, col < K, 0).to(tl.float32)
        w = tl.load(W + col, col < K, 0).to(tl.float32)
        if RSTD is None:
            inv = tl.rsqrt(tl.sum(x * x, 0) / K + EPS)
        else:
            inv = tl.load(RSTD + row)
        normalized = (x * inv * w).to(X.dtype.element_ty)
        if RETURN_NORMALIZED:
            tl.store(N + row * K + col, normalized, col < K)
        values = tl.reshape(normalized.to(tl.float32), (BLOCK // 32, 32))
        raw = tl.maximum(tl.max(tl.abs(values), 1), 1e-4) * (1.0 / 448.0)
        bits = raw.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        quantized = tl.reshape(
            values * (1.0 / (exponent << 23).to(tl.float32, bitcast=True))[:, None],
            (BLOCK,),
        ).to(tl.float8e4nv)
        tl.store(Q + row * K + col, quantized, col < K)
        if LAYOUT == "packed" or LAYOUT == "packed_int16":
            # Each MN-major word contains adjacent UE8M0 exponent bytes.
            pack: tl.constexpr = 2 if LAYOUT == "packed_int16" else 4
            words: tl.constexpr = BLOCK // (32 * pack)
            packed = tl.sum(
                tl.reshape(tl.where(groups < K // 32, exponent, 0), (words, pack))
                << (tl.arange(0, pack) * 8)[None, :],
                1,
            )
            word = tl.arange(0, words).to(tl.int64)
            tl.store(S + word * SA + row, packed, word < K // (32 * pack))
        else:
            if LAYOUT == "swizzled":
                offsets = _fp8_swizzled_scale_offset(row, groups, k_tiles)
            else:
                offsets = row * (K // 32) + groups
            tl.store(S + offsets, exponent.to(tl.uint8), groups < K // 32)
    if LAYOUT == "swizzled":
        # The grid covers every row of the last 128-row tile. Padding rows and
        # the scale columns past K/32 read as zero; each program owns its row.
        padded = tl.arange(0, PADDED_GROUPS)
        padding = (padded < k_tiles * 4) & ((padded >= K // 32) | (row >= M))
        offsets = _fp8_swizzled_scale_offset(row, padded, k_tiles)
        tl.store(S + offsets, tl.zeros((PADDED_GROUPS,), tl.uint8), padding)


@register_kernel(
    "quantization",
    "gated_fp8",
    name="triton_gated_fp8_quantize",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(("x", "gate"), "dense", {torch.bfloat16}),
    traits={},
    priority=Priority.SPECIALIZED,
)
def triton_gated_fp8_quantize(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None,
    eps: float,
    enable_pdl: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-head RMSNorm, sigmoid gating, and per-128 FP8 quantization."""
    if x.ndim != 2 or x.shape[-1] % 128 or x.stride(-1) != 1:
        raise ValueError(
            "Gated FP8 quantization requires rows of contiguous 128-element groups"
        )
    if (
        gate.shape != x.shape
        or gate.dtype != x.dtype
        or gate.device != x.device
        or gate.stride(-1) != 1
    ):
        raise ValueError("Gate must match input rows, dtype and device")
    if norm_weight is not None and (
        norm_weight.ndim != 1
        or norm_weight.numel() == 0
        or x.shape[1] % norm_weight.numel() != 0
        or norm_weight.device != x.device
        or norm_weight.stride(0) != 1
        or eps <= 0
    ):
        raise ValueError(
            "RMSNorm requires a contiguous weight whose length divides the row "
            "and positive epsilon"
        )
    rows, columns = x.shape
    head_dim = norm_weight.numel() if norm_weight is not None else 128
    groups = columns // 128
    # Tile boundaries must align with both whole heads and whole FP8 groups.
    block_h = triton.next_power_of_2(
        max(128 // math.gcd(head_dim, 128), triton.cdiv(1024, head_dim))
    )
    values = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, groups), device=x.device, dtype=torch.float32)
    if rows:
        _gated_fp8_quantize_kernel[(rows, triton.cdiv(columns, block_h * head_dim))](
            x,
            gate,
            norm_weight,
            values,
            scales,
            x.stride(0),
            gate.stride(0),
            columns,
            eps,
            HEAD_DIM=head_dim,
            HAS_NORM=norm_weight is not None,
            ENABLE_PDL=enable_pdl,
            BLOCK_H=block_h,
            BLOCK_D=triton.next_power_of_2(head_dim),
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return values, scales


class RmsnormFp8Group32Buffers(NamedTuple):
    """The outputs and launch geometry of _rmsnorm_fp8_group32_ue8m0."""

    # The BF16 normalized rows, or None.
    normalized: torch.Tensor | None
    # The E4M3 codes.
    quantized: torch.Tensor
    # The group-32 scales in the requested layout.
    scales: torch.Tensor
    # The number of row programs to launch.
    rows: int
    # The scale row stride the kernel takes.
    scale_stride: int


def rmsnorm_fp8_group32_buffers(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale_layout: str,
    return_normalized: bool,
) -> RmsnormFp8Group32Buffers:
    """Check the inputs of ``triton_rmsnorm_fp8_group32_ue8m0`` and allocate its outputs.

    Args:
        x: BF16 [M, K] rows with unit column stride, K a multiple of 32.
        weight: Contiguous BF16 [K] norm weight on the device of x.
        eps: Positive norm epsilon.
        scale_layout: "canonical" (uint8 [M, K/32]), "swizzled" (1-D F8_128x4
            bytes, M padded to a multiple of 128), "packed" (int32 [M, K/128]
            words, K a multiple of 128) or "packed_int16" (int16 [M, K/64],
            K a multiple of 64).
        return_normalized: Whether to allocate the BF16 normalized rows; when
            False, the first element is None.

    Returns:
        A RmsnormFp8Group32Buffers with the normalized rows (or None), the
        E4M3 codes, the scales in scale_layout, the number of row programs to
        launch and the scale row stride.
    """
    if scale_layout not in ("canonical", "swizzled", "packed", "packed_int16"):
        raise ValueError(f"unsupported group-32 scale layout: {scale_layout!r}")
    if (
        x.ndim != 2
        or x.device.type not in ("cuda", "npu")
        or x.dtype != torch.bfloat16
        or x.shape[1] <= 0
        or x.shape[1] % 32
        or x.stride(1) != 1
        or weight.shape != (x.shape[1],)
        or not weight.is_contiguous()
        or weight.dtype != x.dtype
        or weight.device != x.device
        or eps <= 0
    ):
        raise ValueError("Expected BF16 [M,K] input and [K] weight, K divisible by 32")
    if scale_layout == "packed" and x.shape[1] % 128:
        raise ValueError("Packed group-32 scales need K divisible by 128")
    if scale_layout == "packed_int16" and x.shape[1] % 64:
        raise ValueError("Two packed scale bytes need K divisible by 64")
    m, k = x.shape
    normalized = (
        torch.empty_like(x, memory_format=torch.contiguous_format)
        if return_normalized
        else None
    )
    quantized = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    # Only the swizzled layout pads its row count; the kernel's padding-only
    # programs zero the bytes the GEMM reads past M and past K/32.
    rows = triton.cdiv(m, 128) * 128 if scale_layout == "swizzled" else m
    scale_stride = 0
    if scale_layout == "swizzled":
        scales = torch.empty(
            (rows * triton.cdiv(k, 128) * 4,), dtype=torch.uint8, device=x.device
        )
    elif scale_layout == "packed_int16":
        scale_stride = m
        scales = torch.empty_strided(
            (m, k // 64), (1, m), dtype=torch.int16, device=x.device
        )
    elif scale_layout == "packed":
        # MN-major words with the token count padded to four, so each column
        # starts 16-byte aligned for TMA; the row stride stays one.
        scale_stride = (m + 3) // 4 * 4
        scales = torch.empty(
            k // 128 * scale_stride, dtype=torch.int32, device=x.device
        ).as_strided((m, k // 128), (1, scale_stride))
    else:
        scales = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    return RmsnormFp8Group32Buffers(normalized, quantized, scales, rows, scale_stride)


@register_kernel(
    "quantization",
    "rmsnorm_fp8_group32_ue8m0",
    name="triton_rmsnorm_fp8_group32_ue8m0",
    solution="triton",
    capability=(
        CapabilityRequirement(vendors=frozenset({"ascend"}))
        if current_platform().is_ascend_950
        else CapabilityRequirement(vendors=frozenset({"amd", "nvidia"}))
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={"ascend_tile_norm_geometry": frozenset({False, True})},
    priority=Priority.PORTABLE,
)
def triton_rmsnorm_fp8_group32_ue8m0(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale_layout: str,
    return_normalized: bool,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Normalize BF16 rows, quantize to FP8, and emit group-32 UE8M0 scales.

    The scales follow ``scale_layout``: ``"canonical"`` uint8 ``[M, K/32]``,
    ``"swizzled"`` the 1-D F8_128x4 bytes ``mm(prepacked_scales=True)`` reads,
    or ``"packed"`` int32 ``[M, K/128]`` words that ``fp8_projection`` reads.
    When ``return_normalized`` is ``False``, the BF16 normalized tensor is
    neither allocated nor stored, and ``None`` is returned in its slot.

    Returns:
        Tuple of normalized BF16 rows (or ``None``), E4M3 codes, and scales.
    """
    buffers = rmsnorm_fp8_group32_buffers(
        x, weight, eps, scale_layout, return_normalized
    )
    m, k = x.shape
    if m:
        # Match the Ascend reference's reduction order and reciprocal square
        # root. A different FP32 statistic can change a BF16 midpoint.
        rstd = (
            torch.rsqrt(x.float().square().mean(-1) + eps)
            if x.device.type == "npu"
            else None
        )
        enable_pdl = pdl_enabled()
        kernel_launcher(_rmsnorm_fp8_group32_ue8m0, (buffers.rows,))(
            x,
            weight,
            buffers.normalized if buffers.normalized is not None else x,
            buffers.quantized,
            buffers.scales,
            m,
            x.stride(0),
            buffers.scale_stride,
            k,
            eps,
            triton.next_power_of_2(k),
            scale_layout,
            triton.next_power_of_2(triton.cdiv(k, 128) * 4),
            return_normalized,
            enable_pdl,
            num_warps=4,
            RSTD=rstd,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return buffers.normalized, buffers.quantized, buffers.scales


register_triton_warmup(
    _rmsnorm_fp8_group32_ue8m0,
    variants=({"RETURN_NORMALIZED": (False, True)},),
)


@cached_launch
@triton.jit
def _silu_and_mul_fp8_group32_ue8m0(
    X,
    Q,
    S,
    X0,
    I: tl.constexpr,
    LIMIT: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # silu(gate) * up rounded to BF16 exactly as _silu_and_mul_kernel, then
    # quantized like _fp8_group32_ue8m0_quantize.
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = column < I
    gate = tl.load(X + row * X0 + column, mask, 0.0).to(tl.float32)
    up = tl.load(X + row * X0 + I + column, mask, 0.0).to(tl.float32)
    if HAS_LIMIT:
        gate = tl.minimum(gate, LIMIT)
        up = tl.clamp(up, -LIMIT, LIMIT)
    values = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    groups = tl.reshape(values, (BLOCK // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(groups), 1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    inverse_scale = 1.0 / (exponent << 23).to(tl.float32, bitcast=True)
    quantized = tl.reshape(groups * inverse_scale[:, None], (BLOCK,))
    tl.store(Q + row * I + column, quantized.to(tl.float8e4nv), mask)
    group = tl.program_id(1) * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(S + row * (I // 32) + group, exponent.to(tl.uint8), group < I // 32)


@register_kernel(
    "quantization",
    "silu_and_mul_fp8_group32_ue8m0",
    name="triton_silu_and_mul_fp8_group32_ue8m0",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_silu_and_mul_fp8_group32_ue8m0(
    x: torch.Tensor, limit: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 codes and UE8M0 group-32 scales of BF16 silu(gate) * up."""
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or x.shape[1] % 64
        or x.stride(1) != 1
        or (limit is not None and limit <= 0)
    ):
        raise ValueError(
            "Expected BF16 [M, 2I] gate/up rows with contiguous columns, I % 32 == 0"
        )
    m, inner = x.shape[0], x.shape[1] // 2
    quantized = torch.empty((m, inner), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((m, inner // 32), dtype=torch.uint8, device=x.device)
    block = min(1024, triton.next_power_of_2(inner))
    if m:
        _silu_and_mul_fp8_group32_ue8m0[(m, triton.cdiv(inner, block))](
            x,
            quantized,
            scales,
            x.stride(0),
            inner,
            0.0 if limit is None else limit,
            limit is not None,
            block,
            num_warps=4,
        )
    return quantized, scales


@triton.jit
def _fp8_swizzled_scale_offset(row, column, K_TILES: tl.constexpr):
    # Equivalent to [Mtiles,4,32,Ktiles,4].transpose(1,3).contiguous().
    return (
        (row // 128 * K_TILES + column // 4) * 512
        + row % 32 * 16
        + row // 32 % 4 * 4
        + column % 4
    )


@triton.jit(
    do_not_specialize=["M"],
)
def _fp8_group32_ue8m0_quantize_swizzled(
    X,
    Q,
    S,
    M,
    X0,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0).to(tl.int64)
    k_tiles = tl.cdiv(K, 128)
    if pid * GROUPS < M * (K // 32):
        group = pid * GROUPS + tl.arange(0, GROUPS)
        row = group // (K // 32)
        scale_column = group % (K // 32)
        column = scale_column[:, None] * 32 + tl.arange(0, 32)[None, :]
        values = tl.load(X + row[:, None] * X0 + column, row[:, None] < M, 0.0).to(
            tl.float32
        )
        # Preserve the original quantizer's exact arithmetic and rounding boundary.
        amax = tl.maximum(tl.max(tl.abs(values), 1), 1.0e-4)
        raw = amax * (1.0 / 448.0)
        bits = raw.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = (exponent << 23).to(tl.float32, bitcast=True)
        quantized = tl.div_rn(values, scale[:, None]).to(tl.float8e4nv)
        tl.store(Q + row[:, None] * K + column, quantized, row[:, None] < M)
        scale_offset = _fp8_swizzled_scale_offset(row, scale_column, k_tiles)
        tl.store(S + scale_offset, exponent.to(tl.uint8), row < M)

    # Padding writes have disjoint addresses from all live scale stores. Each
    # program owns a fixed slice, so no memset/copy or cross-CTA barrier is needed.
    if M % 128 != 0 or K % 128 != 0:
        padded_columns = k_tiles * 4
        index = pid * ZERO_BLOCK + tl.arange(0, ZERO_BLOCK)
        pad_row, pad_column = index // padded_columns, index % padded_columns
        padding = (index < tl.cdiv(M, 128) * 128 * padded_columns) & (
            (pad_row >= M) | (pad_column >= K // 32)
        )
        offset = _fp8_swizzled_scale_offset(pad_row, pad_column, k_tiles)
        tl.store(S + offset, 0, padding)


def _quantize_fp8_group32_swizzled(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact group-32 quantization in the prepared GEMM's F8_128x4 layout."""
    m, k = x.shape
    quantized = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scale_count = triton.cdiv(m, 128) * 128 * triton.cdiv(k, 128) * 4
    scales = torch.empty((scale_count,), dtype=torch.uint8, device=x.device)
    if m:
        # Small inputs need enough independent CTAs; large inputs amortize
        # address/reduction overhead across more groups per CTA. These static
        # work sizes never depend on input values or request history.
        total_groups = m * (k // 32)
        if total_groups <= 1024:
            groups = 4
        elif total_groups <= 8192:
            groups = 16
        elif total_groups <= 131072:
            groups = 32
        else:
            groups = 64
        zero_block = 256
        programs = max(
            triton.cdiv(m * (k // 32), groups), triton.cdiv(scale_count, zero_block)
        )
        enable_pdl = pdl_enabled()
        kernel_launcher(_fp8_group32_ue8m0_quantize_swizzled, (programs,))(
            x,
            quantized,
            scales,
            m,
            x.stride(0),
            k,
            groups,
            zero_block,
            enable_pdl,
            num_warps=4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return quantized, scales


register_triton_warmup(
    _fp8_group32_ue8m0_quantize_swizzled,
    variants=({"GROUPS": (4, 16, 32, 64)},),
)


@triton.jit
def _dequantize_fp8_block(
    q,
    scales,
    out,
    size,
    N: tl.constexpr,
    K: tl.constexpr,
    SN: tl.constexpr,
    SK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    col = index % K
    row = index // K % N
    expert = index // (N * K)
    code = tl.load(q + index, index < size, other=0.0).to(tl.float32)
    scale = tl.load(
        scales + (expert * SN + row // 128) * SK + col // 128, index < size, other=0.0
    )
    tl.store(out + index, (code * scale).to(tl.bfloat16), index < size)


@register_kernel(
    "quantization",
    "dequantize_fp8_block",
    name="triton_dequantize_fp8_block",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("x", "dense", (torch.float8_e4m3fn,)),
    features={"batch_invariant", "cuda_graph"},
    priority=Priority.REFERENCE,
)
def triton_dequantize_fp8_block(codes, scales):
    """Decode E4M3 block weights through an FP32 product into temporary BF16."""
    out = torch.empty(codes.shape, dtype=torch.bfloat16, device=codes.device)
    n, k = codes.shape[-2:]
    if out.numel():
        _dequantize_fp8_block[(triton.cdiv(out.numel(), 1024),)](
            codes,
            scales,
            out,
            out.numel(),
            n,
            k,
            (n + 127) // 128,
            (k + 127) // 128,
            1024,
        )
    return out


@triton.jit
def _nvfp4_to_mxfp8_kernel(
    packed_ptr,
    block_scale_ptr,
    decode_scale_ptr,
    output_ptr,
    output_scale_ptr,
    rows_per_expert,
    row_start,
    K: tl.constexpr,
    SHARDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) + row_start
    group = tl.program_id(1)
    offsets = group * 32 + tl.arange(0, 32)
    packed = tl.load(packed_ptr + row * (K // 2) + offsets // 2)
    code = (packed >> ((offsets % 2) * 4)) & 15
    magnitude = code & 7
    exponent = magnitude >> 1
    # OCP E2M1: subnormals 0 and 0.5; normals (1 + mantissa/2) * 2^(exp-1).
    normal = (1.0 + (magnitude & 1).to(tl.float32) * 0.5) * tl.exp2(
        exponent.to(tl.float32) - 1.0
    )
    value = tl.where(exponent == 0, magnitude.to(tl.float32) * 0.5, normal)
    value = tl.where((code & 8) != 0, -value, value)
    expert = row // rows_per_expert
    shard = (row % rows_per_expert) // (rows_per_expert // SHARDS)
    decode_scale = tl.load(decode_scale_ptr + expert * SHARDS + shard)
    block_scale = tl.load(block_scale_ptr + row * (K // 16) + offsets // 16).to(
        tl.float32
    )
    # Match dequantize-to-BF16 followed by MXFP8 quantization, including the
    # intermediate rounding and separate gate/up decode multipliers.
    decoded = (value * (block_scale * decode_scale)).to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(decoded), axis=0)
    scale_exponent = tl.ceil(tl.log2(amax / 448.0))
    scale_exponent = tl.clamp(scale_exponent, -127.0, 127.0)
    scale_exponent = tl.where(amax > 0.0, scale_exponent, -127.0)
    codes = (decoded * tl.exp2(-scale_exponent)).to(tl.float8e4nv)
    tl.store(output_ptr + row * K + offsets, codes)
    tl.store(
        output_scale_ptr + row * (K // 32) + group,
        (scale_exponent + 127.0).to(tl.uint8),
    )


@register_kernel(
    "quantization",
    "nvfp4_to_mxfp8",
    name="triton_nvfp4_to_mxfp8",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd", "nvidia"})),
    signatures=format_signatures("x", "dense", {torch.uint8}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_nvfp4_to_mxfp8(
    packed: torch.Tensor,
    block_scales: torch.Tensor,
    decode_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert canonical NVFP4 expert storage to row-major MXFP8 on load."""
    experts, rows, packed_columns = packed.shape
    columns = packed_columns * 2
    output = torch.empty(
        (experts, rows, columns), dtype=torch.float8_e4m3fn, device=packed.device
    )
    scales = torch.empty(
        (experts, rows, columns // 32), dtype=torch.uint8, device=packed.device
    )
    _nvfp4_to_mxfp8_kernel[(experts * rows, columns // 32)](
        packed,
        block_scales,
        decode_scales,
        output,
        scales,
        rows,
        row_start=0,
        K=columns,
        SHARDS=decode_scales.shape[1],
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output, scales
