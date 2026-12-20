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

"""Triton residual kernels."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Any

import torch
import torch.nn.functional as F
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.ops.activation.triton import (
    moe_finalize_gate_add_columns,
    moe_finalize_num_warps,
)
from tokenspeed_kernel.ops.layernorm.triton import gated_residual_combine_norm_store
from tokenspeed_kernel.ops.quantization.triton import _fp8_swizzled_scale_offset
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup

_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_MIX_SIGNATURES = format_signatures(
    ("normalized", "projection_weight", "up_weight"), "dense", _DTYPES
)
_COMBINE_SIGNATURES = format_signatures(
    ("block_output", "residual", "inject_logits"), "dense", _DTYPES
)


@triton.jit
def _projection_epilogue_kernel(
    projected_ptr,
    activated_ptr,
    inject_ptr,
    projected_row_stride,
    activated_row_stride,
    inject_row_stride,
    projection_scale,
    LOWRANK: tl.constexpr,
    HC_COUNT: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    down_mask = offsets < LOWRANK
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    value = tl.load(
        projected_ptr + row * projected_row_stride + offsets,
        mask=down_mask,
        other=0.0,
    ).to(tl.float32)
    value *= projection_scale
    activated = value * tl.sigmoid(value)
    tl.store(
        activated_ptr + row * activated_row_stride + offsets,
        activated,
        mask=down_mask,
    )
    if HAS_INJECT:
        inject_mask = offsets < HC_COUNT
        inject = tl.load(
            projected_ptr + row * projected_row_stride + LOWRANK + offsets,
            mask=inject_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            inject_ptr + row * inject_row_stride + offsets,
            inject * projection_scale,
            mask=inject_mask,
        )


@triton.jit(do_not_specialize=["rows"])
def _mix_epilogue_kernel(
    gate_ptr,
    normalized_ptr,
    out_ptr,
    gate_row_stride,
    normalized_row_stride,
    normalized_col_stride,
    out_row_stride,
    hidden_size,
    rows,
    HC_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if BLOCK_ROWS == 1:
        row = tl.program_id(0)
        mask = offsets < hidden_size
        mixed = tl.zeros([BLOCK], dtype=tl.float32)
    else:
        row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS))[:, None]
        offsets = offsets[None, :]
        mask = (row < rows) & (offsets < hidden_size)
        mixed = tl.zeros([BLOCK_ROWS, BLOCK], dtype=tl.float32)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    for branch in tl.static_range(HC_COUNT):
        column = branch * hidden_size + offsets
        gate = tl.load(
            gate_ptr + row * gate_row_stride + column, mask=mask, other=0.0
        ).to(tl.float32)
        value = tl.load(
            normalized_ptr
            + row * normalized_row_stride
            + column * normalized_col_stride,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        mixed += tl.sigmoid(gate) * value
    tl.store(out_ptr + row * out_row_stride + offsets, mixed / HC_COUNT, mask=mask)


@triton.jit
def _combine_kernel(
    residual_ptr,
    block_ptr,
    inject_ptr,
    out_ptr,
    residual_row_stride,
    block_row_stride,
    inject_row_stride,
    out_row_stride,
    hidden_size,
    HC_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < hidden_size
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # The following normalization can prepare while the residual update
        # runs. Its own PDL wait still protects every load of this output.
        tl.extra.cuda.gdc_launch_dependents()
    value = tl.load(
        block_ptr + row * block_row_stride + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    for branch in tl.static_range(HC_COUNT):
        logit = tl.load(inject_ptr + row * inject_row_stride + branch).to(tl.float32)
        column = branch * hidden_size + offsets
        residual = tl.load(
            residual_ptr + row * residual_row_stride + column,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + row * out_row_stride + column,
            residual + value * 2.0 * tl.sigmoid(logit),
            mask=mask,
        )


def _launch_projection_epilogue(
    projected: torch.Tensor,
    lowrank: int,
    hc_count: int,
    projection_scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply projection scale and SiLU."""
    rows = projected.shape[0]
    has_inject = projected.shape[1] != lowrank
    activated = torch.empty(
        (rows, lowrank), dtype=projected.dtype, device=projected.device
    )
    inject = (
        torch.empty((rows, hc_count), dtype=projected.dtype, device=projected.device)
        if has_inject
        else None
    )
    block = triton.next_power_of_2(max(lowrank, hc_count))
    enable_pdl = pdl_enabled()
    launch_kwargs = (
        {"launch_pdl": True} if enable_pdl and current_platform().is_nvidia else {}
    )
    _projection_epilogue_kernel[(rows,)](
        projected,
        activated,
        activated if inject is None else inject,
        projected.stride(0),
        activated.stride(0),
        0 if inject is None else inject.stride(0),
        projection_scale,
        LOWRANK=lowrank,
        HC_COUNT=hc_count,
        HAS_INJECT=has_inject,
        ENABLE_PDL=enable_pdl,
        BLOCK=block,
        **launch_kwargs,
    )
    return activated, inject


def _launch_mix_epilogue(
    gate: torch.Tensor,
    normalized: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    rows = gate.shape[0]
    mixed = torch.empty(
        (rows, hidden_size), dtype=normalized.dtype, device=normalized.device
    )
    block = min(triton.next_power_of_2(hidden_size), 1024)
    block_rows = 1
    if (
        rows >= 4096
        and hc_count == 4
        and hidden_size == 2560
        and normalized.dtype in (torch.bfloat16, torch.float16)
        and current_platform().is_nvidia
        and current_platform().arch_version
        in (ArchVersion(10, 0), ArchVersion(10, 3), ArchVersion(10, 7))
    ):
        # Amortize CTA overhead without slowing the short-row path.
        block_rows, block = 4, 512
    # Warm both tile sizes; rows is a non-specializing runtime argument.
    enable_pdl = pdl_enabled()
    launch_kwargs = (
        {"launch_pdl": True} if enable_pdl and current_platform().is_nvidia else {}
    )
    _mix_epilogue_kernel[
        (triton.cdiv(rows, block_rows), triton.cdiv(hidden_size, block))
    ](
        gate,
        normalized,
        mixed,
        gate.stride(0),
        normalized.stride(0),
        normalized.stride(1),
        mixed.stride(0),
        hidden_size,
        rows,
        HC_COUNT=hc_count,
        BLOCK=block,
        BLOCK_ROWS=block_rows,
        ENABLE_PDL=enable_pdl,
        **launch_kwargs,
    )
    return mixed


@register_kernel(
    "residual",
    "hyperconnection_mix",
    name="triton_hyperconnection_mix",
    solution="triton",
    signatures=_MIX_SIGNATURES,
    priority=Priority.PERFORMANT,
)
def triton_hyperconnection_mix(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
    weights_independent: bool,
    packed_up_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """GEMM plus Triton-epilogue path for general decode and prefill shapes."""
    # Model loading aligns BF16/FP16 GEMM output widths; discard only the
    # extra output columns, preserving the GEMM's aligned row stride.
    projected = F.linear(normalized, projection_weight)[:, :projection_rows]
    activated, inject = _launch_projection_epilogue(
        projected, lowrank, hc_count, projection_scale
    )
    gate = F.linear(activated, up_weight)
    return _launch_mix_epilogue(gate, normalized, hc_count, hidden_size), inject


@register_kernel(
    "residual",
    "hyperconnection_combine",
    name="triton_hyperconnection_combine",
    solution="triton",
    signatures=_COMBINE_SIGNATURES,
    priority=Priority.PERFORMANT,
)
def triton_hyperconnection_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    """Triton gated residual-stream update without broadcast temporaries."""
    rows = block_output.shape[0]
    combined = torch.empty(
        (rows, hc_count * hidden_size),
        dtype=block_output.dtype,
        device=block_output.device,
    )
    block = min(triton.next_power_of_2(hidden_size), 1024)
    enable_pdl = pdl_enabled()
    launch_kwargs = (
        {"launch_pdl": True} if enable_pdl and current_platform().is_nvidia else {}
    )
    _combine_kernel[(rows, triton.cdiv(hidden_size, block))](
        residual,
        block_output,
        inject_logits,
        combined,
        residual.stride(0),
        block_output.stride(0),
        inject_logits.stride(0),
        combined.stride(0),
        hidden_size,
        HC_COUNT=hc_count,
        BLOCK=block,
        ENABLE_PDL=enable_pdl,
        **launch_kwargs,
    )
    return combined


# ===-----------------------------------------------------------------------===#
# DeepSeek V4 mHC
# ===-----------------------------------------------------------------------===#


@cache
def compute_mhc_num_splits(
    device: torch.device, block_k: int, k: int | None, grid_size: int
) -> int:
    """Split-K count for the mHC prenorm GEMM.

    The count that fills the SMs once is rounded down to a power of two, then
    capped at a quarter of the K tiles. The split count is a DeepGEMM
    template argument, so every new value is a JIT compilation on the
    forward thread: the rounding keeps the batch-dependent part to a few
    values, and the cap only depends on the model. The cap is applied
    exactly because the GFX950 pre-reduce-apply kernel requires
    ``hidden_size // 64`` splits. Callers that warm DeepGEMM must use this
    same count.

    Args:
        device: CUDA device whose SM count bounds the split.
        block_k: K tile size of the GEMM.
        k: GEMM reduction size (``hc_mult * hidden_size``), or ``None`` to
            skip the K-tile cap.
        grid_size: Token tiles the GEMM launches without splitting.

    Returns:
        The split count, at least 1.
    """
    device_props = torch.cuda.get_device_properties(device)
    fill = max(device_props.multi_processor_count // grid_size, 1)
    split_k = 1 << (fill.bit_length() - 1)
    if k is not None:
        split_k = min(split_k, triton.cdiv(k, block_k) // 4)
    return max(split_k, 1)


def _pre_reduce_apply_is_supported(
    pre_reduce_apply_impl,
    n_splits: int,
    *,
    hc_mult: int,
    hidden_size: int,
) -> bool:
    if pre_reduce_apply_impl is None:
        return False
    supported = getattr(pre_reduce_apply_impl, "supported_n_splits", None)
    if supported is not None and n_splits not in supported:
        return False
    supported_hc_mults = getattr(pre_reduce_apply_impl, "supported_hc_mults", None)
    if supported_hc_mults is not None and hc_mult not in supported_hc_mults:
        return False
    hidden_size_multiple = getattr(pre_reduce_apply_impl, "hidden_size_multiple", None)
    return hidden_size_multiple is None or hidden_size % hidden_size_multiple == 0


def _pre_reduce_apply_fuses_norm(
    pre_reduce_apply_impl, use_pre_reduce_apply: bool, has_norm_weight: bool
) -> bool:
    return bool(
        use_pre_reduce_apply
        and has_norm_weight
        and getattr(pre_reduce_apply_impl, "supports_fused_norm", False)
    )


@triton.jit
def _mhc_prenorm_gemm_triton_kernel(
    x,
    fn,
    out_mul,
    out_sqrsum,
    num_tokens,
    K: tl.constexpr,
    N: tl.constexpr,
    # Derived from the per-batch split count; runtime so every batch shape
    # shares one binary.
    SPLIT_K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    split_id = tl.program_id(0)
    token_block = tl.program_id(1)
    n_block = tl.program_id(2)
    offs_m = token_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    split_start = split_id * SPLIT_K
    dot_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    square_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k_start in range(0, SPLIT_K, BLOCK_K):
        offs_k = split_start + k_start + tl.arange(0, BLOCK_K)
        x_values = tl.load(
            x + offs_m[:, None] * K + offs_k[None, :],
            mask=(offs_m[:, None] < num_tokens) & (offs_k[None, :] < K),
            other=0.0,
        )
        fn_values = tl.load(
            fn + offs_k[:, None] + offs_n[None, :] * K,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        dot_acc = tl.dot(
            x_values.to(tl.float32),
            fn_values,
            dot_acc,
            input_precision="ieee",
        )
        x_fp32 = x_values.to(tl.float32)
        square_acc += tl.sum(x_fp32 * x_fp32, axis=1)

    tl.store(
        out_mul + split_id * num_tokens * N + offs_m[:, None] * N + offs_n[None, :],
        dot_acc,
        mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < N),
    )
    tl.store(
        out_sqrsum + split_id * num_tokens + offs_m,
        square_acc,
        mask=(offs_m < num_tokens) & (n_block == 0),
    )


def _mhc_prenorm_gemm_launch_config(
    num_tokens: int, k: int, n: int, n_splits: int
) -> tuple[int, int, int, int, int]:
    if (num_tokens, k, n, n_splits) == (64, 16384, 24, 64):
        return 16, 16, 64, 2, 3
    return 16, 32, 64, 4, 1


def _mhc_prenorm_gemm_triton(
    x: torch.Tensor,
    fn: torch.Tensor,
    out_mul: torch.Tensor,
    out_sqrsum: torch.Tensor,
    n_splits: int,
) -> None:
    num_tokens, k = x.shape
    n = fn.shape[0]
    block_m, block_n, block_k, num_warps, num_stages = _mhc_prenorm_gemm_launch_config(
        num_tokens, k, n, n_splits
    )
    split_k = triton.cdiv(triton.cdiv(k, n_splits), block_k) * block_k
    _mhc_prenorm_gemm_triton_kernel[
        (
            n_splits,
            triton.cdiv(num_tokens, block_m),
            triton.cdiv(n, block_n),
        )
    ](
        x,
        fn,
        out_mul,
        out_sqrsum,
        num_tokens,
        K=k,
        N=n,
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


@triton.jit
def _load_reduced_mix(
    gemm_out_mul,
    token_id,
    mix_id: tl.constexpr,
    num_tokens,
    hc_mult3: tl.constexpr,
    # The split count follows the batch's token count; a runtime loop bound
    # keeps one binary per kernel (the partials are summed in the same order).
    n_splits,
):
    value = tl.full((), 0.0, tl.float32)
    for split_id in range(0, n_splits):
        offset = split_id * num_tokens * hc_mult3 + token_id * hc_mult3 + mix_id
        value += tl.load(gemm_out_mul + offset)
    return value


@triton.jit
def _mhc_pre_mix_triton_kernel(
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    pre_mix,
    post_mix,
    comb_mix,
    hidden_size: tl.constexpr,
    rms_eps: tl.constexpr,
    hc_eps: tl.constexpr,
    sinkhorn_iters: tl.constexpr,
    # The split count follows the batch's token count; a runtime loop bound
    # keeps one binary per kernel (the partials are summed in the same order).
    n_splits,
    hc_mult: tl.constexpr,
    hc_mult2: tl.constexpr,
    hc_mult3: tl.constexpr,
    block_comb: tl.constexpr,
    num_tokens,
):
    token_id = tl.program_id(0)

    rms_sum = tl.full((), 0.0, tl.float32)
    for split_id in range(0, n_splits):
        rms_sum += tl.load(gemm_out_sqrsum + split_id * num_tokens + token_id)
    rms = tl.rsqrt(rms_sum / (hc_mult * hidden_size) + rms_eps)

    pre_scale = tl.load(hc_scale)
    for hc_id in tl.static_range(0, hc_mult):
        mix = _load_reduced_mix(
            gemm_out_mul,
            token_id,
            hc_id,
            num_tokens,
            hc_mult3,
            n_splits,
        )
        pre = tl.sigmoid(mix * rms * pre_scale + tl.load(hc_base + hc_id)) + hc_eps
        tl.store(pre_mix + token_id * hc_mult + hc_id, pre)

    post_scale = tl.load(hc_scale + 1)
    for hc_id in tl.static_range(0, hc_mult):
        mix = _load_reduced_mix(
            gemm_out_mul,
            token_id,
            hc_mult + hc_id,
            num_tokens,
            hc_mult3,
            n_splits,
        )
        post = (
            tl.sigmoid(mix * rms * post_scale + tl.load(hc_base + hc_mult + hc_id))
            * 2.0
        )
        tl.store(post_mix + token_id * hc_mult + hc_id, post)

    comb_offsets = tl.arange(0, block_comb)
    comb_mask = comb_offsets < hc_mult2
    comb_scale = tl.load(hc_scale + 2)
    comb_mix_values = tl.zeros((block_comb,), tl.float32)
    for split_id in range(0, n_splits):
        split_base = split_id * num_tokens * hc_mult3 + token_id * hc_mult3
        comb_mix_values += tl.load(
            gemm_out_mul + split_base + hc_mult * 2 + comb_offsets,
            mask=comb_mask,
            other=0.0,
        )
    comb_values = comb_mix_values * rms * comb_scale + tl.load(
        hc_base + hc_mult * 2 + comb_offsets, mask=comb_mask, other=0.0
    )
    rows = comb_offsets // hc_mult
    cols = comb_offsets - rows * hc_mult
    active = comb_mask

    for row_id in tl.static_range(0, hc_mult):
        row_values = tl.where((rows == row_id) & active, comb_values, -float("inf"))
        row_max = tl.max(row_values, axis=0)
        comb_values = tl.where(
            (rows == row_id) & active, tl.exp(comb_values - row_max), comb_values
        )
    for row_id in tl.static_range(0, hc_mult):
        row_sum = tl.sum(tl.where((rows == row_id) & active, comb_values, 0.0), axis=0)
        comb_values = tl.where(
            (rows == row_id) & active, comb_values / row_sum + hc_eps, comb_values
        )
    for col_id in tl.static_range(0, hc_mult):
        col_sum = tl.sum(tl.where((cols == col_id) & active, comb_values, 0.0), axis=0)
        comb_values = tl.where(
            (cols == col_id) & active,
            comb_values / (col_sum + hc_eps),
            comb_values,
        )

    for _ in tl.static_range(1, sinkhorn_iters):
        for row_id in tl.static_range(0, hc_mult):
            row_sum = tl.sum(
                tl.where((rows == row_id) & active, comb_values, 0.0), axis=0
            )
            comb_values = tl.where(
                (rows == row_id) & active,
                comb_values / (row_sum + hc_eps),
                comb_values,
            )
        for col_id in tl.static_range(0, hc_mult):
            col_sum = tl.sum(
                tl.where((cols == col_id) & active, comb_values, 0.0), axis=0
            )
            comb_values = tl.where(
                (cols == col_id) & active,
                comb_values / (col_sum + hc_eps),
                comb_values,
            )

    tl.store(
        comb_mix + token_id * hc_mult2 + comb_offsets,
        comb_values,
        mask=comb_mask,
    )


@triton.jit
def _mhc_pre_layer_triton_kernel(
    pre_mix,
    residual,
    layer_input,
    hidden_size: tl.constexpr,
    hc_mult: tl.constexpr,
    block_h: tl.constexpr,
):
    token_id = tl.program_id(0)
    hidden_block_id = tl.program_id(1)

    hidden_offsets = hidden_block_id * block_h + tl.arange(0, block_h)
    hidden_mask = hidden_offsets < hidden_size
    layer_acc = tl.zeros((block_h,), tl.float32)
    for hc_id in tl.static_range(0, hc_mult):
        pre = tl.load(pre_mix + token_id * hc_mult + hc_id).to(tl.float32)
        residual_offsets = (
            token_id * hc_mult * hidden_size + hc_id * hidden_size + hidden_offsets
        )
        residual_values = tl.load(
            residual + residual_offsets, mask=hidden_mask, other=0.0
        ).to(tl.float32)
        layer_acc += pre * residual_values
    tl.store(
        layer_input + token_id * hidden_size + hidden_offsets,
        layer_acc,
        mask=hidden_mask,
    )


@triton.jit
def _mhc_post_triton_kernel(
    comb,
    residual,
    post,
    hidden_states,
    out,
    hidden_size: tl.constexpr,
    hc_mult: tl.constexpr,
    block_h: tl.constexpr,
):
    token_id = tl.program_id(0)
    hidden_block_id = tl.program_id(1)
    hidden_offsets = hidden_block_id * block_h + tl.arange(0, block_h)
    hidden_mask = hidden_offsets < hidden_size
    hidden_values = tl.load(
        hidden_states + token_id * hidden_size + hidden_offsets,
        mask=hidden_mask,
        other=0.0,
    ).to(tl.float32)

    for out_hc in tl.static_range(0, hc_mult):
        acc = tl.load(post + token_id * hc_mult + out_hc).to(tl.float32) * hidden_values
        for in_hc in tl.static_range(0, hc_mult):
            comb_value = tl.load(
                comb + token_id * hc_mult * hc_mult + in_hc * hc_mult + out_hc
            ).to(tl.float32)
            residual_values = tl.load(
                residual
                + token_id * hc_mult * hidden_size
                + in_hc * hidden_size
                + hidden_offsets,
                mask=hidden_mask,
                other=0.0,
            ).to(tl.float32)
            acc += comb_value * residual_values
        tl.store(
            out
            + token_id * hc_mult * hidden_size
            + out_hc * hidden_size
            + hidden_offsets,
            acc,
            mask=hidden_mask,
        )


@triton.jit
def _mhc_post_hc4_triton_kernel(
    comb,
    residual,
    post,
    hidden_states,
    out,
    hidden_size: tl.constexpr,
    block_h: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    # No early trigger: releasing the next kernel at exit measured faster.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token_id = tl.program_id(0).to(tl.int64)
    hidden_block_id = tl.program_id(1)
    hidden_offsets = hidden_block_id * block_h + tl.arange(0, block_h)
    hidden_mask = hidden_offsets < hidden_size
    token_hidden_offset = token_id * hidden_size
    token_residual_offset = token_id * (4 * hidden_size)

    hidden_values = tl.load(
        hidden_states + token_hidden_offset + hidden_offsets,
        mask=hidden_mask,
        other=0.0,
    ).to(tl.float32)

    post_base = token_id * 4
    acc0 = tl.load(post + post_base).to(tl.float32) * hidden_values
    acc1 = tl.load(post + post_base + 1).to(tl.float32) * hidden_values
    acc2 = tl.load(post + post_base + 2).to(tl.float32) * hidden_values
    acc3 = tl.load(post + post_base + 3).to(tl.float32) * hidden_values

    # Match the fused CUDA post-mapping before the BF16 materialization.
    # Explicit FMA prevents compiler-dependent contraction of separate products.
    comb_base = token_id * 16
    for in_hc in tl.static_range(0, 4):
        residual_values = tl.load(
            residual + token_residual_offset + in_hc * hidden_size + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        comb_row = comb_base + in_hc * 4
        acc0 = tl.fma(tl.load(comb + comb_row).to(tl.float32), residual_values, acc0)
        acc1 = tl.fma(
            tl.load(comb + comb_row + 1).to(tl.float32), residual_values, acc1
        )
        acc2 = tl.fma(
            tl.load(comb + comb_row + 2).to(tl.float32), residual_values, acc2
        )
        acc3 = tl.fma(
            tl.load(comb + comb_row + 3).to(tl.float32), residual_values, acc3
        )

    tl.store(out + token_residual_offset + hidden_offsets, acc0, mask=hidden_mask)
    tl.store(
        out + token_residual_offset + hidden_size + hidden_offsets,
        acc1,
        mask=hidden_mask,
    )
    tl.store(
        out + token_residual_offset + hidden_size * 2 + hidden_offsets,
        acc2,
        mask=hidden_mask,
    )
    tl.store(
        out + token_residual_offset + hidden_size * 3 + hidden_offsets,
        acc3,
        mask=hidden_mask,
    )


def _mhc_pre_impl(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    prenorm_gemm,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    pre_mix_impl=None,
    pre_reduce_apply_impl=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (norm_weight is None) != (norm_eps is None):
        raise ValueError("norm_weight and norm_eps must be provided together")
    if residual.dtype != torch.bfloat16 or fn.dtype != torch.float32:
        raise RuntimeError("fast mHC requires bf16 residual and fp32 weights")
    if not residual.is_cuda:
        raise RuntimeError("fast mHC requires CUDA tensors")

    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    hc_mult2 = hc_mult * hc_mult
    hc_mult3 = hc_mult * 2 + hc_mult2
    hc_hidden_size = hc_mult * hidden_size
    outer_shape = residual.shape[:-2]
    residual_flat = residual.view(-1, hc_mult, hidden_size)
    num_tokens = residual_flat.shape[0]
    if num_tokens == 0:
        return (
            residual.new_empty(*outer_shape, hidden_size),
            torch.empty(
                *outer_shape,
                hc_mult,
                1,
                dtype=torch.float32,
                device=residual.device,
            ),
            torch.empty(
                *outer_shape,
                hc_mult,
                hc_mult,
                dtype=torch.float32,
                device=residual.device,
            ),
        )

    n_splits = compute_mhc_num_splits(
        residual.device,
        64,
        hc_hidden_size,
        triton.cdiv(num_tokens, 64),
    )
    post_mix = torch.empty(
        num_tokens, hc_mult, dtype=torch.float32, device=residual.device
    )
    use_pre_reduce_apply = _pre_reduce_apply_is_supported(
        pre_reduce_apply_impl,
        n_splits,
        hc_mult=hc_mult,
        hidden_size=hidden_size,
    )
    pre_mix = (
        None
        if use_pre_reduce_apply
        else torch.empty(
            num_tokens, hc_mult, dtype=torch.float32, device=residual.device
        )
    )
    comb_mix = torch.empty(
        num_tokens, hc_mult2, dtype=torch.float32, device=residual.device
    )
    layer_input = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device=residual.device
    )
    gemm_out_mul = torch.empty(
        n_splits, num_tokens, hc_mult3, dtype=torch.float32, device=residual.device
    )
    gemm_out_sqrsum = torch.empty(
        n_splits, num_tokens, dtype=torch.float32, device=residual.device
    )

    residual_2d = residual_flat.view(num_tokens, hc_hidden_size)
    prenorm_gemm(
        residual_2d,
        fn,
        gemm_out_mul,
        gemm_out_sqrsum,
        n_splits,
    )
    block_h = 1024
    fused_norm = _pre_reduce_apply_fuses_norm(
        pre_reduce_apply_impl,
        use_pre_reduce_apply,
        norm_weight is not None,
    )
    if use_pre_reduce_apply:
        fused_norm_kwargs = {}
        if getattr(pre_reduce_apply_impl, "supports_fused_norm", False):
            fused_norm_kwargs = {
                "norm_weight": norm_weight if fused_norm else None,
                "norm_eps": norm_eps if fused_norm else 0.0,
                "block_size": 512,
                "enable_pdl": pdl_enabled(),
            }
        pre_reduce_apply_impl(
            gemm_out_mul,
            gemm_out_sqrsum,
            hc_scale,
            hc_base,
            residual_flat,
            layer_input,
            post_mix,
            comb_mix,
            hidden_size,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            n_splits,
            num_tokens,
            **fused_norm_kwargs,
        )
    else:
        if pre_mix_impl is None and hc_mult == 4:
            mhc_pre_mix_hc4(
                gemm_out_mul,
                gemm_out_sqrsum,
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
        elif pre_mix_impl is None:
            _mhc_pre_mix_triton_kernel[(num_tokens,)](
                gemm_out_mul,
                gemm_out_sqrsum,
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
                hc_mult=hc_mult,
                hc_mult2=hc_mult2,
                hc_mult3=hc_mult3,
                block_comb=triton.next_power_of_2(hc_mult2),
                num_tokens=num_tokens,
                num_warps=1,
            )
        else:
            pre_mix_impl(
                gemm_out_mul,
                gemm_out_sqrsum,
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
        _mhc_pre_layer_triton_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
            pre_mix,
            residual_flat,
            layer_input,
            hidden_size=hidden_size,
            hc_mult=hc_mult,
            block_h=block_h,
            num_warps=4,
        )

    if norm_weight is not None and not fused_norm:
        if norm_eps is None:
            raise ValueError("norm_eps is required when norm_weight is provided")
        layer_input = torch.nn.functional.rms_norm(
            layer_input, (hidden_size,), norm_weight, norm_eps
        )

    return (
        layer_input.view(*outer_shape, hidden_size),
        post_mix.view(*outer_shape, hc_mult, 1),
        comb_mix.view(*outer_shape, hc_mult, hc_mult),
    )


def _tiled_mhc_pre_hc4(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the shared branch's tiled four-stream prefill projection."""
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

    n_splits, block_m, block_k = _mhc_prefill_config_hc4(num_tokens)
    n_splits = min(n_splits, triton.cdiv(4 * hidden_size, block_k))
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

    mhc_prefill_project_hc4(
        residual_flat,
        fn,
        projection,
        square_sum,
        n_splits=n_splits,
        block_m=block_m,
        block_k=block_k,
    )
    mhc_pre_mix_hc4(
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
    block_h = 1024
    _mhc_pre_layer_triton_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
        pre_mix,
        residual_flat,
        layer_input,
        hidden_size=hidden_size,
        hc_mult=4,
        block_h=block_h,
        num_warps=4,
    )
    return (
        layer_input.view(*outer_shape, hidden_size),
        post_mix.view(*outer_shape, 4, 1),
        comb_mix.view(*outer_shape, 4, 4),
    )


@register_kernel(
    "residual",
    "mhc_pre",
    name="triton_mhc_pre",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(
                residual=dense_tensor_format(torch.bfloat16),
                fn=dense_tensor_format(torch.float32),
                hc_scale=dense_tensor_format(torch.float32),
                hc_base=dense_tensor_format(torch.float32),
            )
        }
    ),
    priority=Priority.PORTABLE,
)
def triton_mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the portable Triton mHC pre-mapping."""
    num_tokens = residual.numel() // (residual.shape[-2] * residual.shape[-1])
    if residual.shape[-2] == 4 and num_tokens > 256:
        layer_input, post_mix, comb_mix = _tiled_mhc_pre_hc4(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
        )
        if norm_weight is not None:
            if norm_eps is None:
                raise ValueError("norm_eps is required when norm_weight is provided")
            layer_input = torch.nn.functional.rms_norm(
                layer_input, (residual.shape[-1],), norm_weight, norm_eps
            )
        return layer_input, post_mix, comb_mix
    return _mhc_pre_impl(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        _mhc_prenorm_gemm_triton,
        norm_weight,
        norm_eps,
    )


@register_kernel(
    "residual",
    "mhc_post",
    name="triton_mhc_post",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(
                hidden_states=dense_tensor_format(torch.bfloat16),
                residual=dense_tensor_format(torch.bfloat16),
                post=dense_tensor_format(torch.float32),
                comb=dense_tensor_format(torch.float32),
            )
        }
    ),
    priority=Priority.PORTABLE,
)
def triton_mhc_post(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Run the portable Triton mHC post-mapping.

    For hc=4, round the FP32 post product, then accumulate residual streams
    in input order with FP32 fused multiply-adds before casting the output.
    This preserves the materialized residual of the fused CUDA path.
    """
    if not hidden_states.is_cuda:
        raise RuntimeError("fast mHC requires CUDA tensors")
    if residual.numel() == 0:
        return torch.empty_like(residual)

    out = torch.empty_like(residual)
    hc_mult = residual.shape[-2]
    hidden_size = residual.shape[-1]
    residual_flat = residual.view(-1, hc_mult, hidden_size)
    hidden_states_flat = hidden_states.view(-1, hidden_size)
    post_flat = post.view(-1, hc_mult)
    comb_flat = comb.view(-1, hc_mult, hc_mult)
    num_tokens = residual_flat.shape[0]
    if hc_mult == 4:
        block_h = 512
        enable_pdl = pdl_enabled()
        _mhc_post_hc4_triton_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
            comb_flat,
            residual_flat,
            post_flat,
            hidden_states_flat,
            out,
            hidden_size=hidden_size,
            block_h=block_h,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
        return out

    block_h = 1024
    _mhc_post_triton_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
        comb_flat,
        residual_flat,
        post_flat,
        hidden_states_flat,
        out,
        hidden_size=hidden_size,
        hc_mult=hc_mult,
        block_h=block_h,
        num_warps=4,
    )
    return out


# ===-----------------------------------------------------------------------===#
# DeepSeek V4 mHC prefill helpers
# ===-----------------------------------------------------------------------===#


@triton.jit
def _mhc_prefill_project_hc4_kernel(
    residual,
    fn,
    out_mul,
    out_sqrsum,
    num_tokens,
    hidden_size: tl.constexpr,
    split_k: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    token_block_id = tl.program_id(1).to(tl.int64)
    token_offsets = token_block_id * block_m + tl.arange(0, block_m).to(tl.int64)
    mix_offsets = tl.arange(0, 32).to(tl.int64)
    split_start = split_id * split_k
    hc_hidden_size: tl.constexpr = 4 * hidden_size

    projection = tl.zeros((block_m, 32), dtype=tl.float32)
    square_sum = tl.zeros((block_m,), dtype=tl.float32)
    for k_start in range(0, split_k, block_k):
        k_offsets = split_start + k_start + tl.arange(0, block_k).to(tl.int64)
        residual_values = tl.load(
            residual + token_offsets[:, None] * hc_hidden_size + k_offsets[None, :],
            mask=(token_offsets[:, None] < num_tokens)
            & (k_offsets[None, :] < hc_hidden_size),
            other=0.0,
        ).to(tl.float32)
        weight_values = tl.load(
            fn + k_offsets[:, None] + mix_offsets[None, :] * hc_hidden_size,
            mask=(k_offsets[:, None] < hc_hidden_size) & (mix_offsets[None, :] < 24),
            other=0.0,
        )
        projection = tl.dot(
            residual_values,
            weight_values,
            projection,
            input_precision="ieee",
        )
        square_sum += tl.sum(residual_values * residual_values, axis=1)

    output_base = split_id * num_tokens.to(tl.int64)
    tl.store(
        out_mul + output_base * 24 + token_offsets[:, None] * 24 + mix_offsets[None, :],
        projection,
        mask=(token_offsets[:, None] < num_tokens) & (mix_offsets[None, :] < 24),
    )
    tl.store(
        out_sqrsum + output_base + token_offsets,
        square_sum,
        mask=token_offsets < num_tokens,
    )


def mhc_prefill_project_hc4(
    residual: torch.Tensor,
    fn: torch.Tensor,
    out_mul: torch.Tensor,
    out_sqrsum: torch.Tensor,
    *,
    n_splits: int,
    block_m: int,
    block_k: int,
) -> None:
    """Project an hc=4 residual into split prefill mapping partials.

    Args:
        residual: Contiguous BF16 residual streams shaped ``[T, 4, H]``.
        fn: Contiguous FP32 projection weights shaped ``[24, 4 * H]``.
        out_mul: Contiguous FP32 projection output shaped
            ``[n_splits, T, 24]``.
        out_sqrsum: Contiguous FP32 squared-sum output shaped
            ``[n_splits, T]``.
        n_splits: Number of contiguous reduction-axis partitions.
        block_m: Number of token rows in each program tile.
        block_k: Reduction-axis tile width.

    Returns:
        None. ``out_mul`` and ``out_sqrsum`` are written in place.
    """
    if residual.ndim != 3 or residual.shape[1] != 4:
        raise ValueError("mhc_prefill_project_hc4 requires residual shaped [T, 4, H]")
    if residual.dtype != torch.bfloat16 or fn.dtype != torch.float32:
        raise ValueError(
            "mhc_prefill_project_hc4 requires BF16 residual and FP32 weights"
        )
    if out_mul.dtype != torch.float32 or out_sqrsum.dtype != torch.float32:
        raise ValueError("mhc_prefill_project_hc4 requires FP32 output buffers")
    tensors = (residual, fn, out_mul, out_sqrsum)
    if not all(tensor.is_cuda for tensor in tensors):
        raise ValueError("mhc_prefill_project_hc4 requires CUDA tensors")
    if not all(tensor.device == residual.device for tensor in tensors):
        raise ValueError("mhc_prefill_project_hc4 tensors must share one device")
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("mhc_prefill_project_hc4 tensors must be contiguous")
    if not isinstance(n_splits, int) or n_splits < 1:
        raise ValueError("n_splits must be a positive integer")
    for name, value in (("block_m", block_m), ("block_k", block_k)):
        if not isinstance(value, int) or value < 16 or value & (value - 1):
            raise ValueError(f"{name} must be a power of two of at least 16")

    num_tokens, _, hidden_size = residual.shape
    if hidden_size < 1:
        raise ValueError("hidden size must be positive")
    hc_hidden_size = 4 * hidden_size
    if fn.shape != (24, hc_hidden_size):
        raise ValueError(
            f"fn shape mismatch: expected {(24, hc_hidden_size)}, got {tuple(fn.shape)}"
        )
    if out_mul.shape != (n_splits, num_tokens, 24):
        raise ValueError(
            "out_mul shape mismatch: expected "
            f"{(n_splits, num_tokens, 24)}, got {tuple(out_mul.shape)}"
        )
    if out_sqrsum.shape != (n_splits, num_tokens):
        raise ValueError(
            "out_sqrsum shape mismatch: expected "
            f"{(n_splits, num_tokens)}, got {tuple(out_sqrsum.shape)}"
        )
    if num_tokens == 0:
        return

    split_k = triton.cdiv(triton.cdiv(hc_hidden_size, n_splits), block_k) * block_k
    _mhc_prefill_project_hc4_kernel[(n_splits, triton.cdiv(num_tokens, block_m))](
        residual,
        fn,
        out_mul,
        out_sqrsum,
        num_tokens,
        hidden_size=hidden_size,
        split_k=split_k,
        block_m=block_m,
        block_k=block_k,
        num_warps=4,
        num_stages=1,
    )


@triton.jit(
    do_not_specialize=["num_tokens"], do_not_specialize_on_alignment=["n_splits"]
)
def _mhc_pre_mix_hc4_kernel(
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    pre_mix,
    post_mix,
    comb_mix,
    hidden_size: tl.constexpr,
    rms_eps: tl.constexpr,
    hc_eps: tl.constexpr,
    sinkhorn_iters: tl.constexpr,
    # Keep the single-split fast path; other batch-derived split counts share
    # one runtime loop, with partials summed in the same order.
    n_splits,
    num_tokens,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    token_id = tl.program_id(0)
    pre_post_offsets = tl.arange(0, 8)
    comb_offsets = tl.arange(0, 16)
    pre_post_values = tl.zeros((8,), tl.float32)
    comb_values = tl.zeros((16,), tl.float32)
    rms_sum = tl.full((), 0.0, tl.float32)

    for split_id in range(0, n_splits):
        split_base = split_id * num_tokens * 24 + token_id * 24
        pre_post_values += tl.load(gemm_out_mul + split_base + pre_post_offsets)
        comb_values += tl.load(gemm_out_mul + split_base + 8 + comb_offsets)
        rms_sum += tl.load(gemm_out_sqrsum + split_id * num_tokens + token_id)

    rms = tl.rsqrt(rms_sum / (4 * hidden_size) + rms_eps)
    pre_post_scale = tl.where(
        pre_post_offsets < 4,
        tl.load(hc_scale),
        tl.load(hc_scale + 1),
    )
    pre_post_values = tl.sigmoid(
        pre_post_values * rms * pre_post_scale + tl.load(hc_base + pre_post_offsets)
    )
    tl.store(
        pre_mix + token_id * 4 + pre_post_offsets,
        pre_post_values + hc_eps,
        mask=pre_post_offsets < 4,
    )
    tl.store(
        post_mix + token_id * 4 + pre_post_offsets - 4,
        pre_post_values * 2.0,
        mask=pre_post_offsets >= 4,
    )

    comb_values = comb_values * rms * tl.load(hc_scale + 2) + tl.load(
        hc_base + 8 + comb_offsets
    )
    comb_matrix = tl.reshape(comb_values, (4, 4))
    row_max = tl.max(comb_matrix, axis=1)
    comb_matrix = tl.exp(comb_matrix - tl.expand_dims(row_max, 1))
    row_sum = tl.sum(comb_matrix, axis=1)
    comb_matrix = comb_matrix / tl.expand_dims(row_sum, 1) + hc_eps
    col_sum = tl.sum(comb_matrix, axis=0)
    comb_matrix = comb_matrix / (tl.expand_dims(col_sum, 0) + hc_eps)

    for _ in tl.static_range(1, sinkhorn_iters):
        row_sum = tl.sum(comb_matrix, axis=1)
        comb_matrix = comb_matrix / (tl.expand_dims(row_sum, 1) + hc_eps)
        col_sum = tl.sum(comb_matrix, axis=0)
        comb_matrix = comb_matrix / (tl.expand_dims(col_sum, 0) + hc_eps)

    tl.store(
        comb_mix + token_id * 16 + comb_offsets,
        tl.reshape(comb_matrix, (16,)),
    )


def mhc_pre_mix_hc4(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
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
    """Reduce split-K mHC projections and form hc=4 mixing coefficients.

    Args:
        gemm_out_mul: FP32 split-K projections shaped ``[n_splits, T, 24]``.
        gemm_out_sqrsum: FP32 split-K squared sums shaped ``[n_splits, T]``.
        hc_scale: FP32 scales for pre, post, and combination mappings.
        hc_base: FP32 biases shaped ``[24]``.
        pre_mix: FP32 output buffer shaped ``[T, 4]``.
        post_mix: FP32 output buffer shaped ``[T, 4]``.
        comb_mix: FP32 output buffer shaped ``[T, 16]``.
        hidden_size: Hidden width of one residual stream.
        rms_eps: Epsilon used by the pre-projection RMS normalization.
        hc_eps: Epsilon used by the mHC mixing transforms.
        sinkhorn_iters: Number of row/column Sinkhorn normalization rounds.
        n_splits: Number of split-K projection partials.
        num_tokens: Number of token rows in each tensor.

    Returns:
        None. The three output buffers are written in place.
    """
    enable_pdl = pdl_enabled()
    kernel_launcher(_mhc_pre_mix_hc4_kernel, (num_tokens,))(
        gemm_out_mul,
        gemm_out_sqrsum,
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
        ENABLE_PDL=enable_pdl,
        num_warps=1,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit
def _mhc_pre_only_hc4_kernel(
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    pre_mix,
    hidden_size: tl.constexpr,
    rms_eps: tl.constexpr,
    hc_eps: tl.constexpr,
    # The split count follows the batch's token count; a runtime loop bound
    # keeps one binary per kernel (the partials are summed in the same order).
    n_splits,
    num_tokens,
):
    token_id = tl.program_id(0)
    pre_offsets = tl.arange(0, 4)
    pre_values = tl.zeros((4,), tl.float32)
    rms_sum = tl.full((), 0.0, tl.float32)

    for split_id in range(0, n_splits):
        split_base = split_id * num_tokens * 24 + token_id * 24
        pre_values += tl.load(gemm_out_mul + split_base + pre_offsets)
        rms_sum += tl.load(gemm_out_sqrsum + split_id * num_tokens + token_id)

    rms = tl.rsqrt(rms_sum / (4 * hidden_size) + rms_eps)
    pre_values = (
        tl.sigmoid(
            pre_values * rms * tl.load(hc_scale) + tl.load(hc_base + pre_offsets)
        )
        + hc_eps
    )
    tl.store(pre_mix + token_id * 4 + pre_offsets, pre_values)


def mhc_pre_only_hc4(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor,
    *,
    hidden_size: int,
    rms_eps: float,
    hc_eps: float,
    n_splits: int,
    num_tokens: int,
) -> None:
    """Form only the pre-mapping coefficients for an hc=4 mHC layer.

    Args:
        gemm_out_mul: FP32 split-K projections shaped ``[n_splits, T, 24]``.
        gemm_out_sqrsum: FP32 split-K squared sums shaped ``[n_splits, T]``.
        hc_scale: FP32 scales for pre, post, and combination mappings.
        hc_base: FP32 biases shaped ``[24]``.
        pre_mix: FP32 output buffer shaped ``[T, 4]``.
        hidden_size: Hidden width of one residual stream.
        rms_eps: Epsilon used by the pre-projection RMS normalization.
        hc_eps: Epsilon used by the mHC pre-mapping transform.
        n_splits: Number of split-K projection partials.
        num_tokens: Number of token rows in each tensor.

    Returns:
        None. ``pre_mix`` is written in place.
    """
    _mhc_pre_only_hc4_kernel[(num_tokens,)](
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        pre_mix,
        hidden_size=hidden_size,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        n_splits=n_splits,
        num_tokens=num_tokens,
        num_warps=1,
    )


@triton.jit
def _mhc_post_comb_hc4_kernel(
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    post_mix,
    comb_mix,
    hidden_size: tl.constexpr,
    rms_eps: tl.constexpr,
    hc_eps: tl.constexpr,
    sinkhorn_iters: tl.constexpr,
    # The split count follows the batch's token count; a runtime loop bound
    # keeps one binary per kernel (the partials are summed in the same order).
    n_splits,
    num_tokens,
):
    token_id = tl.program_id(0)
    post_offsets = tl.arange(0, 4)
    comb_offsets = tl.arange(0, 16)
    post_values = tl.zeros((4,), tl.float32)
    comb_values = tl.zeros((16,), tl.float32)
    rms_sum = tl.full((), 0.0, tl.float32)

    for split_id in range(0, n_splits):
        split_base = split_id * num_tokens * 24 + token_id * 24
        post_values += tl.load(gemm_out_mul + split_base + 4 + post_offsets)
        comb_values += tl.load(gemm_out_mul + split_base + 8 + comb_offsets)
        rms_sum += tl.load(gemm_out_sqrsum + split_id * num_tokens + token_id)

    rms = tl.rsqrt(rms_sum / (4 * hidden_size) + rms_eps)
    post_values = tl.sigmoid(
        post_values * rms * tl.load(hc_scale + 1) + tl.load(hc_base + 4 + post_offsets)
    )
    tl.store(post_mix + token_id * 4 + post_offsets, post_values * 2.0)

    comb_values = comb_values * rms * tl.load(hc_scale + 2) + tl.load(
        hc_base + 8 + comb_offsets
    )
    comb_matrix = tl.reshape(comb_values, (4, 4))
    row_max = tl.max(comb_matrix, axis=1)
    comb_matrix = tl.exp(comb_matrix - tl.expand_dims(row_max, 1))
    row_sum = tl.sum(comb_matrix, axis=1)
    comb_matrix = comb_matrix / tl.expand_dims(row_sum, 1) + hc_eps
    col_sum = tl.sum(comb_matrix, axis=0)
    comb_matrix = comb_matrix / (tl.expand_dims(col_sum, 0) + hc_eps)

    for _ in tl.static_range(1, sinkhorn_iters):
        row_sum = tl.sum(comb_matrix, axis=1)
        comb_matrix = comb_matrix / (tl.expand_dims(row_sum, 1) + hc_eps)
        col_sum = tl.sum(comb_matrix, axis=0)
        comb_matrix = comb_matrix / (tl.expand_dims(col_sum, 0) + hc_eps)

    tl.store(
        comb_mix + token_id * 16 + comb_offsets,
        tl.reshape(comb_matrix, (16,)),
    )


def mhc_post_comb_hc4(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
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
    """Form post and combination coefficients for an hc=4 mHC layer.

    This is independent from the pre-mapping after the split-K projection, so
    callers may run it on a side stream while the layer consumes the pre path.

    Args:
        gemm_out_mul: FP32 split-K projections shaped ``[n_splits, T, 24]``.
        gemm_out_sqrsum: FP32 split-K squared sums shaped ``[n_splits, T]``.
        hc_scale: FP32 scales for pre, post, and combination mappings.
        hc_base: FP32 biases shaped ``[24]``.
        post_mix: FP32 output buffer shaped ``[T, 4]``.
        comb_mix: FP32 output buffer shaped ``[T, 16]``.
        hidden_size: Hidden width of one residual stream.
        rms_eps: Epsilon used by the pre-projection RMS normalization.
        hc_eps: Epsilon used by the mHC mixing transforms.
        sinkhorn_iters: Number of row/column Sinkhorn normalization rounds.
        n_splits: Number of split-K projection partials.
        num_tokens: Number of token rows in each tensor.

    Returns:
        None. ``post_mix`` and ``comb_mix`` are written in place.
    """
    _mhc_post_comb_hc4_kernel[(num_tokens,)](
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        post_mix,
        comb_mix,
        hidden_size=hidden_size,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=sinkhorn_iters,
        n_splits=n_splits,
        num_tokens=num_tokens,
        num_warps=1,
    )


@triton.jit
def _mhc_pre_layer_norm_hc4_kernel(
    pre_mix,
    residual,
    weight,
    out,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    block_h: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token_id = tl.program_id(0)
    hidden_offsets = tl.arange(0, block_h)
    hidden_mask = hidden_offsets < hidden_size
    residual_base = token_id * 4 * hidden_size

    layer_input = tl.zeros((block_h,), tl.float32)
    for hc_id in tl.static_range(0, 4):
        pre = tl.load(pre_mix + token_id * 4 + hc_id).to(tl.float32)
        residual_values = tl.load(
            residual + residual_base + hc_id * hidden_size + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        layer_input += pre * residual_values

    # Preserve the rounding point of the unfused path, which materializes the
    # weighted residual sum as BF16 before RMSNorm reads it back.
    layer_input = layer_input.to(tl.bfloat16).to(tl.float32)
    variance = tl.sum(layer_input * layer_input, axis=0) / hidden_size
    norm_scale = tl.rsqrt(variance + eps)
    norm_weight = tl.load(weight + hidden_offsets, mask=hidden_mask, other=0.0).to(
        tl.float32
    )
    tl.store(
        out + token_id * hidden_size + hidden_offsets,
        layer_input * norm_scale * norm_weight,
        mask=hidden_mask,
    )
    # Releasing the next kernel only after the store measured faster than at
    # the start, where its early CTAs slow this kernel down.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


_MHC_POST_PRE_REG_MAX_TILES = 5


@triton.jit
def _mhc_post_pre_tile_pass1(
    tile_idx: tl.constexpr,
    tile_h: tl.constexpr,
    hidden_size: tl.constexpr,
    token_hidden_offset,
    token_residual_offset,
    hidden_states,
    residual,
    residual_out,
    post0,
    post1,
    post2,
    post3,
    p0,
    p1,
    p2,
    p3,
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
):
    """Run one mHC post-mix tile, returning BF16 pre-mix and FP32 square sum."""
    offs = tile_idx * tile_h + tl.arange(0, tile_h)
    mask = offs < hidden_size
    hv = tl.load(
        hidden_states + token_hidden_offset + offs,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    acc0 = post0 * hv
    acc1 = post1 * hv
    acc2 = post2 * hv
    acc3 = post3 * hv

    rv0 = tl.load(
        residual + token_residual_offset + offs,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    acc0 = tl.fma(c00, rv0, acc0)
    acc1 = tl.fma(c01, rv0, acc1)
    acc2 = tl.fma(c02, rv0, acc2)
    acc3 = tl.fma(c03, rv0, acc3)

    rv1 = tl.load(
        residual + token_residual_offset + hidden_size + offs,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    acc0 = tl.fma(c10, rv1, acc0)
    acc1 = tl.fma(c11, rv1, acc1)
    acc2 = tl.fma(c12, rv1, acc2)
    acc3 = tl.fma(c13, rv1, acc3)

    rv2 = tl.load(
        residual + token_residual_offset + hidden_size * 2 + offs,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    acc0 = tl.fma(c20, rv2, acc0)
    acc1 = tl.fma(c21, rv2, acc1)
    acc2 = tl.fma(c22, rv2, acc2)
    acc3 = tl.fma(c23, rv2, acc3)

    rv3 = tl.load(
        residual + token_residual_offset + hidden_size * 3 + offs,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    acc0 = tl.fma(c30, rv3, acc0)
    acc1 = tl.fma(c31, rv3, acc1)
    acc2 = tl.fma(c32, rv3, acc2)
    acc3 = tl.fma(c33, rv3, acc3)

    r0 = acc0.to(tl.bfloat16)
    r1 = acc1.to(tl.bfloat16)
    r2 = acc2.to(tl.bfloat16)
    r3 = acc3.to(tl.bfloat16)
    tl.store(
        residual_out + token_residual_offset + offs,
        r0,
        mask=mask,
        eviction_policy="evict_first",
    )
    tl.store(
        residual_out + token_residual_offset + hidden_size + offs,
        r1,
        mask=mask,
        eviction_policy="evict_first",
    )
    tl.store(
        residual_out + token_residual_offset + hidden_size * 2 + offs,
        r2,
        mask=mask,
        eviction_policy="evict_first",
    )
    tl.store(
        residual_out + token_residual_offset + hidden_size * 3 + offs,
        r3,
        mask=mask,
        eviction_policy="evict_first",
    )

    # Preserve the BF16 rounding boundary before RMSNorm.
    li = (
        p0 * r0.to(tl.float32)
        + p1 * r1.to(tl.float32)
        + p2 * r2.to(tl.float32)
        + p3 * r3.to(tl.float32)
    ).to(tl.bfloat16)
    li_f32 = li.to(tl.float32)
    return li, tl.sum(tl.where(mask, li_f32 * li_f32, 0.0), axis=0)


@triton.jit
def _mhc_post_pre_tile_pass2(
    li,
    tile_idx: tl.constexpr,
    tile_h: tl.constexpr,
    hidden_size: tl.constexpr,
    k_tiles: tl.constexpr,
    token_id,
    token_hidden_offset,
    norm_scale,
    weight,
    x_out,
    q_out,
    s_out,
    quantize_fp8: tl.constexpr,
):
    """Apply RMSNorm and optional swizzled FP8 quantization to one tile."""
    offs = tile_idx * tile_h + tl.arange(0, tile_h)
    mask = offs < hidden_size
    w = tl.load(weight + offs, mask=mask, other=0.0, eviction_policy="evict_last").to(
        tl.float32
    )
    normalized = (li.to(tl.float32) * norm_scale * w).to(tl.bfloat16)
    tl.store(x_out + token_hidden_offset + offs, normalized, mask=mask)
    if quantize_fp8:
        values = tl.reshape(normalized.to(tl.float32), (tile_h // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(values), 1), 1.0e-4)
        raw = amax * (1.0 / 448.0)
        bits = raw.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = (exponent << 23).to(tl.float32, bitcast=True)
        quantized = tl.reshape(tl.div_rn(values, scale[:, None]), (tile_h,)).to(
            tl.float8e4nv
        )
        tl.store(q_out + token_hidden_offset + offs, quantized, mask=mask)
        scale_cols = tile_idx * (tile_h // 32) + tl.arange(0, tile_h // 32)
        scale_offset = _fp8_swizzled_scale_offset(token_id, scale_cols, k_tiles)
        tl.store(
            s_out + scale_offset,
            exponent.to(tl.uint8),
            mask=scale_cols < hidden_size // 32,
        )


@triton.jit
def _mhc_post_pre_reg_pass1(
    tile_h: tl.constexpr,
    hidden_size: tl.constexpr,
    num_tiles: tl.constexpr,
    token_hidden_offset,
    token_residual_offset,
    hidden_states,
    residual,
    residual_out,
    post0,
    post1,
    post2,
    post3,
    p0,
    p1,
    p2,
    p3,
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
):
    """Run pass-1 tiles 0..2, returning BF16 pre-mix tiles and partial sum."""
    li0, var_sum = _mhc_post_pre_tile_pass1(
        0,
        tile_h,
        hidden_size,
        token_hidden_offset,
        token_residual_offset,
        hidden_states,
        residual,
        residual_out,
        post0,
        post1,
        post2,
        post3,
        p0,
        p1,
        p2,
        p3,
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
    )
    li1 = li0
    li2 = li0
    if num_tiles >= 2:
        li1, v1 = _mhc_post_pre_tile_pass1(
            1,
            tile_h,
            hidden_size,
            token_hidden_offset,
            token_residual_offset,
            hidden_states,
            residual,
            residual_out,
            post0,
            post1,
            post2,
            post3,
            p0,
            p1,
            p2,
            p3,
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
        )
        var_sum += v1
    if num_tiles >= 3:
        li2, v2 = _mhc_post_pre_tile_pass1(
            2,
            tile_h,
            hidden_size,
            token_hidden_offset,
            token_residual_offset,
            hidden_states,
            residual,
            residual_out,
            post0,
            post1,
            post2,
            post3,
            p0,
            p1,
            p2,
            p3,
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
        )
        var_sum += v2
    return li0, li1, li2, var_sum


@triton.jit
def _mhc_post_pre_reg_pass1_hi(
    li0,
    tile_h: tl.constexpr,
    hidden_size: tl.constexpr,
    num_tiles: tl.constexpr,
    token_hidden_offset,
    token_residual_offset,
    hidden_states,
    residual,
    residual_out,
    post0,
    post1,
    post2,
    post3,
    p0,
    p1,
    p2,
    p3,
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
):
    """Run pass-1 tiles 3..4, returning BF16 pre-mix tiles and partial sum."""
    li3 = li0
    li4 = li0
    var_sum = tl.zeros((), dtype=tl.float32)
    if num_tiles >= 4:
        li3, v3 = _mhc_post_pre_tile_pass1(
            3,
            tile_h,
            hidden_size,
            token_hidden_offset,
            token_residual_offset,
            hidden_states,
            residual,
            residual_out,
            post0,
            post1,
            post2,
            post3,
            p0,
            p1,
            p2,
            p3,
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
        )
        var_sum += v3
    if num_tiles >= 5:
        li4, v4 = _mhc_post_pre_tile_pass1(
            4,
            tile_h,
            hidden_size,
            token_hidden_offset,
            token_residual_offset,
            hidden_states,
            residual,
            residual_out,
            post0,
            post1,
            post2,
            post3,
            p0,
            p1,
            p2,
            p3,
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
        )
        var_sum += v4
    return li3, li4, var_sum


@triton.jit
def _mhc_post_pre_reg_pass2(
    li0,
    li1,
    li2,
    li3,
    li4,
    tile_h: tl.constexpr,
    hidden_size: tl.constexpr,
    num_tiles: tl.constexpr,
    k_tiles: tl.constexpr,
    token_id,
    token_hidden_offset,
    norm_scale,
    weight,
    x_out,
    q_out,
    s_out,
    quantize_fp8: tl.constexpr,
):
    """Apply RMSNorm and optional FP8 quantization across up to five tiles."""
    _mhc_post_pre_tile_pass2(
        li0,
        0,
        tile_h,
        hidden_size,
        k_tiles,
        token_id,
        token_hidden_offset,
        norm_scale,
        weight,
        x_out,
        q_out,
        s_out,
        quantize_fp8,
    )
    if num_tiles >= 2:
        _mhc_post_pre_tile_pass2(
            li1,
            1,
            tile_h,
            hidden_size,
            k_tiles,
            token_id,
            token_hidden_offset,
            norm_scale,
            weight,
            x_out,
            q_out,
            s_out,
            quantize_fp8,
        )
    if num_tiles >= 3:
        _mhc_post_pre_tile_pass2(
            li2,
            2,
            tile_h,
            hidden_size,
            k_tiles,
            token_id,
            token_hidden_offset,
            norm_scale,
            weight,
            x_out,
            q_out,
            s_out,
            quantize_fp8,
        )
    if num_tiles >= 4:
        _mhc_post_pre_tile_pass2(
            li3,
            3,
            tile_h,
            hidden_size,
            k_tiles,
            token_id,
            token_hidden_offset,
            norm_scale,
            weight,
            x_out,
            q_out,
            s_out,
            quantize_fp8,
        )
    if num_tiles >= 5:
        _mhc_post_pre_tile_pass2(
            li4,
            4,
            tile_h,
            hidden_size,
            k_tiles,
            token_id,
            token_hidden_offset,
            norm_scale,
            weight,
            x_out,
            q_out,
            s_out,
            quantize_fp8,
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _mhc_post_pre_norm_hc4_reg_kernel(
    comb,
    residual,
    post,
    hidden_states,
    pre_mix,
    weight,
    residual_out,
    x_out,
    q_out,
    s_out,
    num_tokens,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    tile_h: tl.constexpr,
    quantize_fp8: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Register-resident hc=4 post+pre-norm for up to five 1024-wide tiles."""
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token_id = tl.program_id(0).to(tl.int64)
    token_hidden_offset = token_id * hidden_size
    token_residual_offset = token_id * (4 * hidden_size)
    post_base = token_id * 4
    comb_base = token_id * 16

    post0 = tl.load(post + post_base).to(tl.float32)
    post1 = tl.load(post + post_base + 1).to(tl.float32)
    post2 = tl.load(post + post_base + 2).to(tl.float32)
    post3 = tl.load(post + post_base + 3).to(tl.float32)
    p0 = tl.load(pre_mix + post_base).to(tl.float32)
    p1 = tl.load(pre_mix + post_base + 1).to(tl.float32)
    p2 = tl.load(pre_mix + post_base + 2).to(tl.float32)
    p3 = tl.load(pre_mix + post_base + 3).to(tl.float32)

    c00 = tl.load(comb + comb_base + 0).to(tl.float32)
    c01 = tl.load(comb + comb_base + 1).to(tl.float32)
    c02 = tl.load(comb + comb_base + 2).to(tl.float32)
    c03 = tl.load(comb + comb_base + 3).to(tl.float32)
    c10 = tl.load(comb + comb_base + 4).to(tl.float32)
    c11 = tl.load(comb + comb_base + 5).to(tl.float32)
    c12 = tl.load(comb + comb_base + 6).to(tl.float32)
    c13 = tl.load(comb + comb_base + 7).to(tl.float32)
    c20 = tl.load(comb + comb_base + 8).to(tl.float32)
    c21 = tl.load(comb + comb_base + 9).to(tl.float32)
    c22 = tl.load(comb + comb_base + 10).to(tl.float32)
    c23 = tl.load(comb + comb_base + 11).to(tl.float32)
    c30 = tl.load(comb + comb_base + 12).to(tl.float32)
    c31 = tl.load(comb + comb_base + 13).to(tl.float32)
    c32 = tl.load(comb + comb_base + 14).to(tl.float32)
    c33 = tl.load(comb + comb_base + 15).to(tl.float32)

    num_tiles: tl.constexpr = (hidden_size + tile_h - 1) // tile_h
    tl.static_assert(num_tiles <= 5, "reg kernel holds at most five tiles")
    k_tiles: tl.constexpr = (hidden_size + 127) // 128

    # Keep BF16 pre-mix tiles in registers instead of spilling through x_out.
    li0, li1, li2, var_sum = _mhc_post_pre_reg_pass1(
        tile_h,
        hidden_size,
        num_tiles,
        token_hidden_offset,
        token_residual_offset,
        hidden_states,
        residual,
        residual_out,
        post0,
        post1,
        post2,
        post3,
        p0,
        p1,
        p2,
        p3,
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
    )
    li3, li4, var_sum_hi = _mhc_post_pre_reg_pass1_hi(
        li0,
        tile_h,
        hidden_size,
        num_tiles,
        token_hidden_offset,
        token_residual_offset,
        hidden_states,
        residual,
        residual_out,
        post0,
        post1,
        post2,
        post3,
        p0,
        p1,
        p2,
        p3,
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
    )
    var_sum += var_sum_hi
    norm_scale = tl.rsqrt(var_sum / hidden_size + eps)
    _mhc_post_pre_reg_pass2(
        li0,
        li1,
        li2,
        li3,
        li4,
        tile_h,
        hidden_size,
        num_tiles,
        k_tiles,
        token_id,
        token_hidden_offset,
        norm_scale,
        weight,
        x_out,
        q_out,
        s_out,
        quantize_fp8,
    )

    if quantize_fp8:
        padded_m = ((num_tokens + 127) // 128) * 128
        pad_row = num_tokens + token_id
        while pad_row < padded_m:
            for t in tl.static_range(0, num_tiles):
                scale_cols = t * (tile_h // 32) + tl.arange(0, tile_h // 32)
                pad_offset = _fp8_swizzled_scale_offset(pad_row, scale_cols, k_tiles)
                tl.store(
                    s_out + pad_offset,
                    tl.zeros((tile_h // 32,), dtype=tl.uint8),
                    mask=scale_cols < k_tiles * 4,
                )
            pad_row += num_tokens
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_tokens"])
def _mhc_post_pre_norm_hc4_kernel(
    comb,
    residual,
    post,
    hidden_states,
    pre_mix,
    weight,
    residual_out,
    x_out,
    q_out,
    s_out,
    num_tokens,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    tile_h: tl.constexpr,
    quantize_fp8: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token_id = tl.program_id(0).to(tl.int64)
    token_hidden_offset = token_id * hidden_size
    token_residual_offset = token_id * (4 * hidden_size)
    post_base = token_id * 4
    comb_base = token_id * 16

    post0 = tl.load(post + post_base).to(tl.float32)
    post1 = tl.load(post + post_base + 1).to(tl.float32)
    post2 = tl.load(post + post_base + 2).to(tl.float32)
    post3 = tl.load(post + post_base + 3).to(tl.float32)
    p0 = tl.load(pre_mix + post_base).to(tl.float32)
    p1 = tl.load(pre_mix + post_base + 1).to(tl.float32)
    p2 = tl.load(pre_mix + post_base + 2).to(tl.float32)
    p3 = tl.load(pre_mix + post_base + 3).to(tl.float32)

    c00 = tl.load(comb + comb_base + 0).to(tl.float32)
    c01 = tl.load(comb + comb_base + 1).to(tl.float32)
    c02 = tl.load(comb + comb_base + 2).to(tl.float32)
    c03 = tl.load(comb + comb_base + 3).to(tl.float32)
    c10 = tl.load(comb + comb_base + 4).to(tl.float32)
    c11 = tl.load(comb + comb_base + 5).to(tl.float32)
    c12 = tl.load(comb + comb_base + 6).to(tl.float32)
    c13 = tl.load(comb + comb_base + 7).to(tl.float32)
    c20 = tl.load(comb + comb_base + 8).to(tl.float32)
    c21 = tl.load(comb + comb_base + 9).to(tl.float32)
    c22 = tl.load(comb + comb_base + 10).to(tl.float32)
    c23 = tl.load(comb + comb_base + 11).to(tl.float32)
    c30 = tl.load(comb + comb_base + 12).to(tl.float32)
    c31 = tl.load(comb + comb_base + 13).to(tl.float32)
    c32 = tl.load(comb + comb_base + 14).to(tl.float32)
    c33 = tl.load(comb + comb_base + 15).to(tl.float32)

    var_sum = tl.zeros((), dtype=tl.float32)
    num_tiles: tl.constexpr = (hidden_size + tile_h - 1) // tile_h
    k_tiles: tl.constexpr = (hidden_size + 127) // 128

    for t in tl.static_range(0, num_tiles):
        offs = t * tile_h + tl.arange(0, tile_h)
        mask = offs < hidden_size
        hv = tl.load(
            hidden_states + token_hidden_offset + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc0 = post0 * hv
        acc1 = post1 * hv
        acc2 = post2 * hv
        acc3 = post3 * hv

        rv0 = tl.load(
            residual + token_residual_offset + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc0 = tl.fma(c00, rv0, acc0)
        acc1 = tl.fma(c01, rv0, acc1)
        acc2 = tl.fma(c02, rv0, acc2)
        acc3 = tl.fma(c03, rv0, acc3)

        rv1 = tl.load(
            residual + token_residual_offset + hidden_size + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc0 = tl.fma(c10, rv1, acc0)
        acc1 = tl.fma(c11, rv1, acc1)
        acc2 = tl.fma(c12, rv1, acc2)
        acc3 = tl.fma(c13, rv1, acc3)

        rv2 = tl.load(
            residual + token_residual_offset + hidden_size * 2 + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc0 = tl.fma(c20, rv2, acc0)
        acc1 = tl.fma(c21, rv2, acc1)
        acc2 = tl.fma(c22, rv2, acc2)
        acc3 = tl.fma(c23, rv2, acc3)

        rv3 = tl.load(
            residual + token_residual_offset + hidden_size * 3 + offs,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc0 = tl.fma(c30, rv3, acc0)
        acc1 = tl.fma(c31, rv3, acc1)
        acc2 = tl.fma(c32, rv3, acc2)
        acc3 = tl.fma(c33, rv3, acc3)

        r0 = acc0.to(tl.bfloat16)
        r1 = acc1.to(tl.bfloat16)
        r2 = acc2.to(tl.bfloat16)
        r3 = acc3.to(tl.bfloat16)
        tl.store(
            residual_out + token_residual_offset + offs,
            r0,
            mask=mask,
            eviction_policy="evict_first",
        )
        tl.store(
            residual_out + token_residual_offset + hidden_size + offs,
            r1,
            mask=mask,
            eviction_policy="evict_first",
        )
        tl.store(
            residual_out + token_residual_offset + hidden_size * 2 + offs,
            r2,
            mask=mask,
            eviction_policy="evict_first",
        )
        tl.store(
            residual_out + token_residual_offset + hidden_size * 3 + offs,
            r3,
            mask=mask,
            eviction_policy="evict_first",
        )

        # Preserve the BF16 rounding boundary before RMSNorm.
        li = (
            p0 * r0.to(tl.float32)
            + p1 * r1.to(tl.float32)
            + p2 * r2.to(tl.float32)
            + p3 * r3.to(tl.float32)
        ).to(tl.bfloat16)
        tl.store(
            x_out + token_hidden_offset + offs,
            li,
            mask=mask,
            eviction_policy="evict_last",
        )
        li_f32 = li.to(tl.float32)
        var_sum += tl.sum(tl.where(mask, li_f32 * li_f32, 0.0), axis=0)

    norm_scale = tl.rsqrt(var_sum / hidden_size + eps)
    for t in tl.static_range(0, num_tiles):
        offs = t * tile_h + tl.arange(0, tile_h)
        mask = offs < hidden_size
        li_f32 = tl.load(x_out + token_hidden_offset + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        w = tl.load(
            weight + offs, mask=mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        normalized = (li_f32 * norm_scale * w).to(tl.bfloat16)
        tl.store(x_out + token_hidden_offset + offs, normalized, mask=mask)
        if quantize_fp8:
            values = tl.reshape(normalized.to(tl.float32), (tile_h // 32, 32))
            amax = tl.maximum(tl.max(tl.abs(values), 1), 1.0e-4)
            raw = amax * (1.0 / 448.0)
            bits = raw.to(tl.int32, bitcast=True)
            exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            scale = (exponent << 23).to(tl.float32, bitcast=True)
            quantized = tl.reshape(tl.div_rn(values, scale[:, None]), (tile_h,)).to(
                tl.float8e4nv
            )
            tl.store(q_out + token_hidden_offset + offs, quantized, mask=mask)
            scale_cols = t * (tile_h // 32) + tl.arange(0, tile_h // 32)
            scale_offset = _fp8_swizzled_scale_offset(token_id, scale_cols, k_tiles)
            tl.store(
                s_out + scale_offset,
                exponent.to(tl.uint8),
                mask=scale_cols < hidden_size // 32,
            )

    if quantize_fp8:
        padded_m = ((num_tokens + 127) // 128) * 128
        pad_row = num_tokens + token_id
        while pad_row < padded_m:
            for t in tl.static_range(0, num_tiles):
                scale_cols = t * (tile_h // 32) + tl.arange(0, tile_h // 32)
                pad_offset = _fp8_swizzled_scale_offset(pad_row, scale_cols, k_tiles)
                tl.store(
                    s_out + pad_offset,
                    tl.zeros((tile_h // 32,), dtype=tl.uint8),
                    mask=scale_cols < k_tiles * 4,
                )
            pad_row += num_tokens
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def _validate_mhc_post_pre_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    require_fp8_alignment: bool,
) -> tuple[int, int]:
    """Validate shapes, dtypes, and contiguity for fused mHC post+pre-norm.

    Args:
        hidden_states: Contiguous BF16 sublayer output ``[..., H]``.
        residual: Contiguous BF16 residual streams ``[..., 4, H]``.
        post: Contiguous FP32 post mix ``[..., 4]`` or ``[..., 4, 1]``.
        comb: Contiguous FP32 combine mix ``[..., 4, 4]``.
        pre: Contiguous FP32 consumer pre mix ``[..., 4]``.
        norm_weight: Contiguous BF16 RMSNorm weight ``[H]``.
        norm_eps: Positive RMSNorm epsilon.
        require_fp8_alignment: Whether ``H`` must be divisible by 128 for FP8
            group-32 F8_128x4 scale output.

    Returns:
        Tuple ``(num_tokens, hidden_size)``.
    """
    if not hidden_states.is_cuda:
        raise ValueError("mhc_post_pre_norm requires CUDA tensors")
    if residual.ndim < 3 or residual.shape[-2] != 4:
        raise ValueError("mhc_post_pre_norm requires residual shaped [..., 4, H]")
    hidden_size = residual.shape[-1]
    if hidden_size <= 0 or (require_fp8_alignment and hidden_size % 128 != 0):
        raise ValueError(f"Unsupported hidden_size {hidden_size} for mhc_post_pre_norm")
    prefix = residual.shape[:-2]
    if hidden_states.shape != (*prefix, hidden_size):
        raise ValueError("hidden_states shape must match residual without stream axis")
    if pre.shape != (*prefix, 4):
        raise ValueError("pre shape must match residual[..., :]")
    if post.numel() != residual.numel() // hidden_size or comb.shape != (*prefix, 4, 4):
        raise ValueError("post/comb shapes do not match residual")
    if norm_weight.shape != (hidden_size,) or not norm_weight.is_contiguous():
        raise ValueError(
            f"norm_weight must be contiguous [{hidden_size}], got {tuple(norm_weight.shape)}"
        )
    if norm_eps <= 0:
        raise ValueError(f"norm_eps must be positive, got {norm_eps}")
    if not (
        hidden_states.is_contiguous()
        and residual.is_contiguous()
        and post.is_contiguous()
        and comb.is_contiguous()
        and pre.is_contiguous()
    ):
        raise ValueError("mhc_post_pre_norm requires contiguous input tensors")
    return residual.numel() // (4 * hidden_size), hidden_size


@cache
def _cuda_sm_count(device_index: int) -> int:
    """Return the multiprocessor count of CUDA device ``device_index``."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _mhc_post_pre_norm_maxnreg(device: torch.device, num_tokens: int) -> int:
    """Select the NVIDIA register cap from 5- vs 6-CTA/SM wave counts.

    At 96 registers/thread (5 CTAs/SM for 4 warps) the register-resident kernel
    compiles without local-memory spills, whereas 80 registers/thread (6
    CTAs/SM) spills four registers. Use 96 whenever both caps need the same
    number of CTA waves, and drop to 80 only when 6 CTAs/SM saves a full wave.
    """
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    sm_count = _cuda_sm_count(device_index)
    waves_96 = triton.cdiv(num_tokens, 5 * sm_count)
    waves_80 = triton.cdiv(num_tokens, 6 * sm_count)
    return 96 if waves_96 == waves_80 else 80


def _mhc_post_pre_norm_reg_variants(
    args: Mapping[str, Any],
) -> tuple[dict[str, tuple[int, ...]], ...]:
    """Return NVIDIA register-cap variants to precompile during warmup."""
    if "maxnreg" in args:
        return ({"maxnreg": (80, 96)},)
    return ()


register_triton_warmup(
    _mhc_post_pre_norm_hc4_reg_kernel,
    variants=_mhc_post_pre_norm_reg_variants,
)


def _launch_mhc_post_pre_norm_hc4(
    comb: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    hidden_states: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    residual_out: torch.Tensor,
    x_out: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    norm_eps: float,
    *,
    quantize_fp8: bool,
) -> None:
    """Launch register-resident or tiled hc=4 fused post+pre-norm kernel.

    Writes ``residual_out`` and ``x_out`` in place; when ``quantize_fp8`` is
    True, also writes ``codes`` and ``scales`` in place.

    Args:
        comb: Contiguous FP32 combine weights ``[..., 4, 4]``.
        residual: Contiguous BF16 residual streams ``[..., 4, H]``.
        post: Contiguous FP32 post weights ``[..., 4]`` or ``[..., 4, 1]``.
        hidden_states: Contiguous BF16 sublayer output ``[..., H]``.
        pre: Contiguous FP32 consumer pre weights ``[..., 4]``.
        norm_weight: Contiguous BF16 RMSNorm weight ``[H]``.
        residual_out: Preallocated BF16 residual output matching ``residual``.
        x_out: Preallocated BF16 normalized output matching ``hidden_states``.
        codes: Preallocated E4M3 codes when ``quantize_fp8`` is True; unused
            otherwise.
        scales: Preallocated 1D ``uint8`` UE8M0 scales when ``quantize_fp8`` is
            True; unused otherwise.
        num_tokens: Number of token rows to process.
        hidden_size: Hidden width ``H``.
        norm_eps: Positive RMSNorm epsilon.
        quantize_fp8: Whether to emit swizzled group-32 FP8 codes and scales.
    """
    tile_h = min(1024, triton.next_power_of_2(hidden_size))
    num_tiles = triton.cdiv(hidden_size, tile_h)
    enable_pdl = pdl_enabled()
    launch_kwargs: dict[str, object] = {"launch_pdl": True} if enable_pdl else {}
    if num_tiles <= _MHC_POST_PRE_REG_MAX_TILES:
        # Use spill-free 96 regs/thread (5 CTAs/SM) whenever wave count matches
        # 80 regs/thread (6 CTAs/SM), falling back to 80 only to save a wave.
        if current_platform().is_nvidia:
            launch_kwargs["maxnreg"] = _mhc_post_pre_norm_maxnreg(
                residual.device, num_tokens
            )
        kernel = _mhc_post_pre_norm_hc4_reg_kernel
    else:
        kernel = _mhc_post_pre_norm_hc4_kernel
    kernel_launcher(kernel, (num_tokens,))(
        comb.view(-1, 4, 4),
        residual.view(-1, 4, hidden_size),
        post.view(-1, 4),
        hidden_states.view(-1, hidden_size),
        pre.view(-1, 4),
        norm_weight,
        residual_out,
        x_out,
        codes,
        scales,
        num_tokens,
        hidden_size=hidden_size,
        eps=norm_eps,
        tile_h=tile_h,
        quantize_fp8=quantize_fp8,
        enable_pdl=enable_pdl,
        num_warps=4,
        **launch_kwargs,
    )


@register_kernel(
    "residual",
    "mhc_post_pre_norm",
    name="triton_mhc_post_pre_norm",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(
                hidden_states=dense_tensor_format(torch.bfloat16),
                residual=dense_tensor_format(torch.bfloat16),
                post=dense_tensor_format(torch.float32),
                comb=dense_tensor_format(torch.float32),
                pre=dense_tensor_format(torch.float32),
            )
        }
    ),
    traits={"hc_mult": frozenset({4})},
    priority=Priority.PORTABLE,
)
def triton_mhc_post_pre_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse hc=4 mHC post-mapping with consumer pre-mix and RMSNorm."""
    num_tokens, hidden_size = _validate_mhc_post_pre_norm(
        hidden_states,
        residual,
        post,
        comb,
        pre,
        norm_weight,
        norm_eps,
        require_fp8_alignment=False,
    )
    residual_out = torch.empty_like(residual)
    x_out = torch.empty_like(hidden_states)
    if num_tokens:
        _launch_mhc_post_pre_norm_hc4(
            comb,
            residual,
            post,
            hidden_states,
            pre,
            norm_weight,
            residual_out,
            x_out,
            x_out,
            x_out,
            num_tokens,
            hidden_size,
            norm_eps,
            quantize_fp8=False,
        )
    return residual_out, x_out


@register_kernel(
    "residual",
    "mhc_post_pre_norm_fp8_swizzled",
    name="triton_mhc_post_pre_norm_fp8_swizzled",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(
                hidden_states=dense_tensor_format(torch.bfloat16),
                residual=dense_tensor_format(torch.bfloat16),
                post=dense_tensor_format(torch.float32),
                comb=dense_tensor_format(torch.float32),
                pre=dense_tensor_format(torch.float32),
            )
        }
    ),
    traits={"hc_mult": frozenset({4})},
    priority=Priority.PORTABLE,
)
def triton_mhc_post_pre_norm_fp8_swizzled(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse hc=4 mHC post, pre-mix, RMSNorm, and F8_128x4 FP8 quantization."""
    num_tokens, hidden_size = _validate_mhc_post_pre_norm(
        hidden_states,
        residual,
        post,
        comb,
        pre,
        norm_weight,
        norm_eps,
        require_fp8_alignment=True,
    )
    residual_out = torch.empty_like(residual)
    x_out = torch.empty_like(hidden_states)
    codes = torch.empty(
        (num_tokens, hidden_size),
        dtype=torch.float8_e4m3fn,
        device=residual.device,
    )
    scale_count = triton.cdiv(num_tokens, 128) * 128 * triton.cdiv(hidden_size, 128) * 4
    scales = torch.empty((scale_count,), dtype=torch.uint8, device=residual.device)
    if num_tokens:
        _launch_mhc_post_pre_norm_hc4(
            comb,
            residual,
            post,
            hidden_states,
            pre,
            norm_weight,
            residual_out,
            x_out,
            codes,
            scales,
            num_tokens,
            hidden_size,
            norm_eps,
            quantize_fp8=True,
        )
    return residual_out, x_out, codes, scales


@triton.jit
def _mhc_stream_mean_kernel(
    x_ptr,
    y_ptr,
    hidden_size: tl.constexpr,
    hc_mult: tl.constexpr,
    block_h: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * block_h + tl.arange(0, block_h)
    mask = col < hidden_size
    base = row * (hc_mult * hidden_size) + col
    acc = tl.zeros((block_h,), dtype=tl.float32)
    for stream in tl.static_range(hc_mult):
        acc += tl.load(x_ptr + base + stream * hidden_size, mask=mask, other=0.0).to(
            tl.float32
        )
    tl.store(
        y_ptr + row * hidden_size + col,
        (acc * (1.0 / hc_mult)).to(y_ptr.dtype.element_ty),
        mask=mask,
    )


@register_kernel(
    "residual",
    "mhc_stream_mean",
    name="triton_mhc_stream_mean",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(("residual",), "dense", _DTYPES),
    priority=Priority.PORTABLE,
)
def triton_mhc_stream_mean(residual: torch.Tensor) -> torch.Tensor:
    """Mean across the stream axis of contiguous ``[..., HC, H]`` residuals."""
    if not residual.is_contiguous():
        raise ValueError("mhc_stream_mean requires a contiguous residual tensor")
    hc = residual.shape[-2]
    hidden = residual.shape[-1]
    tokens = residual.numel() // (hc * hidden)
    out = residual.new_empty((*residual.shape[:-2], hidden))
    if tokens:
        block_h = min(2048, triton.next_power_of_2(hidden))
        num_warps = 8 if block_h >= 2048 else 4
        _mhc_stream_mean_kernel[(tokens, triton.cdiv(hidden, block_h))](
            residual,
            out,
            hidden_size=hidden,
            hc_mult=hc,
            block_h=block_h,
            num_warps=num_warps,
        )
    return out


def mhc_pre_layer_norm_hc4(
    pre_mix: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    eps: float,
) -> None:
    """Form an hc=4 mHC layer input and apply RMSNorm in one kernel.

    Args:
        pre_mix: FP32 mixing coefficients shaped ``[..., 4]``.
        residual: BF16 residual streams shaped ``[..., 4, hidden_size]``.
        weight: BF16 or FP32 RMSNorm weight shaped ``[hidden_size]``.
        out: BF16 output buffer shaped ``[..., hidden_size]``.
        eps: RMSNorm epsilon.

    Returns:
        None. ``out`` is written in place.
    """
    if residual.shape[-2] != 4 or pre_mix.shape[-1] != 4:
        raise ValueError("mhc_pre_layer_norm_hc4 requires exactly four streams")
    hidden_size = residual.shape[-1]
    if weight.shape != (hidden_size,):
        raise ValueError(
            f"weight shape {tuple(weight.shape)} does not match hidden size "
            f"{hidden_size}"
        )
    if out.shape != (*residual.shape[:-2], hidden_size):
        raise ValueError(
            f"out shape {tuple(out.shape)} does not match residual prefix "
            f"{tuple(residual.shape[:-2])} and hidden size {hidden_size}"
        )
    if not (pre_mix.is_contiguous() and residual.is_contiguous()):
        raise ValueError("pre_mix and residual must be contiguous")
    if not (weight.is_contiguous() and out.is_contiguous()):
        raise ValueError("weight and out must be contiguous")

    num_tokens = residual.numel() // (4 * hidden_size)
    if num_tokens == 0:
        return
    block_h = triton.next_power_of_2(hidden_size)
    enable_pdl = pdl_enabled()
    _mhc_pre_layer_norm_hc4_kernel[(num_tokens,)](
        pre_mix,
        residual,
        weight,
        out,
        hidden_size=hidden_size,
        eps=eps,
        block_h=block_h,
        ENABLE_PDL=enable_pdl,
        num_warps=8,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def _mhc_prefill_config_hc4(num_tokens: int) -> tuple[int, int, int]:
    if num_tokens <= 1024:
        return 8, 32, 256
    if num_tokens <= 2048:
        return 8, 64, 128
    if num_tokens <= 4096:
        return 4, 64, 256
    if num_tokens <= 8192:
        return 2, 64, 256
    return 1, 64, 256


def _mhc_mixes_impl(
    residual,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    prenorm_gemm,
    pre_mix_reduce,
):
    tokens, _, hidden = residual.shape
    splits = compute_mhc_num_splits(
        residual.device, 64, 4 * hidden, max(1, triton.cdiv(tokens, 64))
    )
    projection = torch.empty(
        (splits, tokens, 24), device=residual.device, dtype=torch.float32
    )
    square_sum = torch.empty(
        (splits, tokens), device=residual.device, dtype=torch.float32
    )
    pre = torch.empty((tokens, 4), device=residual.device, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((tokens, 4, 4), device=residual.device, dtype=torch.float32)
    if tokens:
        prenorm_gemm(
            residual.view(tokens, 4 * hidden), weight, projection, square_sum, splits
        )
        pre_mix_reduce(
            projection,
            square_sum,
            scale,
            base,
            pre,
            post,
            comb,
            hidden_size=hidden,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn_iters=sinkhorn_iters,
            n_splits=splits,
            num_tokens=tokens,
        )
    return pre, post, comb


@register_kernel(
    "residual",
    "mhc_mixes",
    name="triton_mhc_mixes",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {format_signature(residual=dense_tensor_format(torch.bfloat16))}
    ),
    priority=Priority.PORTABLE,
)
def triton_mhc_mixes(residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters):
    return _mhc_mixes_impl(
        residual,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        _mhc_prenorm_gemm_triton,
        mhc_pre_mix_hc4,
    )


@triton.jit(do_not_specialize=["X0", "X1"])
def _mhc_init_kernel(
    X, Y, PRE, X0, X1, H: tl.constexpr, HC: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    d = tile * B + tl.arange(0, B)
    # Strided views can span more than int32 elements within one row.
    value = tl.load(X + row * X0 + d.to(tl.int64) * X1, d < H, 0)
    for stream in tl.static_range(HC):
        tl.store(Y + (row * HC + stream) * H + d, value, d < H)
        if tile == 0:
            tl.store(PRE + row * HC + stream, 1.0 if stream == 0 else 0.0)


@register_kernel(
    "residual",
    "mhc_init",
    name="triton_mhc_init",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(("hidden",), "dense", _DTYPES),
    priority=Priority.PORTABLE,
)
def triton_mhc_init(hidden, hc_mult):
    rows, width = hidden.shape
    residual = hidden.new_empty((rows, hc_mult, width))
    pre = torch.empty((rows, hc_mult), dtype=torch.float32, device=hidden.device)
    if rows:
        _mhc_init_kernel[(rows, triton.cdiv(width, 1024))](
            hidden,
            residual,
            pre,
            hidden.stride(0),
            hidden.stride(1),
            H=width,
            HC=hc_mult,
            B=1024,
            num_warps=4,
        )
    return residual, pre


def mhc_apply_pre(residual: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Collapse BF16 [...,HC,H] with FP32 [...,HC] weights, returning BF16 [...,H]."""
    hidden = residual.shape[-1]
    hc = residual.shape[-2]
    tokens = residual.numel() // (hc * hidden)
    out = residual.new_empty((*residual.shape[:-2], hidden))
    if tokens:
        _mhc_pre_layer_triton_kernel[(tokens, triton.cdiv(hidden, 1024))](
            pre,
            residual,
            out,
            hidden_size=hidden,
            hc_mult=hc,
            block_h=1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


@register_kernel(
    "residual",
    "mhc_apply_pre",
    name="triton_mhc_apply_pre",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {
            format_signature(
                residual=dense_tensor_format(torch.bfloat16),
                pre=dense_tensor_format(torch.float32),
            )
        }
    ),
    priority=Priority.PORTABLE,
)
def triton_mhc_apply_pre(
    residual: torch.Tensor,
    pre: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
) -> torch.Tensor:
    """Collapse residual streams with ``pre``, optionally fusing RMSNorm (hc=4)."""
    if norm_weight is None:
        return mhc_apply_pre(residual, pre)
    out = residual.new_empty((*residual.shape[:-2], residual.shape[-1]))
    mhc_pre_layer_norm_hc4(pre, residual, norm_weight, out, eps=norm_eps)
    return out


@triton.jit
def _normalized_dot_gate_kernel(
    H,
    KV,
    QW,
    KW,
    Mask,
    O,
    D: tl.constexpr,
    HC: tl.constexpr,
    EPS: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hc = tl.program_id(1)
    d = tl.arange(0, B)
    h = tl.load(H + (row * HC + hc) * D + d, d < D, 0).to(tl.float32)
    key = tl.load(KV + row * (HC + 1) * D + hc * D + d, d < D, 0).to(tl.float32)
    qw = tl.load(QW + hc * D + d, d < D, 0).to(tl.float32)
    kw = tl.load(KW + hc * D + d, d < D, 0).to(tl.float32)
    weight = qw * kw
    rstd = tl.rsqrt(tl.sum(h * h, 0) / D + EPS) * tl.rsqrt(
        tl.sum(key * key, 0) / D + EPS
    )
    dot = tl.sum(h * weight * key, 0) * rstd * (D**-0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    signed = tl.where(dot.to(tl.int32, bitcast=True) < 0, -magnitude, magnitude)
    gate = tl.sigmoid(signed)
    gate = tl.where(tl.load(Mask + row) != 0, gate, 0.0)
    value = tl.load(KV + row * (HC + 1) * D + HC * D + d, d < D, 0).to(tl.float32)
    out = h + gate * value
    tl.store(O + (row * HC + hc) * D + d, out, d < D)


@register_kernel(
    "residual",
    "normalized_dot_gate",
    name="triton_normalized_dot_gate",
    solution="triton",
    signatures=[format_signature(residual=dense_tensor_format(torch.bfloat16))],
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd", "ascend"})),
    priority=Priority.PORTABLE,
)
def normalized_dot_gate(residual, key_value, query_weight, key_weight, mask, eps):
    """Apply a normalized, signed-square-root dot-product gate in one pass."""
    hc, dim = residual.shape[-2:]
    tokens = residual.numel() // (hc * dim)
    out = torch.empty_like(residual)
    if tokens:
        _normalized_dot_gate_kernel[(tokens, hc)](
            residual,
            key_value,
            query_weight,
            key_weight,
            mask,
            out,
            dim,
            hc,
            eps,
            triton.next_power_of_2(dim),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


# Preserve the fast single-split specialization; all other counts share a key.
register_triton_warmup(_mhc_pre_mix_hc4_kernel, variants=({"n_splits": (1, 2)},))


# ===-----------------------------------------------------------------------===#
# Hyper-connection finalize combine-norm (Triton, registered for AMD gfx950)
# ===-----------------------------------------------------------------------===#


def _finalize_combine_norm_launch_metadata(grid, kernel, args):
    """Report the routes, shared output and streams read and the streams written.

    Each program re-reads its token's MoE operands.
    """
    rows, hidden, hc = grid[0], args["HIDDEN"], args["HC_COUNT"]
    moe_bytes = rows * grid[1] * hidden * 2 * (args["TOPK"] + 2)
    return {
        "name": kernel.name,
        "bytes": moe_bytes + rows * hc * hidden * 2 * 3,
    }


@triton.jit(launch_metadata=_finalize_combine_norm_launch_metadata)
def _hyperconnection_finalize_combine_norm_kernel(
    route_outputs_ptr,
    route_rows_ptr,
    route_weights_ptr,
    moe_input_ptr,
    shared_gate_weight_ptr,
    shared_output_ptr,
    residual_ptr,
    inject_ptr,
    norm_weight_ptr,
    residual_out_ptr,
    norm_out_ptr,
    norm_weight_group_stride,
    eps: tl.constexpr,
    route_row_stride: tl.constexpr,
    HIDDEN: tl.constexpr,
    HC_COUNT: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKEN_ORDER: tl.constexpr,
    GROUPS: tl.constexpr,
):
    # One program per (token, GROUPS branches). Each program finalizes the
    # token's whole MoE output row (the branches share it), then injects it
    # into its branches and normalizes them, with the separate kernels' code.
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < HIDDEN
    block_output = moe_finalize_gate_add_columns(
        route_outputs_ptr,
        route_rows_ptr,
        route_weights_ptr,
        moe_input_ptr,
        shared_gate_weight_ptr,
        shared_output_ptr,
        row,
        offsets,
        HIDDEN,
        route_row_stride,
        TOPK,
        BLOCK,
        TOKEN_ORDER,
        True,
        True,
    ).to(tl.float32)
    for i in tl.static_range(GROUPS):
        group = tl.program_id(1) * GROUPS + i
        positions = row * (HC_COUNT * HIDDEN) + group * HIDDEN + offsets
        residual = tl.load(residual_ptr + positions, mask=mask, other=0.0).to(
            tl.float32
        )
        weight = tl.load(
            norm_weight_ptr + group * norm_weight_group_stride + offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        logit = tl.load(inject_ptr + row * HC_COUNT + group).to(tl.float32)
        gated_residual_combine_norm_store(
            residual,
            weight,
            block_output,
            logit,
            positions,
            mask,
            residual_out_ptr,
            norm_out_ptr,
            eps,
            HIDDEN,
        )


def _finalize_combine_norm_groups(rows: int, hc_count: int) -> int:
    """Branches per program. Every program finalizes its token's row, so few
    programs per token cut that repeated work once the rows fill the GPU.
    One branch per program up to 255 rows, two from 256 to 2,047 rows, four
    from 2,048 rows (MI350X, H2048 / HC4, cold-cache graph replay: measured
    at 192, 256, 1,024 and 4,096 rows)."""
    if rows < 256:
        groups = 1
    elif rows < 2048:
        groups = 2
    else:
        groups = 4
    while hc_count % groups:
        groups //= 2
    return groups


def _finalize_combine_norm_variants(
    args: Mapping[str, Any],
) -> tuple[dict[str, tuple[int, ...]], ...]:
    hc_count = args["HC_COUNT"]
    supported_groups = {groups for groups in (1, 2, 4) if hc_count % groups == 0}
    return ({"GROUPS": tuple(sorted(supported_groups))},)


register_triton_warmup(
    _hyperconnection_finalize_combine_norm_kernel,
    variants=_finalize_combine_norm_variants,
)


@register_kernel(
    "residual",
    "hyperconnection_finalize_combine_norm",
    name="triton_hyperconnection_finalize_combine_norm",
    solution="triton",
    signatures=[
        format_signature(
            route_outputs=dense_tensor_format(torch.bfloat16),
            residual=dense_tensor_format(torch.bfloat16),
        )
    ],
    # Measured on gfx950 only (faster than the two launches at every row
    # count from 8 to 8192); other platforms keep the two launches.
    capability=CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
    ),
    traits={
        # Both separate kernels reduce a row with four warps up to 2048
        # columns; one launch reproduces both reductions only there.
        "hidden_size": frozenset(range(1, 2049)),
    },
    priority=Priority.PERFORMANT,
)
def triton_hyperconnection_finalize_combine_norm(
    moe_output: DeferredMoEOutput,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finalize the MoE output, then combine and normalize residual streams.

    MoE finalize with the shared-expert gate add, then the gated residual
    combine and per-branch Gemma RMSNorm, in one launch; bitwise equal to
    ``moe_finalize_gate_add`` followed by ``gated_residual_combine_norm``.

    Args:
        moe_output: The deferred MoE block output, ``hidden_size`` wide.
            ``DeferredMoEOutput`` gives the shape and dtype of each operand.
        residual: BF16 ``[tokens, hc_count * hidden_size]`` residual streams.
        inject_logits: BF16 ``[tokens, hc_count]`` injection logits. The
            multiplier is ``2 * sigmoid(logit)``.
        norm_weight: BF16 Gemma weight offsets. ``[hc_count * hidden_size]``
            gives each branch its own weight. ``[hidden_size]`` is one weight
            that every branch shares.
        hc_count: Number of residual branches.
        hidden_size: Width of one branch and of the MoE output.
        eps: Epsilon added to each branch's mean square.

    Returns:
        ``(combined, normalized)``: the updated residual streams, and their
        per-branch normalization. Both are BF16 and shaped like ``residual``.
    """
    route_outputs = moe_output.route_outputs
    route_rows = moe_output.route_rows
    route_weights = moe_output.route_weights
    rows = moe_output.moe_input.shape[0]
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    block = triton.next_power_of_2(hidden_size)
    groups = _finalize_combine_norm_groups(rows, hc_count)
    kernel_launcher(
        _hyperconnection_finalize_combine_norm_kernel, (rows, hc_count // groups)
    )(
        route_outputs,
        # The token-order kernel reads no row map; any tensor fills it.
        route_rows if route_rows is not None else route_weights,
        route_weights,
        moe_output.moe_input,
        moe_output.shared_gate_weight,
        moe_output.shared_output,
        residual,
        inject_logits,
        norm_weight,
        combined,
        normalized,
        hidden_size if norm_weight.numel() == hc_count * hidden_size else 0,
        eps=eps,
        route_row_stride=route_outputs.stride(0),
        HIDDEN=hidden_size,
        HC_COUNT=hc_count,
        TOPK=route_weights.shape[1],
        BLOCK=block,
        TOKEN_ORDER=route_rows is None,
        GROUPS=groups,
        # The separate kernels' warps, which fix both reductions' order.
        num_warps=moe_finalize_num_warps(hidden_size),
    )
    return combined, normalized
