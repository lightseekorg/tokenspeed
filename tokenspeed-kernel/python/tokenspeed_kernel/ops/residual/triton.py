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
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.ops.activation.triton import (
    moe_finalize_gate_add_columns,
    moe_finalize_num_warps,
)
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.layernorm.triton import gated_residual_combine_norm_store
from tokenspeed_kernel.ops.tuning import is_warming_up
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
from tokenspeed_kernel.warmup import (
    compile_registered_variants,
    kernel_launcher,
    register_triton_warmup,
)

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
    """GEMM plus Triton-epilogue path for general decode and prefill shapes.

    Both projections dispatch through the GEMM registry, so decode rows reach
    the platform's weight-streaming kernels where one is registered.
    """
    # Model loading aligns BF16/FP16 GEMM output widths; discard only the
    # extra output columns, preserving the GEMM's aligned row stride.
    # The first projection may run before a PDL producer finishes writing the
    # weights; keep it on torch_mm then, which loads nothing until the
    # producer is done. The second projection follows the epilogue's PDL wait.
    projected = mm(
        normalized,
        projection_weight,
        override=None if weights_independent else "torch_mm",
    )[:, :projection_rows]
    activated, inject = _launch_projection_epilogue(
        projected, lowrank, hc_count, projection_scale
    )
    gate = mm(activated, up_weight)
    return _launch_mix_epilogue(gate, normalized, hc_count, hidden_size), inject


if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx120x.hyperconnection import (
        launch_triton_hyperconnection_mix_gfx120x,
    )

    @register_kernel(
        "residual",
        "hyperconnection_mix",
        name="triton_hyperconnection_mix_gfx120x",
        solution="triton_gfx120x",
        capability=CapabilityRequirement(
            vendors=frozenset({"amd"}),
            min_arch_version=ArchVersion(12, 0),
            max_arch_version=ArchVersion(12, 0),
        ),
        signatures=format_signatures(
            ("normalized", "projection_weight", "up_weight"), "dense", {torch.bfloat16}
        ),
        traits={
            # The only shape measured on gfx1201.
            "hc_count": frozenset({4}),
            "hidden_size": frozenset({2048}),
            "lowrank": frozenset({256}),
            "contiguous": frozenset({True}),
            "deterministic": frozenset({False, True}),
            "weights_independent": frozenset({False, True}),
        },
        priority=Priority.SPECIALIZED,
    )
    def triton_hyperconnection_mix_gfx120x(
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
        """Mix with the RDNA4 split-K down and gated up projections."""
        # Only PDL producers use weights_independent.
        del weights_independent, packed_up_weight
        return launch_triton_hyperconnection_mix_gfx120x(
            normalized,
            projection_weight,
            up_weight,
            hc_count,
            hidden_size,
            lowrank,
            projection_rows,
            projection_scale,
        )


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
    token_residual_offset = token_id * 4 * hidden_size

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
        # Derive the tile width solely from static hidden_size so token count
        # never enters the JIT cache key, widening large widths to cut CTA
        # scheduling and redundant post/comb loads.
        block_h = min(2048, max(256, triton.next_power_of_2(hidden_size)))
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
def _mhc_pre_weighted_tile_hc4(
    residual,
    residual_base,
    offs,
    mask,
    hidden_size: tl.constexpr,
    evict: tl.constexpr,
    p0,
    p1,
    p2,
    p3,
):
    r0 = tl.load(
        residual + residual_base + offs,
        mask=mask,
        other=0.0,
        eviction_policy=evict,
    ).to(tl.float32)
    r1 = tl.load(
        residual + residual_base + hidden_size + offs,
        mask=mask,
        other=0.0,
        eviction_policy=evict,
    ).to(tl.float32)
    r2 = tl.load(
        residual + residual_base + 2 * hidden_size + offs,
        mask=mask,
        other=0.0,
        eviction_policy=evict,
    ).to(tl.float32)
    r3 = tl.load(
        residual + residual_base + 3 * hidden_size + offs,
        mask=mask,
        other=0.0,
        eviction_policy=evict,
    ).to(tl.float32)
    # Match the CUDA mHC epilogue's FMA order even with FP fusion disabled.
    # Round the weighted sum to BF16 before RMSNorm.
    acc = tl.fma(p1, r1, p0 * r0)
    acc = tl.fma(p2, r2, acc)
    acc = tl.fma(p3, r3, acc)
    return acc.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _store_group32_fp8_tile(
    normalized,
    out,
    q_out,
    s_out,
    out_base,
    offs,
    mask,
    tile_start,
    token_id,
    stride_s,
    hidden_size: tl.constexpr,
    block_d: tl.constexpr,
    packed_scales: tl.constexpr,
):
    tl.store(
        out + out_base + offs,
        normalized,
        mask=mask,
        eviction_policy="evict_first",
    )
    num_groups: tl.constexpr = block_d // 32
    values = tl.reshape(normalized.to(tl.float32), (num_groups, 32))
    raw = tl.maximum(tl.max(tl.abs(values), 1), 1e-4) * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    quantized = tl.reshape(
        values * (1.0 / (exponent << 23).to(tl.float32, bitcast=True))[:, None],
        (block_d,),
    ).to(tl.float8e4nv)
    tl.store(
        q_out + out_base + offs,
        quantized,
        mask=mask,
        eviction_policy="evict_first",
    )

    group_idx = tile_start // 32 + tl.arange(0, num_groups)
    if packed_scales:
        words_per_tile: tl.constexpr = block_d // 128
        packed = tl.sum(
            tl.reshape(
                tl.where(group_idx < hidden_size // 32, exponent, 0),
                (words_per_tile, 4),
            )
            << (tl.arange(0, 4) * 8)[None, :],
            1,
        )
        word_idx = tile_start // 128 + tl.arange(0, words_per_tile).to(tl.int64)
        tl.store(
            s_out + word_idx * stride_s + token_id,
            packed,
            mask=word_idx < hidden_size // 128,
        )
    else:
        tl.store(
            s_out + token_id * (hidden_size // 32) + group_idx,
            exponent.to(tl.uint8),
            mask=group_idx < hidden_size // 32,
        )


@triton.jit
def _mhc_pre_layer_norm_hc4_kernel(
    pre_mix,
    residual,
    weight,
    out,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    block_d: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token_id = tl.program_id(0).to(tl.int64)
    residual_base = token_id * 4 * hidden_size
    out_base = token_id * hidden_size
    p0 = tl.load(pre_mix + token_id * 4).to(tl.float32)
    p1 = tl.load(pre_mix + token_id * 4 + 1).to(tl.float32)
    p2 = tl.load(pre_mix + token_id * 4 + 2).to(tl.float32)
    p3 = tl.load(pre_mix + token_id * 4 + 3).to(tl.float32)
    d = tl.arange(0, block_d)

    if block_d >= hidden_size:
        mask = d < hidden_size
        li = _mhc_pre_weighted_tile_hc4(
            residual, residual_base, d, mask, hidden_size, "evict_first", p0, p1, p2, p3
        )
        norm_scale = tl.rsqrt(tl.sum(li * li, axis=0) / hidden_size + eps)
        norm_weight = tl.load(weight + d, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            out + out_base + d,
            (li * norm_scale * norm_weight).to(out.dtype.element_ty),
            mask=mask,
            eviction_policy="evict_first",
        )
    else:
        var_acc = tl.zeros((block_d,), tl.float32)
        for tile_start in range(0, hidden_size, block_d):
            offs = tile_start + d
            mask = offs < hidden_size
            li = _mhc_pre_weighted_tile_hc4(
                residual,
                residual_base,
                offs,
                mask,
                hidden_size,
                "evict_last",
                p0,
                p1,
                p2,
                p3,
            )
            var_acc += li * li
        norm_scale = tl.rsqrt(tl.sum(var_acc, axis=0) / hidden_size + eps)
        for tile_start in range(0, hidden_size, block_d):
            offs = tile_start + d
            mask = offs < hidden_size
            li = _mhc_pre_weighted_tile_hc4(
                residual,
                residual_base,
                offs,
                mask,
                hidden_size,
                "evict_first",
                p0,
                p1,
                p2,
                p3,
            )
            norm_weight = tl.load(weight + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                out + out_base + offs,
                (li * norm_scale * norm_weight).to(out.dtype.element_ty),
                mask=mask,
                eviction_policy="evict_first",
            )
    # Releasing the next kernel only after the store measured faster than at
    # the start, where its early CTAs slow this kernel down.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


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
    if hidden_size <= 8192:
        block_d = max(32, triton.next_power_of_2(hidden_size))
        num_warps = 4
    else:
        block_d = 1024
        num_warps = 8
    enable_pdl = pdl_enabled()
    _mhc_pre_layer_norm_hc4_kernel[(num_tokens,)](
        pre_mix,
        residual,
        weight,
        out,
        hidden_size=hidden_size,
        eps=eps,
        block_d=block_d,
        ENABLE_PDL=enable_pdl,
        num_warps=num_warps,
        enable_fp_fusion=False,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(do_not_specialize=["scale_stride"])
def _mhc_pre_layer_norm_fp8_group32_hc4_kernel(
    pre_mix,
    residual,
    weight,
    out,
    q_out,
    s_out,
    scale_stride,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    block_d: tl.constexpr,
    packed_scales: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token_id = tl.program_id(0).to(tl.int64)
    residual_base = token_id * 4 * hidden_size
    out_base = token_id * hidden_size
    p0 = tl.load(pre_mix + token_id * 4).to(tl.float32)
    p1 = tl.load(pre_mix + token_id * 4 + 1).to(tl.float32)
    p2 = tl.load(pre_mix + token_id * 4 + 2).to(tl.float32)
    p3 = tl.load(pre_mix + token_id * 4 + 3).to(tl.float32)
    d = tl.arange(0, block_d)
    stride_s = tl.zeros((), dtype=tl.int64) + scale_stride

    if block_d >= hidden_size:
        mask = d < hidden_size
        li = _mhc_pre_weighted_tile_hc4(
            residual, residual_base, d, mask, hidden_size, "evict_first", p0, p1, p2, p3
        )
        norm_scale = tl.rsqrt(tl.sum(li * li, axis=0) / hidden_size + eps)
        norm_weight = tl.load(weight + d, mask=mask, other=0.0).to(tl.float32)
        normalized = (li * norm_scale * norm_weight).to(out.dtype.element_ty)
        _store_group32_fp8_tile(
            normalized,
            out,
            q_out,
            s_out,
            out_base,
            d,
            mask,
            0,
            token_id,
            stride_s,
            hidden_size,
            block_d,
            packed_scales,
        )
    else:
        var_acc = tl.zeros((block_d,), tl.float32)
        for tile_start in range(0, hidden_size, block_d):
            offs = tile_start + d
            mask = offs < hidden_size
            li = _mhc_pre_weighted_tile_hc4(
                residual,
                residual_base,
                offs,
                mask,
                hidden_size,
                "evict_last",
                p0,
                p1,
                p2,
                p3,
            )
            var_acc += li * li
        norm_scale = tl.rsqrt(tl.sum(var_acc, axis=0) / hidden_size + eps)
        for tile_start in range(0, hidden_size, block_d):
            offs = tile_start + d
            mask = offs < hidden_size
            li = _mhc_pre_weighted_tile_hc4(
                residual,
                residual_base,
                offs,
                mask,
                hidden_size,
                "evict_first",
                p0,
                p1,
                p2,
                p3,
            )
            norm_weight = tl.load(weight + offs, mask=mask, other=0.0).to(tl.float32)
            normalized = (li * norm_scale * norm_weight).to(out.dtype.element_ty)
            _store_group32_fp8_tile(
                normalized,
                out,
                q_out,
                s_out,
                out_base,
                offs,
                mask,
                tile_start,
                token_id,
                stride_s,
                hidden_size,
                block_d,
                packed_scales,
            )

    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "residual",
    "mhc_apply_pre_fp8_group32",
    name="triton_mhc_apply_pre_fp8_group32",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=frozenset(
        {
            format_signature(
                residual=dense_tensor_format(torch.bfloat16),
                pre=dense_tensor_format(torch.float32),
            )
        }
    ),
    traits={
        "hc_mult": frozenset({4}),
        "scale_layout": frozenset({"canonical", "packed"}),
    },
    priority=Priority.PORTABLE,
)
def triton_mhc_apply_pre_fp8_group32(
    residual: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    scale_layout: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collapse four mHC streams, apply RMSNorm, and quantize to group-32 FP8.

    Args:
        residual: Contiguous BF16 residual streams shaped ``[..., 4, H]``.
        pre: Contiguous FP32 mixing coefficients shaped ``[..., 4]``.
        norm_weight: Contiguous BF16 or FP32 RMSNorm weight shaped ``[H]``.
        norm_eps: Positive RMSNorm epsilon.
        scale_layout: ``"canonical"`` for uint8 ``[T, H // 32]`` scales or
            ``"packed"`` for MN-major int32 ``[T, H // 128]`` words strided
            ``(1, (T + 3) // 4 * 4)`` for DeepGEMM ``fp8_projection``.

    Returns:
        Tuple ``(normalized, codes, scales)`` with BF16 ``[..., H]``
        normalized rows, contiguous E4M3 ``[T, H]`` codes, and group-32 UE8M0
        scales in ``scale_layout``.
    """
    if scale_layout not in ("canonical", "packed"):
        raise ValueError(f"unsupported group-32 scale layout: {scale_layout!r}")
    if residual.shape[-2] != 4 or pre.shape[-1] != 4:
        raise ValueError("triton_mhc_apply_pre_fp8_group32 requires four streams")
    hidden_size = residual.shape[-1]
    if hidden_size <= 0 or hidden_size % 32 != 0:
        raise ValueError(
            f"hidden_size must be a positive multiple of 32, got {hidden_size}"
        )
    if scale_layout == "packed" and hidden_size % 128 != 0:
        raise ValueError(
            f"packed scale_layout requires hidden_size divisible by 128, got {hidden_size}"
        )
    if (
        norm_weight.shape != (hidden_size,)
        or norm_weight.dtype not in (residual.dtype, torch.float32)
        or norm_weight.device != residual.device
        or pre.device != residual.device
        or not (
            residual.is_contiguous()
            and pre.is_contiguous()
            and norm_weight.is_contiguous()
        )
    ):
        raise ValueError(
            "triton_mhc_apply_pre_fp8_group32 requires contiguous colocated inputs"
        )
    num_tokens = residual.numel() // (4 * hidden_size)
    out = residual.new_empty((*residual.shape[:-2], hidden_size))
    codes = torch.empty(
        (num_tokens, hidden_size), dtype=torch.float8_e4m3fn, device=residual.device
    )
    packed = scale_layout == "packed"
    scale_stride = (num_tokens + 3) // 4 * 4 if packed else 0
    if packed:
        scales = torch.empty(
            (hidden_size // 128) * scale_stride,
            dtype=torch.int32,
            device=residual.device,
        ).as_strided((num_tokens, hidden_size // 128), (1, scale_stride))
    else:
        scales = torch.empty(
            (num_tokens, hidden_size // 32), dtype=torch.uint8, device=residual.device
        )
    if num_tokens:
        if hidden_size <= 8192:
            block_d = max(128, triton.next_power_of_2(hidden_size))
            num_warps = 4
        else:
            block_d = 1024
            num_warps = 8
        enable_pdl = pdl_enabled()
        kernel_launcher(_mhc_pre_layer_norm_fp8_group32_hc4_kernel, (num_tokens,))(
            pre,
            residual,
            norm_weight,
            out,
            codes,
            scales,
            scale_stride,
            hidden_size=hidden_size,
            eps=norm_eps,
            block_d=block_d,
            packed_scales=packed,
            enable_pdl=enable_pdl,
            num_warps=num_warps,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return out, codes, scales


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


@triton.jit(do_not_specialize=["rows"])
def _mhc_stream_mean4_kernel(
    x_ptr,
    out_ptr,
    rows,
    stride_m,
    stride_s,
    out_stride_m,
    hidden_size: tl.constexpr,
    block_d: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    col = tl.program_id(1) * block_d + tl.arange(0, block_d)
    mask = col < hidden_size
    row_ptr = x_ptr + row * stride_m
    out_row_ptr = out_ptr + row * out_stride_m
    s = tl.zeros((), dtype=tl.int64) + stride_s
    v0 = tl.load(row_ptr + col, mask=mask, other=0.0).to(tl.float32)
    v1 = tl.load((row_ptr + s) + col, mask=mask, other=0.0).to(tl.float32)
    v2 = tl.load((row_ptr + 2 * s) + col, mask=mask, other=0.0).to(tl.float32)
    v3 = tl.load((row_ptr + 3 * s) + col, mask=mask, other=0.0).to(tl.float32)
    mean = ((v0 + v1 + v2 + v3) * 0.25).to(tl.bfloat16)
    tl.store(out_row_ptr + col, mean, mask=mask)


@register_kernel(
    "residual",
    "mhc_stream_mean",
    name="triton_mhc_stream_mean",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(("residual",), "dense", {torch.bfloat16}),
    traits={
        "hc_mult": frozenset({4}),
        "hidden_dimension_contiguous": frozenset({True}),
        "inputs_on_same_gpu": frozenset({True}),
    },
    priority=Priority.PERFORMANT,
)
def triton_mhc_stream_mean(residual: torch.Tensor) -> torch.Tensor:
    """Compute the 4-stream BF16 mHC residual mean in FP32 via Triton."""
    if (
        residual.ndim != 3
        or residual.shape[1] != 4
        or residual.dtype != torch.bfloat16
        or residual.stride(2) != 1
        or residual.device.type != "cuda"
    ):
        raise ValueError(
            "triton_mhc_stream_mean requires a 3D BF16 CUDA/ROCm tensor "
            "with 4 streams and contiguous hidden dimension"
        )
    rows, _, hidden_size = residual.shape
    out = residual.new_empty((rows, hidden_size))
    if rows:
        block_d = 1024
        _mhc_stream_mean4_kernel[(rows, triton.cdiv(hidden_size, block_d))](
            residual,
            out,
            rows,
            residual.stride(0),
            residual.stride(1),
            out.stride(0),
            hidden_size=hidden_size,
            block_d=block_d,
            num_warps=8,
        )
    return out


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
def _engram_stream_gate(
    h_row,
    k_row,
    qw_row,
    kw_row,
    eps,
    dim: tl.constexpr,
    block_d: tl.constexpr,
):
    d = tl.arange(0, block_d)
    acc_hh = tl.zeros((block_d,), dtype=tl.float32)
    acc_kk = tl.zeros((block_d,), dtype=tl.float32)
    acc_hwk = tl.zeros((block_d,), dtype=tl.float32)
    for tile_start in range(0, dim, block_d):
        offs = tile_start + d
        in_bounds = offs < dim
        h = tl.load(h_row + offs, mask=in_bounds, other=0.0).to(tl.float32)
        key = tl.load(
            k_row + offs,
            mask=in_bounds,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        qw = tl.load(qw_row + offs, mask=in_bounds, other=0.0).to(tl.float32)
        kw = tl.load(kw_row + offs, mask=in_bounds, other=0.0).to(tl.float32)
        weight = qw * kw
        acc_hh += h * h
        acc_kk += key * key
        acc_hwk += h * weight * key
    rstd = tl.rsqrt(tl.sum(acc_hh, axis=0) / dim + eps) * tl.rsqrt(
        tl.sum(acc_kk, axis=0) / dim + eps
    )
    dot = tl.sum(acc_hwk, axis=0) * rstd * (dim**-0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    signed = tl.where(dot.to(tl.int32, bitcast=True) < 0, -magnitude, magnitude)
    return tl.sigmoid(signed)


@triton.jit(
    do_not_specialize=["eps"],
    do_not_specialize_on_alignment=["mask_ptr"],
)
def _normalized_dot_gate_kernel(
    h_ptr,
    kv_ptr,
    qw_ptr,
    kw_ptr,
    mask_ptr,
    o_ptr,
    eps,
    dim: tl.constexpr,
    hc: tl.constexpr,
    block_d: tl.constexpr,
    in_place: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    row = pid // hc
    stream = pid % hc
    h_row = h_ptr + pid * dim
    o_row = o_ptr + pid * dim
    d = tl.arange(0, block_d)
    if tl.load(mask_ptr + row) == 0:
        if not in_place:
            for tile_start in range(0, dim, block_d):
                offs = tile_start + d
                in_bounds = offs < dim
                h_bf16 = tl.load(h_row + offs, mask=in_bounds)
                tl.store(
                    o_row + offs,
                    h_bf16,
                    mask=in_bounds,
                    eviction_policy="evict_first",
                )
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return

    kv_base = kv_ptr + (row * (hc + 1)) * dim
    gate = _engram_stream_gate(
        h_row,
        kv_base + stream * dim,
        qw_ptr + stream * dim,
        kw_ptr + stream * dim,
        eps,
        dim,
        block_d,
    )
    v_base = kv_base + hc * dim
    for tile_start in range(0, dim, block_d):
        offs = tile_start + d
        in_bounds = offs < dim
        h_val = tl.load(h_row + offs, mask=in_bounds, other=0.0).to(tl.float32)
        if hc == 1:
            val = tl.load(
                v_base + offs,
                mask=in_bounds,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        else:
            # Consecutive programs share one token's value vector in L2.
            val = tl.load(v_base + offs, mask=in_bounds, other=0.0).to(tl.float32)
        tl.store(
            o_row + offs,
            (h_val + gate * val).to(o_ptr.dtype.element_ty),
            mask=in_bounds,
            eviction_policy="evict_first",
        )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "residual",
    "normalized_dot_gate",
    name="triton_normalized_dot_gate",
    solution="triton",
    signatures=[format_signature(residual=dense_tensor_format(torch.bfloat16))],
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd", "ascend"})),
    priority=Priority.PORTABLE,
)
def normalized_dot_gate(
    residual, key_value, query_weight, key_weight, mask, eps, *, out=None
):
    """Apply a normalized, signed-square-root dot-product gate in two passes.

    Args:
        residual: Contiguous BF16 residual streams ``[..., C, H]``.
        key_value: Contiguous BF16 ``[..., (C + 1) * H]`` keys and value.
        query_weight: Contiguous BF16 query weights ``[C, H]``.
        key_weight: Contiguous BF16 key weights ``[C, H]``.
        mask: Contiguous boolean ``[...]`` participation mask.
        eps: Positive RMSNorm epsilon.
        out: Optional contiguous BF16 destination matching ``residual``; may
            alias ``residual`` to update in place.

    Returns:
        Contiguous BF16 tensor ``[..., C, H]`` (``out`` when provided).
    """
    hc, dim = residual.shape[-2:]
    tokens = residual.numel() // (hc * dim)
    if out is None:
        out = torch.empty_like(residual)
    if tokens:
        block_d = min(1024, max(32, triton.next_power_of_2(dim)))
        num_warps = 8 if block_d >= 512 else 4
        in_place = out.data_ptr() == residual.data_ptr()
        enable_pdl = pdl_enabled()
        launch_kw = {
            "dim": dim,
            "hc": hc,
            "block_d": block_d,
            "in_place": in_place,
            "enable_pdl": enable_pdl,
            "num_warps": num_warps,
            "enable_fp_fusion": False,
            **({"launch_pdl": True} if enable_pdl else {}),
        }
        max_npu_grid = 65535
        if residual.device.type == "npu" and tokens * hc > max_npu_grid:
            raw_chunk = max(1, max_npu_grid // hc)
            # Round down to a multiple of 8 tokens so every BF16 chunk slice
            # keeps 16-byte base alignment for h_ptr, kv_ptr, and o_ptr.
            chunk_tokens = (raw_chunk // 8) * 8 if raw_chunk >= 8 else raw_chunk
            h_flat = residual.view(tokens, hc, dim)
            kv_flat = key_value.view(tokens, (hc + 1) * dim)
            m_flat = mask.view(tokens)
            o_flat = out.view(tokens, hc, dim)
            for start in range(0, tokens, chunk_tokens):
                end = min(start + chunk_tokens, tokens)
                kernel_launcher(_normalized_dot_gate_kernel, ((end - start) * hc,))(
                    h_flat[start:end],
                    kv_flat[start:end],
                    query_weight,
                    key_weight,
                    m_flat[start:end],
                    o_flat[start:end],
                    float(eps),
                    **launch_kw,
                )
        else:
            kernel_launcher(_normalized_dot_gate_kernel, (tokens * hc,))(
                residual,
                key_value,
                query_weight,
                key_weight,
                mask,
                out,
                float(eps),
                **launch_kw,
            )
    return out


@triton.jit
def _engram_gate_from_sums(hh, kk, hwk, eps, dim: tl.constexpr):
    rstd = tl.rsqrt(hh / dim + eps) * tl.rsqrt(kk / dim + eps)
    dot = hwk * rstd * (dim**-0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    signed = tl.where(dot.to(tl.int32, bitcast=True) < 0, -magnitude, magnitude)
    return tl.sigmoid(signed)


@triton.jit
def _mhc_post_tile_hc4(
    x_row,
    r_row,
    offs,
    in_bounds,
    dim: tl.constexpr,
    evict: tl.constexpr,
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
    # Match _mhc_post_hc4_triton_kernel's exact FMA order and BF16 rounding.
    xp = tl.load(x_row + offs, mask=in_bounds, other=0.0, eviction_policy=evict).to(
        tl.float32
    )
    a0 = p0 * xp
    a1 = p1 * xp
    a2 = p2 * xp
    a3 = p3 * xp
    r0 = tl.load(r_row + offs, mask=in_bounds, other=0.0, eviction_policy=evict).to(
        tl.float32
    )
    a0 = tl.fma(c00, r0, a0)
    a1 = tl.fma(c01, r0, a1)
    a2 = tl.fma(c02, r0, a2)
    a3 = tl.fma(c03, r0, a3)
    r1 = tl.load(
        r_row + dim + offs, mask=in_bounds, other=0.0, eviction_policy=evict
    ).to(tl.float32)
    a0 = tl.fma(c10, r1, a0)
    a1 = tl.fma(c11, r1, a1)
    a2 = tl.fma(c12, r1, a2)
    a3 = tl.fma(c13, r1, a3)
    r2 = tl.load(
        r_row + 2 * dim + offs, mask=in_bounds, other=0.0, eviction_policy=evict
    ).to(tl.float32)
    a0 = tl.fma(c20, r2, a0)
    a1 = tl.fma(c21, r2, a1)
    a2 = tl.fma(c22, r2, a2)
    a3 = tl.fma(c23, r2, a3)
    r3 = tl.load(
        r_row + 3 * dim + offs, mask=in_bounds, other=0.0, eviction_policy=evict
    ).to(tl.float32)
    a0 = tl.fma(c30, r3, a0)
    a1 = tl.fma(c31, r3, a1)
    a2 = tl.fma(c32, r3, a2)
    a3 = tl.fma(c33, r3, a3)
    return (
        a0.to(tl.bfloat16),
        a1.to(tl.bfloat16),
        a2.to(tl.bfloat16),
        a3.to(tl.bfloat16),
    )


@triton.jit
def _load_mhc_post_coeffs_hc4(post_ptr, comb_ptr, row):
    post_base = row * 4
    p0 = tl.load(post_ptr + post_base).to(tl.float32)
    p1 = tl.load(post_ptr + post_base + 1).to(tl.float32)
    p2 = tl.load(post_ptr + post_base + 2).to(tl.float32)
    p3 = tl.load(post_ptr + post_base + 3).to(tl.float32)
    comb_base = row * 16
    c00 = tl.load(comb_ptr + comb_base).to(tl.float32)
    c01 = tl.load(comb_ptr + comb_base + 1).to(tl.float32)
    c02 = tl.load(comb_ptr + comb_base + 2).to(tl.float32)
    c03 = tl.load(comb_ptr + comb_base + 3).to(tl.float32)
    c10 = tl.load(comb_ptr + comb_base + 4).to(tl.float32)
    c11 = tl.load(comb_ptr + comb_base + 5).to(tl.float32)
    c12 = tl.load(comb_ptr + comb_base + 6).to(tl.float32)
    c13 = tl.load(comb_ptr + comb_base + 7).to(tl.float32)
    c20 = tl.load(comb_ptr + comb_base + 8).to(tl.float32)
    c21 = tl.load(comb_ptr + comb_base + 9).to(tl.float32)
    c22 = tl.load(comb_ptr + comb_base + 10).to(tl.float32)
    c23 = tl.load(comb_ptr + comb_base + 11).to(tl.float32)
    c30 = tl.load(comb_ptr + comb_base + 12).to(tl.float32)
    c31 = tl.load(comb_ptr + comb_base + 13).to(tl.float32)
    c32 = tl.load(comb_ptr + comb_base + 14).to(tl.float32)
    c33 = tl.load(comb_ptr + comb_base + 15).to(tl.float32)
    return (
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


@triton.jit
def _engram_stream_tile_sums(h_bf, kv_stream, qw_stream, kw_stream, offs, in_bounds):
    h = h_bf.to(tl.float32)
    k = tl.load(
        kv_stream + offs, mask=in_bounds, other=0.0, eviction_policy="evict_first"
    ).to(tl.float32)
    w = tl.load(qw_stream + offs, mask=in_bounds, other=0.0).to(tl.float32) * tl.load(
        kw_stream + offs, mask=in_bounds, other=0.0
    ).to(tl.float32)
    return (
        tl.sum(h * h, axis=0),
        tl.sum(k * k, axis=0),
        tl.sum(h * w * k, axis=0),
    )


@triton.jit
def _store_hc4_tile(o_row, offs, in_bounds, dim: tl.constexpr, h0, h1, h2, h3):
    tl.store(o_row + offs, h0, mask=in_bounds, eviction_policy="evict_first")
    tl.store(o_row + dim + offs, h1, mask=in_bounds, eviction_policy="evict_first")
    tl.store(o_row + 2 * dim + offs, h2, mask=in_bounds, eviction_policy="evict_first")
    tl.store(o_row + 3 * dim + offs, h3, mask=in_bounds, eviction_policy="evict_first")


@triton.jit
def _mhc_post_engram_passthrough_hc4(
    x_row,
    r_row,
    o_row,
    dim: tl.constexpr,
    block_d: tl.constexpr,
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
    d = tl.arange(0, block_d)
    for tile_start in range(0, dim, block_d):
        offs = tile_start + d
        in_bounds = offs < dim
        h0, h1, h2, h3 = _mhc_post_tile_hc4(
            x_row,
            r_row,
            offs,
            in_bounds,
            dim,
            "evict_first",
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
        _store_hc4_tile(o_row, offs, in_bounds, dim, h0, h1, h2, h3)


@triton.jit
def _mhc_post_engram_active_hc4(
    x_row,
    r_row,
    kv_row,
    qw_ptr,
    kw_ptr,
    o_row,
    eps,
    dim: tl.constexpr,
    block_d: tl.constexpr,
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
    d = tl.arange(0, block_d)
    acc_hh0 = 0.0
    acc_kk0 = 0.0
    acc_hwk0 = 0.0
    acc_hh1 = 0.0
    acc_kk1 = 0.0
    acc_hwk1 = 0.0
    acc_hh2 = 0.0
    acc_kk2 = 0.0
    acc_hwk2 = 0.0
    acc_hh3 = 0.0
    acc_kk3 = 0.0
    acc_hwk3 = 0.0

    # Pass 1: form post-mapped streams on the fly with scalar gate accumulators
    # so 1024-wide tiles keep 128-bit vector loads and L1 residency.
    for tile_start in range(0, dim, block_d):
        offs = tile_start + d
        in_bounds = offs < dim
        h0, h1, h2, h3 = _mhc_post_tile_hc4(
            x_row,
            r_row,
            offs,
            in_bounds,
            dim,
            "evict_last",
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
        hh0, kk0, hwk0 = _engram_stream_tile_sums(
            h0, kv_row, qw_ptr, kw_ptr, offs, in_bounds
        )
        hh1, kk1, hwk1 = _engram_stream_tile_sums(
            h1, kv_row + dim, qw_ptr + dim, kw_ptr + dim, offs, in_bounds
        )
        hh2, kk2, hwk2 = _engram_stream_tile_sums(
            h2, kv_row + 2 * dim, qw_ptr + 2 * dim, kw_ptr + 2 * dim, offs, in_bounds
        )
        hh3, kk3, hwk3 = _engram_stream_tile_sums(
            h3, kv_row + 3 * dim, qw_ptr + 3 * dim, kw_ptr + 3 * dim, offs, in_bounds
        )
        acc_hh0 += hh0
        acc_kk0 += kk0
        acc_hwk0 += hwk0
        acc_hh1 += hh1
        acc_kk1 += kk1
        acc_hwk1 += hwk1
        acc_hh2 += hh2
        acc_kk2 += kk2
        acc_hwk2 += hwk2
        acc_hh3 += hh3
        acc_kk3 += kk3
        acc_hwk3 += hwk3

    g0 = _engram_gate_from_sums(acc_hh0, acc_kk0, acc_hwk0, eps, dim)
    g1 = _engram_gate_from_sums(acc_hh1, acc_kk1, acc_hwk1, eps, dim)
    g2 = _engram_gate_from_sums(acc_hh2, acc_kk2, acc_hwk2, eps, dim)
    g3 = _engram_gate_from_sums(acc_hh3, acc_kk3, acc_hwk3, eps, dim)

    # Pass 2: re-read L1-resident x_row and r_row, apply gated value once.
    v_row = kv_row + 4 * dim
    out_ty = o_row.dtype.element_ty
    for tile_start in range(0, dim, block_d):
        offs = tile_start + d
        in_bounds = offs < dim
        h0, h1, h2, h3 = _mhc_post_tile_hc4(
            x_row,
            r_row,
            offs,
            in_bounds,
            dim,
            "evict_first",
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
        val = tl.load(
            v_row + offs, mask=in_bounds, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        _store_hc4_tile(
            o_row,
            offs,
            in_bounds,
            dim,
            (h0.to(tl.float32) + g0 * val).to(out_ty),
            (h1.to(tl.float32) + g1 * val).to(out_ty),
            (h2.to(tl.float32) + g2 * val).to(out_ty),
            (h3.to(tl.float32) + g3 * val).to(out_ty),
        )


@triton.jit(
    do_not_specialize=["eps"],
    do_not_specialize_on_alignment=["mask_ptr"],
)
def _mhc_post_normalized_dot_gate_hc4_kernel(
    x_ptr,
    r_ptr,
    post_ptr,
    comb_ptr,
    kv_ptr,
    qw_ptr,
    kw_ptr,
    mask_ptr,
    o_ptr,
    eps,
    dim: tl.constexpr,
    block_d: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * dim
    r_row = r_ptr + (row * 4) * dim
    o_row = o_ptr + (row * 4) * dim
    (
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
    ) = _load_mhc_post_coeffs_hc4(post_ptr, comb_ptr, row)

    if tl.load(mask_ptr + row) == 0:
        _mhc_post_engram_passthrough_hc4(
            x_row,
            r_row,
            o_row,
            dim,
            block_d,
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
    else:
        _mhc_post_engram_active_hc4(
            x_row,
            r_row,
            kv_ptr + (row * 5) * dim,
            qw_ptr,
            kw_ptr,
            o_row,
            eps,
            dim,
            block_d,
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
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@cache
def _mhc_post_engram_split_max_tokens(device: torch.device) -> int:
    """Return the token-count ceiling for 2-stage Engram mHC-post dispatch.

    Scales with the device's SM count (3x SMs, e.g. 456 on 152-SM GPUs) so
    low-M decode raises occupancy across chunks while larger batches stay on
    the single-CTA kernel once token parallelism saturates the SMs.

    Args:
        device: Target CUDA or ROCm device.

    Returns:
        Exclusive upper bound on token count for 2-stage dispatch.
    """
    return 3 * torch.cuda.get_device_properties(device).multi_processor_count


@triton.jit(
    do_not_specialize_on_alignment=["mask_ptr"],
)
def _mhc_post_engram_stage1_hc4_kernel(
    x_ptr,
    r_ptr,
    post_ptr,
    comb_ptr,
    kv_ptr,
    qw_ptr,
    kw_ptr,
    mask_ptr,
    partials_ptr,
    dim: tl.constexpr,
    block_d: tl.constexpr,
    chunks: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    row = pid // chunks
    chunk = (pid % chunks).to(tl.int32)
    if tl.load(mask_ptr + row) == 0:
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs = chunk * block_d + tl.arange(0, block_d)
    in_bounds = offs < dim
    x_row = x_ptr + row * dim
    r_row = r_ptr + (row * 4) * dim
    kv_row = kv_ptr + (row * 5) * dim
    (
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
    ) = _load_mhc_post_coeffs_hc4(post_ptr, comb_ptr, row)

    h0, h1, h2, h3 = _mhc_post_tile_hc4(
        x_row,
        r_row,
        offs,
        in_bounds,
        dim,
        "evict_last",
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
    hh0, kk0, hwk0 = _engram_stream_tile_sums(
        h0, kv_row, qw_ptr, kw_ptr, offs, in_bounds
    )
    hh1, kk1, hwk1 = _engram_stream_tile_sums(
        h1, kv_row + dim, qw_ptr + dim, kw_ptr + dim, offs, in_bounds
    )
    hh2, kk2, hwk2 = _engram_stream_tile_sums(
        h2, kv_row + 2 * dim, qw_ptr + 2 * dim, kw_ptr + 2 * dim, offs, in_bounds
    )
    hh3, kk3, hwk3 = _engram_stream_tile_sums(
        h3, kv_row + 3 * dim, qw_ptr + 3 * dim, kw_ptr + 3 * dim, offs, in_bounds
    )
    p_base = partials_ptr + (row * chunks + chunk.to(tl.int64)) * 12
    tl.store(p_base, hh0)
    tl.store(p_base + 1, kk0)
    tl.store(p_base + 2, hwk0)
    tl.store(p_base + 3, hh1)
    tl.store(p_base + 4, kk1)
    tl.store(p_base + 5, hwk1)
    tl.store(p_base + 6, hh2)
    tl.store(p_base + 7, kk2)
    tl.store(p_base + 8, hwk2)
    tl.store(p_base + 9, hh3)
    tl.store(p_base + 10, kk3)
    tl.store(p_base + 11, hwk3)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["eps"],
    do_not_specialize_on_alignment=["mask_ptr"],
)
def _mhc_post_engram_stage2_hc4_kernel(
    x_ptr,
    r_ptr,
    post_ptr,
    comb_ptr,
    kv_ptr,
    mask_ptr,
    partials_ptr,
    o_ptr,
    eps,
    dim: tl.constexpr,
    block_d: tl.constexpr,
    chunks: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    row = pid // chunks
    chunk = (pid % chunks).to(tl.int32)
    offs = chunk * block_d + tl.arange(0, block_d)
    in_bounds = offs < dim
    x_row = x_ptr + row * dim
    r_row = r_ptr + (row * 4) * dim
    o_row = o_ptr + (row * 4) * dim
    (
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
    ) = _load_mhc_post_coeffs_hc4(post_ptr, comb_ptr, row)

    h0, h1, h2, h3 = _mhc_post_tile_hc4(
        x_row,
        r_row,
        offs,
        in_bounds,
        dim,
        "evict_first",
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
    if tl.load(mask_ptr + row) == 0:
        _store_hc4_tile(o_row, offs, in_bounds, dim, h0, h1, h2, h3)
    else:
        # Accumulate chunk partials in exact 0..chunks-1 order to match the
        # single-CTA kernel's FP32 reduction bit-for-bit.
        p_row = partials_ptr + (row * chunks) * 12
        acc_hh0 = 0.0
        acc_kk0 = 0.0
        acc_hwk0 = 0.0
        acc_hh1 = 0.0
        acc_kk1 = 0.0
        acc_hwk1 = 0.0
        acc_hh2 = 0.0
        acc_kk2 = 0.0
        acc_hwk2 = 0.0
        acc_hh3 = 0.0
        acc_kk3 = 0.0
        acc_hwk3 = 0.0
        for c in tl.static_range(0, chunks):
            base = p_row + c * 12
            acc_hh0 += tl.load(base)
            acc_kk0 += tl.load(base + 1)
            acc_hwk0 += tl.load(base + 2)
            acc_hh1 += tl.load(base + 3)
            acc_kk1 += tl.load(base + 4)
            acc_hwk1 += tl.load(base + 5)
            acc_hh2 += tl.load(base + 6)
            acc_kk2 += tl.load(base + 7)
            acc_hwk2 += tl.load(base + 8)
            acc_hh3 += tl.load(base + 9)
            acc_kk3 += tl.load(base + 10)
            acc_hwk3 += tl.load(base + 11)
        g0 = _engram_gate_from_sums(acc_hh0, acc_kk0, acc_hwk0, eps, dim)
        g1 = _engram_gate_from_sums(acc_hh1, acc_kk1, acc_hwk1, eps, dim)
        g2 = _engram_gate_from_sums(acc_hh2, acc_kk2, acc_hwk2, eps, dim)
        g3 = _engram_gate_from_sums(acc_hh3, acc_kk3, acc_hwk3, eps, dim)
        v_row = kv_ptr + (row * 5 + 4) * dim
        val = tl.load(
            v_row + offs, mask=in_bounds, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        out_ty = o_row.dtype.element_ty
        _store_hc4_tile(
            o_row,
            offs,
            in_bounds,
            dim,
            (h0.to(tl.float32) + g0 * val).to(out_ty),
            (h1.to(tl.float32) + g1 * val).to(out_ty),
            (h2.to(tl.float32) + g2 * val).to(out_ty),
            (h3.to(tl.float32) + g3 * val).to(out_ty),
        )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "residual",
    "mhc_post_normalized_dot_gate",
    name="triton_mhc_post_normalized_dot_gate",
    solution="triton",
    signatures=[format_signature(residual=dense_tensor_format(torch.bfloat16))],
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    traits={"hc_mult": frozenset({4})},
    priority=Priority.PORTABLE,
)
def triton_mhc_post_normalized_dot_gate(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    key_value: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse hc=4 mHC post-mapping with Engram normalized dot-product gating.

    Avoids materializing the intermediate post-mapped residual streams in HBM
    by computing them in registers across two tiled passes. Below ``3 * SMs``
    tokens on multi-chunk hidden widths, dispatches a PDL-chained 2-stage pair
    across ``(tokens * chunks,)`` to raise SM occupancy while summing chunk
    partials in exact ``0..chunks-1`` order for bit-exact parity with the
    single-CTA kernel.

    Args:
        hidden_states: Contiguous BF16 previous sublayer output ``[..., H]``.
        residual: Contiguous BF16 previous residual streams ``[..., 4, H]``.
        post: Contiguous FP32 post mix ``[..., 4]`` or ``[..., 4, 1]``.
        comb: Contiguous FP32 combine mix ``[..., 4, 4]``.
        key_value: Contiguous BF16 ``[..., 5 * H]`` keys and value.
        query_weight: Contiguous BF16 query weights ``[4, H]``.
        key_weight: Contiguous BF16 key weights ``[4, H]``.
        mask: Contiguous boolean ``[...]`` participation mask.
        eps: Positive RMSNorm epsilon.

    Returns:
        Contiguous BF16 updated residual streams ``[..., 4, H]``.
    """
    dim = residual.shape[-1]
    tokens = residual.numel() // (4 * dim)
    out = torch.empty_like(residual)
    if tokens:
        block_d = min(1024, max(32, triton.next_power_of_2(dim)))
        chunks = triton.cdiv(dim, block_d)
        num_warps = 2 if block_d >= 256 else 4
        enable_pdl = pdl_enabled()
        common_kw = {
            "dim": dim,
            "block_d": block_d,
            "enable_pdl": enable_pdl,
            "num_warps": num_warps,
            "num_stages": 2,
            "enable_fp_fusion": False,
            **({"launch_pdl": True} if enable_pdl else {}),
        }
        x_view = hidden_states.view(tokens, dim)
        r_view = residual.view(tokens, 4, dim)
        post_view = post.view(tokens, 4)
        comb_view = comb.view(tokens, 4, 4)
        kv_view = key_value.view(tokens, 5 * dim)
        mask_view = mask.view(tokens)
        out_view = out.view(tokens, 4, dim)
        eps_f = float(eps)
        single_args = (
            x_view,
            r_view,
            post_view,
            comb_view,
            kv_view,
            query_weight,
            key_weight,
            mask_view,
            out_view,
            eps_f,
        )

        def stage1_args(partials_buf: torch.Tensor):
            return (
                x_view,
                r_view,
                post_view,
                comb_view,
                kv_view,
                query_weight,
                key_weight,
                mask_view,
                partials_buf,
            )

        def stage2_args(partials_buf: torch.Tensor):
            return (
                x_view,
                r_view,
                post_view,
                comb_view,
                kv_view,
                mask_view,
                partials_buf,
                out_view,
                eps_f,
            )

        split_max = _mhc_post_engram_split_max_tokens(residual.device)
        use_split = tokens < split_max and chunks > 1
        if use_split:
            if is_warming_up():
                compile_registered_variants(
                    _mhc_post_normalized_dot_gate_hc4_kernel,
                    *single_args,
                    **common_kw,
                )
            partials = torch.empty(
                (tokens, chunks, 12), dtype=torch.float32, device=residual.device
            )
            grid = (tokens * chunks,)
            kernel_launcher(_mhc_post_engram_stage1_hc4_kernel, grid)(
                *stage1_args(partials),
                chunks=chunks,
                **common_kw,
            )
            kernel_launcher(_mhc_post_engram_stage2_hc4_kernel, grid)(
                *stage2_args(partials),
                chunks=chunks,
                **common_kw,
            )
        else:
            if chunks > 1 and is_warming_up():
                warm_partials = torch.empty(
                    (1, chunks, 12), dtype=torch.float32, device=residual.device
                )
                compile_registered_variants(
                    _mhc_post_engram_stage1_hc4_kernel,
                    *stage1_args(warm_partials),
                    chunks=chunks,
                    **common_kw,
                )
                compile_registered_variants(
                    _mhc_post_engram_stage2_hc4_kernel,
                    *stage2_args(warm_partials),
                    chunks=chunks,
                    **common_kw,
                )
            kernel_launcher(_mhc_post_normalized_dot_gate_hc4_kernel, (tokens,))(
                *single_args,
                **common_kw,
            )
    return out


# Preserve the fast single-split specialization; all other counts share a key.
register_triton_warmup(_mhc_pre_mix_hc4_kernel, variants=({"n_splits": (1, 2)},))
register_triton_warmup(
    _normalized_dot_gate_kernel, variants=({"in_place": (False, True)},)
)
for _mhc_engram_kernel in (
    _mhc_post_normalized_dot_gate_hc4_kernel,
    _mhc_post_engram_stage1_hc4_kernel,
    _mhc_post_engram_stage2_hc4_kernel,
):
    register_triton_warmup(_mhc_engram_kernel, variants=({},))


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
