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
#
from __future__ import annotations

import math

import torch as _torch
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.ops.activation.triton import moe_finalize_deferred
from tokenspeed_kernel.ops.layernorm import gated_residual_combine_norm
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.ops.residual._cute_dsl.gated_prefill import (
    gated_residual_prefill_packed_rows,
    try_gated_residual_prefill,
)
from tokenspeed_kernel.ops.residual._cute_dsl.mhc import (
    prepare_mhc_decode_ffn,
    prepare_mhc_decode_weight,
    try_mhc_decode_boundary,
    try_mhc_decode_boundary_quantize_fp8,
)
from tokenspeed_kernel.platform import Platform
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

# ===-----------------------------------------------------------------------===#
# Kimi K3 Attention Residual
# ===-----------------------------------------------------------------------===#

# The Blackwell launcher instantiates aligned hidden sizes in [4096, 8192].
# Its block-residual source stride is passed to CUDA as a signed 32-bit int.
# AMD Gluon currently specializes Kimi K3's H=7168; the gfx1250 kernel also
# requires the fused output norm, which its traits declare.
_MAX_BLACKWELL_TOKENS = ((1 << 31) - 1) // 7168
_MAX_AMD_GLUON_TOKENS = 65536
_MAX_N = 12


def select_attn_res_fwd_kernel(
    layer_residual,
    block_residual,
    res_weight,
    rms_weight,
    *,
    out_norm_weight,
    output_eps,
    eps,
    delta,
    num_valid_blocks,
    block_write_idx,
):
    """Select the kernel :func:`attn_res_fwd` runs for these inputs.

    Arguments match :func:`attn_res_fwd`, with ``output_eps`` the resolved
    output RMSNorm epsilon.

    Returns:
        ``(kernel, valid_blocks)``: the selected kernel and the number of
        snapshots it mixes.
    """
    tokens, hidden_size = layer_residual.shape
    valid_blocks = (
        block_residual.shape[0] if num_valid_blocks is None else int(num_valid_blocks)
    )
    if not 0 <= valid_blocks <= block_residual.shape[0]:
        raise ValueError("num_valid_blocks is outside block_residual")
    if block_write_idx != -1 and (
        block_write_idx != valid_blocks or block_write_idx >= block_residual.shape[0]
    ):
        raise ValueError("block_write_idx must append within block_residual")
    num_sources = valid_blocks + 1
    input_tensors = [
        layer_residual,
        block_residual,
        res_weight,
        rms_weight,
    ]
    if out_norm_weight is not None:
        input_tensors.append(out_norm_weight)
    if delta is not None:
        input_tensors.append(delta)
    inputs_on_same_gpu = layer_residual.is_cuda and all(
        tensor.is_cuda and tensor.device == layer_residual.device
        for tensor in input_tensors
    )
    hidden_dimension_contiguous = (
        layer_residual.stride(-1) == 1
        and block_residual.ndim == 3
        and block_residual.stride(-1) == 1
        and res_weight.stride(-1) == 1
        and rms_weight.stride(-1) == 1
        and (out_norm_weight is None or out_norm_weight.stride(-1) == 1)
    )
    delta_compatible = delta is None or (
        delta.shape == layer_residual.shape
        and delta.dtype == layer_residual.dtype
        and delta.device == layer_residual.device
        and delta.stride(-1) == 1
    )
    platform = Platform.get()
    if platform.is_cdna4 or platform.is_cdna5:
        eligible = hidden_size == 7168 and 1 <= tokens <= _MAX_AMD_GLUON_TOKENS
    else:
        eligible = (
            4096 <= hidden_size <= 8192
            and hidden_size % 1024 == 0
            and 1 <= tokens <= _MAX_BLACKWELL_TOKENS
        )
    eligible = eligible and 1 <= num_sources <= _MAX_N
    signature = format_signature(
        layer_residual=dense_tensor_format(layer_residual.dtype),
        block_residual=dense_tensor_format(block_residual.dtype),
    )
    kernel = select_kernel(
        "residual",
        "attn_res_fwd",
        signature,
        traits={
            "fused_output_norm": out_norm_weight is not None,
            "has_delta": delta is not None,
            "hidden_dimension_contiguous": hidden_dimension_contiguous,
            "inputs_on_same_gpu": inputs_on_same_gpu,
            "large_prefill": tokens > 32,
            "hidden_size": hidden_size,
            "delta_compatible": delta_compatible,
            "partial_block_storage": valid_blocks != block_residual.shape[0],
            "separate_output_eps": out_norm_weight is not None and output_eps != eps,
            "writes_block": block_write_idx >= 0,
        },
        solution=None if eligible else "torch",
    )
    return kernel, valid_blocks


def attn_res_fwd(
    layer_residual,
    block_residual,
    res_weight,
    rms_weight,
    eps=1e-6,
    out_norm_weight=None,
    out_norm_eps=None,
    *,
    delta=None,
    num_valid_blocks=None,
    block_write_idx=-1,
):
    """Fused Attention-Residual forward.

    Candidates are ``block_residual[0..K-1]`` followed by ``layer_residual``
    (N = K + 1). Computes ``softmax_n(<RMSNorm(v_n), rms_weight * res_weight>)``
    over candidates, then the weighted sum of the raw candidates.

    Args:
        layer_residual: bf16 ``[T, H]`` current residual stream.
        block_residual: bf16 ``[K, T, H]`` periodic-snapshot storage.
        res_weight: bf16 ``[H]`` scorer projection weight.
        rms_weight: bf16 ``[H]`` RMSNorm weight.
        eps: RMSNorm epsilon.
        out_norm_weight: optional bf16 ``[H]``; when given, the following
            RMSNorm is fused into the epilogue and the return value is the
            normed mix.
        out_norm_eps: Optional output RMSNorm epsilon. Defaults to ``eps``.
        delta: Optional bf16 ``[T, H]`` update added to ``layer_residual``.
            The BF16-rounded sum is written back to ``layer_residual`` before
            it participates in the AttnRes mix.
        num_valid_blocks: Number of leading snapshots to include. Defaults to
            all rows in ``block_residual``.
        block_write_idx: Optional snapshot row receiving the updated layer
            residual. It must immediately follow the valid snapshots.

    Returns:
        bf16 ``[T, H]`` mixed residual (normed when ``out_norm_weight`` given).
    """
    output_eps = (
        eps if out_norm_weight is None or out_norm_eps is None else out_norm_eps
    )
    kernel, valid_blocks = select_attn_res_fwd_kernel(
        layer_residual,
        block_residual,
        res_weight,
        rms_weight,
        out_norm_weight=out_norm_weight,
        output_eps=output_eps,
        eps=eps,
        delta=delta,
        num_valid_blocks=num_valid_blocks,
        block_write_idx=block_write_idx,
    )
    return kernel(
        layer_residual=layer_residual,
        block_residual=block_residual,
        res_weight=res_weight,
        rms_weight=rms_weight,
        eps=eps,
        out_norm_weight=out_norm_weight,
        out_norm_eps=output_eps,
        delta=delta,
        num_valid_blocks=valid_blocks,
        block_write_idx=block_write_idx,
    )


def attn_res_fwd_available(
    layer_residual,
    block_residual,
    res_weight,
    rms_weight,
    eps=1e-6,
    out_norm_weight=None,
    out_norm_eps=None,
    *,
    delta=None,
    num_valid_blocks=None,
    block_write_idx=-1,
):
    """Return whether a specialized kernel supports the exact AttnRes call.

    Args:
        layer_residual: Current residual stream shaped ``[tokens, hidden_size]``.
        block_residual: Periodic snapshots shaped ``[blocks, tokens, hidden_size]``.
        res_weight: AttnRes projection weight shaped ``[hidden_size]``.
        rms_weight: AttnRes RMSNorm weight shaped ``[hidden_size]``.
        eps: AttnRes RMSNorm epsilon.
        out_norm_weight: Optional following RMSNorm weight.
        out_norm_eps: Optional following RMSNorm epsilon. Defaults to ``eps``.
        delta: Optional update added in place to ``layer_residual``.
        num_valid_blocks: Number of leading snapshots included in the mix.
        block_write_idx: Optional row receiving the updated residual; it must
            immediately follow the valid snapshots.

    Returns:
        ``True`` when registry dispatch can run a specialized implementation.
    """
    output_eps = (
        eps if out_norm_weight is None or out_norm_eps is None else out_norm_eps
    )
    try:
        kernel, _ = select_attn_res_fwd_kernel(
            layer_residual,
            block_residual,
            res_weight,
            rms_weight,
            out_norm_weight=out_norm_weight,
            output_eps=output_eps,
            eps=eps,
            delta=delta,
            num_valid_blocks=num_valid_blocks,
            block_write_idx=block_write_idx,
        )
    except (NoKernelFoundError, ValueError):
        return False
    from tokenspeed_kernel.ops.residual.torch import torch_attn_res_fwd

    return kernel.impl is not torch_attn_res_fwd


# ===-----------------------------------------------------------------------===#
# Qwen4 Gated Hyperconnection
# ===-----------------------------------------------------------------------===#


def _flatten_rows(value: _torch.Tensor, width: int, name: str) -> _torch.Tensor:
    if value.ndim < 1 or value.shape[-1] != width:
        raise ValueError(
            f"{name} must have last dimension {width}, got {tuple(value.shape)}"
        )
    return value.reshape(-1, width)


def _same_tensor_contract(
    reference: _torch.Tensor, value: _torch.Tensor, name: str
) -> None:
    if value.dtype != reference.dtype:
        raise ValueError(
            f"{name} dtype must match the input ({reference.dtype}), got {value.dtype}"
        )
    if value.device != reference.device:
        raise ValueError(
            f"{name} device must match the input ({reference.device}), got {value.device}"
        )


def pad_gated_residual_projection_weight(
    projection_weight: _torch.Tensor,
    *,
    projection_rows: int,
) -> _torch.Tensor:
    """Prepare the down/inject weight once during model loading.

    Args:
        projection_weight: Down/inject weight shaped
            ``[stored_rows, hc_count * hidden_size]``, with or without padding.
        projection_rows: Number of logical down/inject rows before padding.

    Returns:
        BF16/FP16 storage aligned to a 16-byte GEMM output width, with newly
        appended rows zeroed. Other dtypes use the original logical extent.
        Weights already at the desired extent are returned unchanged. Pass
        the same ``projection_rows`` to :func:`gated_residual_mix`.
    """
    if (
        projection_weight.ndim != 2
        or not 0 < projection_rows <= projection_weight.shape[0]
    ):
        raise ValueError(
            "projection_rows must fit the two-dimensional projection weight"
        )
    alignment = 8 if projection_weight.dtype in (_torch.bfloat16, _torch.float16) else 1
    padded_rows = (projection_rows + alignment - 1) // alignment * alignment
    if padded_rows == projection_weight.shape[0]:
        return projection_weight
    if padded_rows == projection_rows:
        return projection_weight[:projection_rows]
    with _torch.no_grad():
        return _torch.nn.functional.pad(
            projection_weight[:projection_rows],
            (0, 0, 0, padded_rows - projection_rows),
        )


def prepare_gated_residual_up_weight(
    weight: _torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
) -> _torch.Tensor | None:
    """Prepare an optional derived Up weight once during model loading.

    Args:
        weight: Canonical ``[hc_count * hidden_size, lowrank]`` Up weight.
        hc_count: Number of residual branches.
        hidden_size: Width of one branch.
        lowrank: Mix gate bottleneck rank.

    Returns:
        A packed tensor for supported prefill kernels, or None. Its owner must
        refresh it whenever ``weight`` changes, preserving storage during graph
        replay. Other kernels continue to consume the canonical weight.
    """
    from tokenspeed_kernel.ops.residual.cute_dsl import prepare_up_mix_weight

    if weight.shape != (hc_count * hidden_size, lowrank):
        raise ValueError(
            "up weight shape must match hc_count * hidden_size and lowrank"
        )
    return prepare_up_mix_weight(weight, hc_count, hidden_size, lowrank)


def select_gated_residual_mix_kernel(
    flat: _torch.Tensor,
    projection_weight: _torch.Tensor,
    up_weight: _torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    *,
    weights_independent: bool,
    override: str | None,
    solution: str | None,
    packed_up_weight: _torch.Tensor | None = None,
):
    """Select the ``gated_residual_mix`` kernel for validated 2-D inputs.

    Args:
        flat: Normalized residual streams shaped ``[rows, hc_count * hidden_size]``.
        projection_weight: Fused down/inject weight (see ``gated_residual_mix``).
        up_weight: Mix-up weight shaped ``[hc_count * hidden_size, lowrank]``.
        packed_up_weight: Optional load-time layout of up_weight for prefill.
        hc_count: Number of residual branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.
        weights_independent: Whether both weights stay unchanged within forward.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        The selected kernel and the selection traits.
    """
    from tokenspeed_kernel.ops.residual.cute_dsl import (
        prefill_up_mix_min_rows,
        supports_up_mix,
        supports_up_mix_shape,
    )
    from tokenspeed_kernel.ops.residual.cute_fused import (
        prefers_fused_hc,
        supports_fused_hc,
        supports_fused_hc_shape,
    )

    rows = int(flat.shape[0])
    grid_supported = supports_fused_hc(flat.device)

    traits = {
        "prefill_up_mix": (
            supports_up_mix(flat.device)
            and supports_up_mix_shape(hc_count, hidden_size, lowrank)
            and rows >= prefill_up_mix_min_rows(hidden_size)
            and packed_up_weight is not None
            and packed_up_weight.data_ptr() % 16 == 0
        ),
        "weights_independent": weights_independent,
        "fused_grid_supported": grid_supported,
        "fused_shape_supported": supports_fused_hc_shape(
            hc_count, hidden_size, lowrank
        ),
        "fused_workload_supported": grid_supported
        and prefers_fused_hc(rows, hc_count, hidden_size, lowrank),
        "fused_tma_aligned": all(
            tensor.data_ptr() % 16 == 0
            for tensor in (flat, projection_weight, up_weight)
        ),
        "num_tokens": rows,
        "hc_count": hc_count,
        "hidden_size": hidden_size,
        "lowrank": lowrank,
        "contiguous": bool(
            flat.is_contiguous()
            and projection_weight.is_contiguous()
            and up_weight.is_contiguous()
        ),
        "deterministic": _torch.are_deterministic_algorithms_enabled(),
    }
    signature = format_signature(
        normalized=dense_tensor_format(flat.dtype),
        projection_weight=dense_tensor_format(projection_weight.dtype),
        up_weight=dense_tensor_format(up_weight.dtype),
    )
    kernel = select_kernel(
        "residual",
        "hyperconnection_mix",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    return kernel, traits


def gated_residual_mix(
    normalized: _torch.Tensor,
    projection_weight: _torch.Tensor,
    up_weight: _torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    *,
    projection_rows: int,
    weights_independent: bool,
    projection_scale: float = 1.0,
    override: str | None = None,
    solution: str | None = None,
    packed_up_weight: _torch.Tensor | None = None,
) -> tuple[_torch.Tensor, _torch.Tensor | None]:
    """Mix normalized hyperconnection branches and optionally form inject logits.

    The first projection is stored as one matrix. Its leading ``lowrank`` rows
    are the mix-down weight and, when present, its next ``hc_count`` rows are
    the block-injection weight. This preserves a single read of the wide input.
    Loading may append padding rows; forward never copies or pads weights.

    Args:
        normalized: Normalized GPU residual streams shaped
            ``[..., hc_count * hidden_size]``.
        projection_weight: Fused down/inject weight shaped
            ``[stored_rows, hc_count * hidden_size]``. ``stored_rows`` is
            ``projection_rows`` or, for BF16/FP16, rounded up to eight rows
            by :func:`pad_gated_residual_projection_weight` during loading.
        up_weight: Mix-up weight shaped
            ``[hc_count * hidden_size, lowrank]``.
        packed_up_weight: Optional output of prepare_gated_residual_up_weight
            for the current up_weight contents. Kernels without packed-weight
            support use up_weight; this does not force an implementation.
        hc_count: Number of residual branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.
        projection_rows: Logical weight rows, either ``lowrank`` without
            injection or ``lowrank + hc_count`` with injection. Storage
            padding does not contribute inject logits.
        weights_independent: Whether both weights are already ready and remain
            unchanged within forward, permitting weight TMA before the activation
            producer completes. Pass False when a preceding PDL kernel may write
            either weight.
        projection_scale: Scale applied to down and inject projection results.
            It is ``1`` when an exact power-of-two scale was folded into the
            checkpoint weight and ``1 / hc_count`` otherwise.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        A pair containing the mixed tensor shaped ``[..., hidden_size]`` and
        optional inject logits shaped ``[..., hc_count]``.
    """
    if hc_count <= 1 or hidden_size <= 0 or lowrank <= 0:
        raise ValueError("hc_count must exceed one and all dimensions must be positive")
    if not math.isfinite(projection_scale) or projection_scale <= 0:
        raise ValueError("projection_scale must be finite and positive")

    wide = hc_count * hidden_size
    flat = _flatten_rows(normalized, wide, "normalized")
    if projection_weight.ndim != 2 or projection_weight.shape[1] != wide:
        raise ValueError(
            "projection_weight must have shape "
            f"[{lowrank} or {lowrank + hc_count}, {wide}], got "
            f"{tuple(projection_weight.shape)}"
        )
    if projection_rows not in (lowrank, lowrank + hc_count):
        raise ValueError(
            f"projection_rows is {projection_rows}; expected {lowrank} "
            f"or {lowrank + hc_count}"
        )
    alignment = 8 if projection_weight.dtype in (_torch.bfloat16, _torch.float16) else 1
    padded_rows = (projection_rows + alignment - 1) // alignment * alignment
    if projection_weight.shape[0] not in (projection_rows, padded_rows):
        raise ValueError(
            f"projection_weight has {projection_weight.shape[0]} stored rows; "
            f"expected {projection_rows} or {padded_rows}"
        )
    if up_weight.shape != (wide, lowrank):
        raise ValueError(
            f"up_weight must have shape {(wide, lowrank)}, got {tuple(up_weight.shape)}"
        )
    _same_tensor_contract(flat, projection_weight, "projection_weight")
    _same_tensor_contract(flat, up_weight, "up_weight")
    if packed_up_weight is not None:
        _same_tensor_contract(flat, packed_up_weight, "packed_up_weight")
        if (
            packed_up_weight.shape != up_weight.shape
            or not packed_up_weight.is_contiguous()
        ):
            raise ValueError(
                "packed_up_weight must have the up weight shape and contiguous storage"
            )
    if not flat.is_cuda:
        raise ValueError("gated_residual_mix requires GPU tensors")

    rows = int(flat.shape[0])
    has_inject = projection_rows != lowrank
    leading_shape = normalized.shape[:-1]
    if rows == 0:
        mixed = normalized.new_empty((*leading_shape, hidden_size))
        inject = (
            normalized.new_empty((*leading_shape, hc_count)) if has_inject else None
        )
        return mixed, inject

    from tokenspeed_kernel.ops.tuning import is_warming_up

    if is_warming_up():
        from tokenspeed_kernel.ops.residual.cute_fused import warmup

        warmup(
            flat,
            projection_weight,
            up_weight,
            hc_count,
            hidden_size,
            lowrank,
            projection_rows=projection_rows,
            projection_scale=projection_scale,
            weights_independent=weights_independent,
            override=override,
            solution=solution,
        )
    kernel, traits = select_gated_residual_mix_kernel(
        flat,
        projection_weight,
        up_weight,
        hc_count,
        hidden_size,
        lowrank,
        weights_independent=weights_independent,
        packed_up_weight=packed_up_weight,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "hyperconnection_mix", kernel.name, flat.dtype, traits
    )
    with kernel_scope(
        "residual",
        "hyperconnection_mix",
        flat.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        mixed, inject = kernel(
            flat,
            projection_weight,
            up_weight,
            hc_count,
            hidden_size,
            lowrank,
            projection_rows,
            projection_scale,
            weights_independent,
            packed_up_weight=packed_up_weight,
        )
    mixed = mixed.reshape(*leading_shape, hidden_size)
    if inject is not None:
        inject = inject.reshape(*leading_shape, hc_count)
    return mixed, inject


def gated_residual_combine(
    block_output: _torch.Tensor,
    residual: _torch.Tensor,
    inject_logits: _torch.Tensor,
    hc_count: int,
    hidden_size: int,
    *,
    override: str | None = None,
    solution: str | None = None,
) -> _torch.Tensor:
    """Gate one sublayer output and inject it into every residual branch.

    Args:
        block_output: GPU sublayer output shaped ``[..., hidden_size]``.
        residual: Hyperconnection stream shaped
            ``[..., hc_count * hidden_size]``.
        inject_logits: Per-branch logits shaped ``[..., hc_count]``.
        hc_count: Number of residual branches.
        hidden_size: Width of one branch.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        Updated residual stream with the same shape as ``residual``.
    """
    wide = hc_count * hidden_size
    block_flat = _flatten_rows(block_output, hidden_size, "block_output")
    residual_flat = _flatten_rows(residual, wide, "residual")
    inject_flat = _flatten_rows(inject_logits, hc_count, "inject_logits")
    rows = int(block_flat.shape[0])
    if residual_flat.shape[0] != rows or inject_flat.shape[0] != rows:
        raise ValueError("block_output, residual, and inject_logits must share rows")
    _same_tensor_contract(block_flat, residual_flat, "residual")
    _same_tensor_contract(block_flat, inject_flat, "inject_logits")
    if not block_flat.is_cuda:
        raise ValueError("gated_residual_combine requires GPU tensors")
    if rows == 0:
        return residual.to(block_output.dtype)

    traits = {
        "num_tokens": rows,
        "hc_count": hc_count,
        "hidden_size": hidden_size,
    }
    signature = format_signature(
        block_output=dense_tensor_format(block_flat.dtype),
        residual=dense_tensor_format(residual_flat.dtype),
        inject_logits=dense_tensor_format(inject_flat.dtype),
    )
    kernel = select_kernel(
        "residual",
        "hyperconnection_combine",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "hyperconnection_combine", kernel.name, block_flat.dtype, traits
    )
    with kernel_scope(
        "residual",
        "hyperconnection_combine",
        block_flat.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        result = kernel(
            block_flat,
            residual_flat,
            inject_flat,
            hc_count,
            hidden_size,
        )
    return result.reshape(residual.shape)


def gated_residual_finalize_combine_norm(
    moe_output: DeferredMoEOutput,
    residual: _torch.Tensor,
    inject_logits: _torch.Tensor,
    norm_weight: _torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> tuple[_torch.Tensor, _torch.Tensor]:
    """Finalize a deferred MoE output and inject it into residual streams.

    Bitwise equal to ``moe_finalize_gate_add`` (the routed experts' FP32
    top-k slot-order sum plus the sigmoid-gated shared expert) followed by
    ``gated_residual_combine_norm``. A registered kernel serving the shape
    does both in one launch; other shapes and platforms run the two.

    Args:
        moe_output: The deferred MoE block output, ``hidden_size`` wide.
            ``DeferredMoEOutput`` gives the shape and dtype of each operand.
        residual: BF16 ``[tokens, hc_count * hidden_size]`` residual streams.
        inject_logits: BF16 ``[tokens, hc_count]`` injection logits; the
            multiplier is ``2 * sigmoid(logit)``.
        norm_weight: BF16 Gemma weight offsets ``[hc_count * hidden_size]``
            or ``[hidden_size]`` (shared across branches).
        hc_count: Number of residual branches.
        hidden_size: Width of one branch and of the MoE output.
        eps: Epsilon added to each branch's mean square.

    Returns:
        The updated residual streams and their normalization, both shaped
        like ``residual``.
    """
    route_outputs = moe_output.route_outputs
    route_rows = moe_output.route_rows
    route_weights = moe_output.route_weights
    moe_input = moe_output.moe_input
    shared_gate_weight = moe_output.shared_gate_weight
    shared_output = moe_output.shared_output
    rows = int(moe_input.shape[0])
    wide = hc_count * hidden_size
    if (
        moe_input.shape != (rows, hidden_size)
        or shared_output.shape != (rows, hidden_size)
        or residual.shape != (rows, wide)
        or inject_logits.shape != (rows, hc_count)
        or route_weights.ndim != 2
        or route_weights.shape[0] != rows
    ):
        raise ValueError(
            "gated_residual_finalize_combine_norm operands must share "
            f"{rows} rows of the stated widths"
        )
    # The one-launch kernel takes any other size as a shared weight; refuse
    # it here as the two-launch path does.
    if norm_weight.shape not in ((wide,), (hidden_size,)):
        raise ValueError(
            f"norm_weight must have shape {(wide,)} or {(hidden_size,)}, "
            f"got {tuple(norm_weight.shape)}"
        )
    # The two-launch path's finalize checks these too. The one-launch kernel
    # would read a short gate weight past its end.
    if moe_input.dtype != _torch.bfloat16 or route_outputs.dtype != _torch.bfloat16:
        raise ValueError(
            "gated_residual_finalize_combine_norm expects bf16 activations"
        )
    if shared_gate_weight.shape != (hidden_size,):
        raise ValueError(
            f"shared_gate_weight must have shape {(hidden_size,)}, "
            f"got {tuple(shared_gate_weight.shape)}"
        )
    traits = {"hidden_size": hidden_size}
    signature = format_signature(
        route_outputs=dense_tensor_format(route_outputs.dtype),
        residual=dense_tensor_format(residual.dtype),
    )
    try:
        kernel = select_kernel(
            "residual",
            "hyperconnection_finalize_combine_norm",
            signature,
            traits=traits,
        )
    except NoKernelFoundError:
        kernel = None
    if kernel is None or rows == 0:
        block_output = moe_finalize_deferred(moe_output)
        return gated_residual_combine_norm(
            block_output,
            residual,
            inject_logits,
            norm_weight,
            hc_count,
            hidden_size,
            eps,
            preload_residual=True,
        )
    ShapeCapture.get().record(
        "residual",
        "hyperconnection_finalize_combine_norm",
        kernel.name,
        residual.dtype,
        traits,
    )
    if route_outputs.stride(1) != 1:
        raise ValueError("route_outputs must have unit column stride")
    with kernel_scope(
        "residual",
        "hyperconnection_finalize_combine_norm",
        residual.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        # Row-major operands, as the separate kernels make them (no-ops for
        # the runtime's contiguous tensors).
        return kernel(
            DeferredMoEOutput(
                route_outputs=route_outputs,
                route_rows=(
                    None if route_rows is None else route_rows.reshape(-1).contiguous()
                ),
                route_weights=route_weights.contiguous(),
                moe_input=moe_input.contiguous(),
                shared_gate_weight=shared_gate_weight.contiguous(),
                shared_output=shared_output.contiguous(),
            ),
            residual.contiguous(),
            inject_logits.contiguous(),
            norm_weight.contiguous(),
            hc_count,
            hidden_size,
            eps,
        )


# ===-----------------------------------------------------------------------===#
# DeepSeek V4 mHC
# ===-----------------------------------------------------------------------===#


def mhc_embedding(table, ids, hc_mult, vocab):
    """Clamp integer IDs to [0,vocab), gather table rows, and initialize independent mHC streams.

    Returns a contiguous [tokens,streams,width] residual and the FP32 first-stream mix.
    """
    if (
        table.ndim != 2
        or not 0 < vocab <= table.shape[0]
        or table.shape[1] == 0
        or ids.ndim != 1
        or ids.dtype not in (_torch.int32, _torch.int64)
        or ids.device != table.device
        or hc_mult < 1
    ):
        raise ValueError("invalid replicated embedding table or mHC input IDs")
    kernel = select_kernel(
        "residual",
        "mhc_embedding",
        format_signature(hidden=dense_tensor_format(table.dtype)),
    )
    return kernel(table, ids, hc_mult, vocab)


def mhc_init(
    hidden: _torch.Tensor, hc_mult: int
) -> tuple[_torch.Tensor, _torch.Tensor]:
    """Initialize independent mHC streams and their first-stream input mix.

    Args:
        hidden: Floating point token embeddings ``[rows, hidden_size]``.
            Strided embeddings are supported.
        hc_mult: Positive number of residual streams to replicate.

    Returns:
        Contiguous embeddings ``[rows, hc_mult, hidden_size]`` and FP32
        one-hot input coefficients ``[rows, hc_mult]`` selecting stream zero.
        Both outputs are owned by this invocation, with no retained scratch.
    """
    if hidden.ndim != 2 or hidden.shape[1] == 0 or hc_mult < 1:
        raise ValueError("mhc_init requires [rows, hidden_size > 0] and hc_mult > 0")
    kernel = select_kernel(
        "residual",
        "mhc_init",
        format_signature(hidden=dense_tensor_format(hidden.dtype)),
        traits={},
        override=None,
        solution=None,
    )
    return kernel(hidden, hc_mult)


def mhc_stream_mean(residual: _torch.Tensor) -> _torch.Tensor:
    """Average mHC residual streams in FP32 and round to the input dtype.

    Args:
        residual: Floating point residual streams ``[rows, streams, hidden_size]``.

    Returns:
        Contiguous tensor ``[rows, hidden_size]`` with the same dtype and device
        as ``residual``.
    """
    if residual.ndim != 3 or residual.shape[1] < 1:
        raise ValueError("mhc_stream_mean requires [rows, streams >= 1, hidden_size]")
    rows, streams, hidden_size = residual.shape
    if rows == 0 or hidden_size == 0:
        return residual.new_empty((rows, hidden_size))
    if residual.device.type not in ("cuda", "npu"):
        return residual.mean(dim=1)
    kernel = select_kernel(
        "residual",
        "mhc_stream_mean",
        format_signature(residual=dense_tensor_format(residual.dtype)),
        traits={
            "hc_mult": int(streams),
            "hidden_dimension_contiguous": residual.stride(2) == 1,
            "inputs_on_same_gpu": True,
        },
        override=None,
        solution=None,
    )
    return kernel(residual)


def mhc_mixes(
    residual: _torch.Tensor,
    weight: _torch.Tensor,
    scale: _torch.Tensor,
    base: _torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """Produce mHC coefficients separately from applying the pre-mix.

    Args:
        residual: Contiguous BF16 residual streams [T,4,H].
        weight: Contiguous FP32 mixing projection [24,4*H].
        scale: FP32 pre/post/combine scales [3].
        base: FP32 mixing biases [24].
        rms_eps: Epsilon for residual RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.

    Returns:
        FP32 pre/post coefficients [T,4] and combine coefficients [T,4,4],
        whose last two axes are input and output residual streams. The caller
        chooses when to consume pre; no layer input or request state is retained.
    """
    if residual.ndim != 3 or residual.shape[1] != 4:
        raise ValueError("mhc_mixes requires residual [T,4,H]")
    if (
        weight.shape != (24, 4 * residual.shape[-1])
        or scale.shape != (3,)
        or base.shape != (24,)
    ):
        raise ValueError("mhc_mixes projection/scale/base shapes disagree")
    if residual.dtype != _torch.bfloat16 or any(
        t.dtype != _torch.float32 for t in (weight, scale, base)
    ):
        raise ValueError("mhc_mixes requires BF16 residual and FP32 parameters")
    if sinkhorn_iters < 1 or any(
        not t.is_contiguous() or t.device != residual.device
        for t in (residual, weight, scale, base)
    ):
        raise ValueError(
            "mhc_mixes requires contiguous colocated tensors and positive iterations"
        )
    traits = {
        "buffer_offsets_fit_int32": residual.numel() < 2**31,
        "hidden_size": int(residual.shape[-1]),
    }
    kernel = select_kernel(
        "residual",
        "mhc_mixes",
        format_signature(residual=dense_tensor_format(residual.dtype)),
        traits=traits,
        override=None,
        solution=None,
    )
    return kernel(residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters)


def try_mhc_shifted_post_pre_norm(
    x: _torch.Tensor,
    residual: _torch.Tensor,
    pre: _torch.Tensor,
    post: _torch.Tensor,
    comb: _torch.Tensor,
    weight: _torch.Tensor,
    scale: _torch.Tensor,
    base: _torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: _torch.Tensor,
    norm_eps: float,
) -> (
    tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor]
    | None
):
    """Fuse HC post, shifted input/RMSNorm, and the next HC coefficients.

    Args:
        x: BF16 sublayer output [T,H], already reduced across ranks.
        residual: BF16 residual before that sublayer [T,4,H].
        pre: FP32 previous pre-mix [T,4], used to collapse the new residual.
        post: FP32 sublayer output mix [T,4].
        comb: FP32 residual mix [T,4,4], with input then output HC axes.
        weight: FP32 next mixing projection [24,4*H], or its BF16 terms from
            ``prepare_mhc_shifted_weight`` where that returns them.
        scale: FP32 next pre/post/combine scales [3].
        base: FP32 next mixing biases [24].
        rms_eps: Epsilon for next coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: BF16 input RMSNorm weight [H].
        norm_eps: Input RMSNorm epsilon.

    Returns:
        New BF16 residual [T,4,H], BF16 normalized input [T,H], and FP32 next
        pre/post/comb [T,4], [T,4], [T,4,4]; or None for unsupported inputs.
        The input uses ``pre``, not the newly generated pre-mix. All tensors
        must be contiguous and colocated. With the FP32 weight: an SM100-family
        GPU, H a positive multiple of 1024 and 0<T<=2**20; before CUDA graph
        capture, warm up on the capture stream to initialize MegaMHC's split
        barriers. With the prepared weight, the kernel picks the batch sizes it
        serves. Inputs are never mutated.
    """
    from tokenspeed_kernel.ops.residual.deep_gemm import mega_mhc_eligible

    if weight.dtype == _torch.bfloat16:
        return _try_prepared_mhc_shifted_post_pre_norm(
            "mhc_shifted_post_pre_norm",
            x,
            residual,
            pre,
            post,
            comb,
            weight,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
        )
    if not mega_mhc_eligible(
        x, residual, pre, post, comb, weight, scale, base, sinkhorn_iters, norm_weight
    ):
        return None
    try:
        kernel = select_kernel(
            "residual",
            "mhc_shifted_post_pre_norm",
            format_signature(residual=dense_tensor_format(residual.dtype)),
            features=frozenset({"canonical_mhc_boundary"}),
            traits=None,
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return None
    return kernel(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
    )


def try_mhc_shifted_post_pre_norm_quantize_fp8(
    x: _torch.Tensor,
    residual: _torch.Tensor,
    pre: _torch.Tensor,
    post: _torch.Tensor,
    comb: _torch.Tensor,
    weight: _torch.Tensor,
    scale: _torch.Tensor,
    base: _torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: _torch.Tensor,
    norm_eps: float,
    *,
    store_y_bf16: bool = True,
    y_fp8_out: _torch.Tensor | None = None,
    y_routed_sf_out: _torch.Tensor | None = None,
    y_shared_sf_out: _torch.Tensor | None = None,
    shared_sf_block_m: int | None = None,
    routed_out: tuple[_torch.Tensor, _torch.Tensor] | None = None,
) -> (
    tuple[
        _torch.Tensor,
        _torch.Tensor | None,
        _torch.Tensor,
        _torch.Tensor,
        _torch.Tensor,
        _torch.Tensor,
        _torch.Tensor,
    ]
    | None
):
    """Run shifted mHC post/pre-norm join and quantize input to FP8.

    Takes the same positional arguments and contract as
    ``try_mhc_shifted_post_pre_norm``, plus explicit control over whether the
    BF16 normalized input is materialized.

    Args:
        x: BF16 sublayer output ``[T, H]``, already reduced across ranks.
        residual: BF16 residual before that sublayer ``[T, 4, H]``.
        pre: FP32 previous pre-mix ``[T, 4]`` for collapsing the new residual.
        post: FP32 sublayer output mix ``[T, 4]``.
        comb: FP32 residual mix ``[T, 4, 4]``, input then output HC axes.
        weight: FP32 next mixing projection ``[24, 4 * H]``, or its prepared
            BF16 terms from ``prepare_mhc_shifted_weight``.
        scale: FP32 next pre/post/combine scales ``[3]``.
        base: FP32 next mixing biases ``[24]``.
        rms_eps: Epsilon for next coefficient RMS normalization.
        hc_eps: Epsilon for pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Positive number of Sinkhorn iterations.
        norm_weight: BF16 input RMSNorm weight ``[H]``.
        norm_eps: Input RMSNorm epsilon.
        store_y_bf16: Whether to allocate and store the BF16 normalized input
            (defaults to True for backwards compatibility; runtime and backend
            callers pass it explicitly). When False, selects only kernels
            supporting BF16 output elision and returns None in the second tuple
            slot.
        y_fp8_out: Optional MegaMoE E4M3 codes destination ``[T, H]``.
        y_routed_sf_out: Optional MegaMoE row-major routed scales destination.
        y_shared_sf_out: Optional MegaMoE MN-major shared scales destination.
        shared_sf_block_m: Optional MegaMoE ``BLOCK_M`` tile height. Must be
            supplied together with the three MegaMoE tensor destinations.
        routed_out: Optional Ascend two-view routed codes/scales destination.

    Returns:
        7-tuple ``(new_residual, y, new_pre, new_post, new_comb, y_fp8, y_sf)``
        where ``y`` is None when ``store_y_bf16=False``, ``y_fp8`` is E4M3
        ``[T, H]``, and ``y_sf`` is int32 packed group-32 UE8M0 scales
        ``[T, H // 128]`` strided ``(1, T padded to 4)`` (or uint8
        ``[T, H // 32]`` for prepared BF16 weights, or the caller's MegaMoE
        codes and routed scales); or None for unsupported inputs.
    """
    from tokenspeed_kernel.ops.residual.deep_gemm import (
        mega_mhc_direct_staging_eligible,
        mega_mhc_eligible,
        mega_mhc_optional_y_bf16_eligible,
    )

    if weight.dtype == _torch.bfloat16:
        if not store_y_bf16 or any(
            target is not None
            for target in (
                routed_out,
                y_fp8_out,
                y_routed_sf_out,
                y_shared_sf_out,
                shared_sf_block_m,
            )
        ):
            return None
        return _try_prepared_mhc_shifted_post_pre_norm(
            "mhc_shifted_post_pre_norm_quantize_fp8",
            x,
            residual,
            pre,
            post,
            comb,
            weight,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
        )

    if not mega_mhc_eligible(
        x, residual, pre, post, comb, weight, scale, base, sinkhorn_iters, norm_weight
    ):
        return None
    if routed_out is not None and y_fp8_out is not None:
        raise ValueError("Conflicting routed activation destinations")
    targets = (y_fp8_out, y_routed_sf_out, y_shared_sf_out, shared_sf_block_m)
    direct = shared_sf_block_m is not None
    if any(target is None for target in targets) and any(
        target is not None for target in targets
    ):
        raise ValueError("MegaMoE staging destinations must be given together")
    if direct:
        if not mega_mhc_direct_staging_eligible():
            return None
        if shared_sf_block_m <= 0:
            raise ValueError("shared_sf_block_m must be positive")
        tokens, hidden = x.shape
        # Rows of the shared scales: whole BLOCK_M blocks, each padded to 128.
        shared_rows = ((tokens + shared_sf_block_m - 1) // shared_sf_block_m) * (
            (shared_sf_block_m + 127) // 128 * 128
        )
        if (
            y_fp8_out.shape != (tokens, hidden)
            or y_fp8_out.dtype != _torch.float8_e4m3fn
            or not y_fp8_out.is_contiguous()
            or y_fp8_out.device != x.device
            or y_routed_sf_out.shape != (tokens, hidden // 128)
            or y_routed_sf_out.dtype != _torch.int32
            or not y_routed_sf_out.is_contiguous()
            or y_routed_sf_out.device != x.device
            or y_shared_sf_out.shape != (tokens, hidden // 128)
            or y_shared_sf_out.dtype != _torch.int32
            or y_shared_sf_out.stride(0) != 1
            or y_shared_sf_out.stride(1) < shared_rows
            or y_shared_sf_out.device != x.device
        ):
            raise ValueError(
                "Invalid MegaMoE FP8 destinations for the shifted mHC join"
            )
    if not store_y_bf16 and not mega_mhc_optional_y_bf16_eligible():
        return None
    features = {"canonical_mhc_boundary"}
    if routed_out is not None:
        features.add("routed_fp8_output")
    if not store_y_bf16:
        features.add("optional_y_bf16")
    try:
        kernel = select_kernel(
            "residual",
            "mhc_shifted_post_pre_norm_quantize_fp8",
            format_signature(residual=dense_tensor_format(residual.dtype)),
            features=frozenset(features),
            traits=None,
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return None
    # Only kernels that write MegaMoE's buffers see the destinations.
    direct_kwargs = (
        {
            "y_fp8_out": y_fp8_out,
            "y_routed_sf_out": y_routed_sf_out,
            "y_shared_sf_out": y_shared_sf_out,
            "shared_sf_block_m": shared_sf_block_m,
        }
        if direct
        else {}
    )
    return kernel(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        store_y_bf16=store_y_bf16,
        **direct_kwargs,
        **({"routed_out": routed_out} if routed_out is not None else {}),
    )


def mhc_shifted_supports_elided_y_bf16(
    residual: _torch.Tensor,
    weight: _torch.Tensor,
) -> bool:
    """Return whether the shifted FP8 mHC join can elide BF16 ``y`` output.

    Queries the installed DeepGEMM build (``mega_mhc_optional_y_bf16_eligible``)
    and the kernel registry for a ``canonical_mhc_boundary`` kernel that
    advertises ``optional_y_bf16``. Prepared BF16 weights do not support
    elision.

    Args:
        residual: Residual streams tensor whose dtype selects the kernel.
        weight: Mixing projection weight (FP32 or prepared BF16).

    Returns:
        True when the installed DeepGEMM build and registry allow
        ``try_mhc_shifted_post_pre_norm_quantize_fp8`` to serve
        ``store_y_bf16=False`` on the current platform for these inputs.
    """
    if weight.dtype == _torch.bfloat16:
        return False
    from tokenspeed_kernel.ops.residual.deep_gemm import (
        mega_mhc_optional_y_bf16_eligible,
    )

    if not mega_mhc_optional_y_bf16_eligible():
        return False
    try:
        select_kernel(
            "residual",
            "mhc_shifted_post_pre_norm_quantize_fp8",
            format_signature(residual=dense_tensor_format(residual.dtype)),
            features=frozenset({"canonical_mhc_boundary", "optional_y_bf16"}),
            traits=None,
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return False
    return True


def mhc_apply_pre(
    residual: _torch.Tensor,
    pre: _torch.Tensor,
    *,
    norm_weight: _torch.Tensor | None,
    norm_eps: float | None,
) -> _torch.Tensor:
    """Collapse residual streams with given pre coefficients into a layer input.

    Args:
        residual: Contiguous BF16 residual streams ``[..., hc_mult, H]``.
        pre: Contiguous FP32 pre coefficients ``[..., hc_mult]``, e.g. the
            previous sublayer's ``mhc_mixes`` output.
        norm_weight: Optional RMSNorm weight ``[H]`` applied to the BF16-rounded
            stream sum. ``None`` returns the plain collapse.
        norm_eps: RMSNorm epsilon; must be given exactly when ``norm_weight`` is.

    Returns:
        BF16 layer input ``[..., H]``.
    """
    if (norm_weight is None) != (norm_eps is None):
        raise ValueError("norm_weight and norm_eps must be provided together")
    if pre.shape != residual.shape[:-1]:
        raise ValueError("mhc_apply_pre requires pre shaped like residual[..., :, 0]")
    traits = {
        "buffer_offsets_fit_int32": residual.numel() < 2**31,
        "fused_norm": norm_weight is not None,
        "hc_mult": int(residual.shape[-2]),
    }
    kernel = select_kernel(
        "residual",
        "mhc_apply_pre",
        format_signature(
            residual=dense_tensor_format(residual.dtype),
            pre=dense_tensor_format(pre.dtype),
        ),
        traits=traits,
        override=None,
        solution=None,
    )
    return kernel(residual, pre, norm_weight=norm_weight, norm_eps=norm_eps)


def prepare_mhc_shifted_weight(weight: _torch.Tensor) -> _torch.Tensor | None:
    """Prepare an mHC mixer for the shifted post/pre-norm join, when needed.

    Args:
        weight: Contiguous FP32 mixing projection ``[24, 4 * H]``.

    Returns:
        The BF16 weight terms the device's join kernels read in place of the
        FP32 weight, or None when the device has no prepared-weight join
        (its join, if any, reads the FP32 weight itself) or its join does not
        support this mixer.
    """
    try:
        kernel = select_kernel(
            "residual",
            "mhc_shifted_weight",
            format_signature(weight=dense_tensor_format(weight.dtype)),
            traits=None,
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return None
    return kernel(weight)


def _try_prepared_mhc_shifted_post_pre_norm(
    mode: str,
    x: _torch.Tensor,
    residual: _torch.Tensor,
    pre: _torch.Tensor,
    post: _torch.Tensor,
    comb: _torch.Tensor,
    weight: _torch.Tensor,
    scale: _torch.Tensor,
    base: _torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: _torch.Tensor,
    norm_eps: float,
) -> tuple[_torch.Tensor, ...] | None:
    """Run a shifted join kernel that reads ``prepare_mhc_shifted_weight``.

    Args:
        mode: The registered op, either "mhc_shifted_post_pre_norm" or
            "mhc_shifted_post_pre_norm_quantize_fp8".
        x, residual, pre, post, comb, weight, scale, base, rms_eps, hc_eps,
        sinkhorn_iters, norm_weight, norm_eps: As in
            ``try_mhc_shifted_post_pre_norm``, with ``weight`` the prepared
            BF16 terms.

    Returns:
        The selected kernel's tuple of outputs, as documented for the public
        function of the mode, or None when a tensor has an unsupported shape,
        dtype, device or layout, ``sinkhorn_iters`` is below 1, or no kernel
        serves the inputs.
    """
    if x.ndim != 2:
        return None
    tokens, hidden = x.shape
    tensors = (
        (residual, (tokens, 4, hidden), _torch.bfloat16),
        (pre, (tokens, 4), _torch.float32),
        (post, (tokens, 4), _torch.float32),
        (comb, (tokens, 4, 4), _torch.float32),
        (norm_weight, (hidden,), _torch.bfloat16),
        (scale, (3,), _torch.float32),
        (base, (24,), _torch.float32),
    )
    if (
        not x.is_cuda
        or x.dtype != _torch.bfloat16
        or not x.is_contiguous()
        or weight.device != x.device
        or not weight.is_contiguous()
        or sinkhorn_iters < 1
        or any(
            t.shape != shape
            or t.dtype != dtype
            or t.device != x.device
            or not t.is_contiguous()
            for t, shape, dtype in tensors
        )
    ):
        return None
    try:
        kernel = select_kernel(
            "residual",
            mode,
            format_signature(
                residual=dense_tensor_format(residual.dtype),
                weight=dense_tensor_format(weight.dtype),
            ),
            features=frozenset({"canonical_mhc_boundary"}),
            traits={
                "buffer_offsets_fit_int32": residual.numel() < 2**31,
                "hc_mult": 4,
            },
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return None
    return kernel(
        x,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
    )


def mhc_apply_pre_quantize_fp8(
    residual: _torch.Tensor,
    pre: _torch.Tensor,
    norm_weight: _torch.Tensor,
    norm_eps: float,
    *,
    scale_layout: str = "canonical",
) -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """``mhc_apply_pre`` with RMSNorm that also quantizes its output.

    The output is quantized like ``quantize_fp8(granularity="token_group",
    group_size=32, scale_encoding="ue8m0")``. A fused kernel is used when one
    is registered; otherwise ``"canonical"`` runs the two ops back to back.

    Args:
        residual: Contiguous BF16 residual streams ``[..., hc_mult, H]``.
        pre: Contiguous FP32 pre coefficients ``[..., hc_mult]``.
        norm_weight: RMSNorm weight ``[H]``.
        norm_eps: RMSNorm epsilon.
        scale_layout: ``"canonical"`` (default) for uint8 ``[tokens, H // 32]``
            scales or ``"packed"`` for MN-major int32 ``[tokens, H // 128]``
            words consumed by DeepGEMM ``fp8_projection``.

    Returns:
        BF16 layer input ``[..., H]``, E4M3 codes ``[tokens, H]``, and UE8M0
        scales in ``scale_layout``.
    """
    if scale_layout not in ("canonical", "packed"):
        raise ValueError(f"unsupported group-32 scale layout: {scale_layout!r}")
    if pre.shape != residual.shape[:-1]:
        raise ValueError("mhc_apply_pre requires pre shaped like residual[..., :, 0]")
    if scale_layout == "packed" and residual.shape[-1] % 128 != 0:
        raise ValueError("packed group-32 scales require H divisible by 128")
    try:
        kernel = select_kernel(
            "residual",
            "mhc_apply_pre_fp8_group32",
            format_signature(
                residual=dense_tensor_format(residual.dtype),
                pre=dense_tensor_format(pre.dtype),
            ),
            traits={
                "buffer_offsets_fit_int32": residual.numel() < 2**31,
                "hc_mult": int(residual.shape[-2]),
                "scale_layout": scale_layout,
            },
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        if scale_layout != "canonical":
            raise
        out = mhc_apply_pre(residual, pre, norm_weight=norm_weight, norm_eps=norm_eps)
        codes, scales = quantize_fp8(
            out.reshape(-1, out.shape[-1]),
            granularity="token_group",
            group_size=32,
            scale_encoding="ue8m0",
            enable_pdl=False,
            override=None,
            solution=None,
        )
        return out, codes, scales
    return kernel(residual, pre, norm_weight, norm_eps, scale_layout=scale_layout)


def mhc_pre(
    residual: _torch.Tensor,
    fn: _torch.Tensor,
    hc_scale: _torch.Tensor,
    hc_base: _torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    override: str | None = None,
    solution: str | None = None,
    *,
    norm_weight: _torch.Tensor | None,
    norm_eps: float | None,
) -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """Compute the mHC pre-mapping for one residual stream.

    Args:
        residual: BF16 residual streams shaped ``[..., hc_mult, hidden_size]``.
        fn: FP32 mixing projection shaped
            ``[2 * hc_mult + hc_mult**2, hc_mult * hidden_size]``.
        hc_scale: FP32 pre, post, and combine scales shaped ``[3]``.
        hc_base: FP32 mixing biases shaped
            ``[2 * hc_mult + hc_mult**2]``.
        rms_eps: Epsilon used by the residual RMS normalization.
        hc_eps: Epsilon added during pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Number of Sinkhorn row/column normalization iterations.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.
        norm_weight: Optional BF16 RMSNorm weight fused into the selected kernel.
        norm_eps: Optional RMSNorm epsilon. This must be provided together with
            ``norm_weight``.

    Returns:
        A tuple of the BF16 layer input ``[..., hidden_size]``, FP32 post mix
        ``[..., hc_mult, 1]``, and FP32 combine mix
        ``[..., hc_mult, hc_mult]``.
    """
    if (norm_weight is None) != (norm_eps is None):
        raise ValueError("norm_weight and norm_eps must be provided together")

    hc_mult = int(residual.shape[-2])
    hidden_size = int(residual.shape[-1])
    num_tokens = int(residual.numel() // (hc_mult * hidden_size))
    traits = {
        "num_tokens": num_tokens,
        "buffer_offsets_fit_int32": residual.numel() < 2**31,
        "hc_mult": hc_mult,
        "hidden_size": hidden_size,
        "sinkhorn_iters": int(sinkhorn_iters),
    }
    signature = format_signature(
        residual=dense_tensor_format(residual.dtype),
        fn=dense_tensor_format(fn.dtype),
        hc_scale=dense_tensor_format(hc_scale.dtype),
        hc_base=dense_tensor_format(hc_base.dtype),
    )
    kernel = select_kernel(
        "residual",
        "mhc_pre",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "mhc_pre", kernel.name, residual.dtype, traits
    )
    with kernel_scope(
        "residual",
        "mhc_pre",
        residual.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        return kernel(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
        )


def try_mhc_pre_quantize_fp8(
    residual: _torch.Tensor,
    fn: _torch.Tensor,
    hc_scale: _torch.Tensor,
    hc_base: _torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: _torch.Tensor,
    norm_eps: float,
) -> (
    tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor]
    | None
):
    """``mhc_pre`` with RMSNorm whose kernel also quantizes the layer input
    for a block-FP8 projection, when one serves the call.

    Takes the arguments of ``mhc_pre`` with a required RMSNorm. The codes are
    the token-group quantizer's reciprocal form with 128-column groups
    (``quantize_fp8(granularity="token_group", group_size=128)``): FP32
    scales ``max(amax, 1e-10) / 448`` and E4M3 codes
    ``clamp(x * (1 / scale))`` of the BF16 layer input.

    Returns:
        The three outputs of ``mhc_pre`` followed by contiguous E4M3 codes
        ``[tokens, hidden_size]`` and FP32 scales ``[tokens, hidden_size /
        128]``; or None when no kernel serves the call (the consumer then
        quantizes the BF16 layer input itself).
    """
    hc_mult = int(residual.shape[-2])
    hidden_size = int(residual.shape[-1])
    traits = {
        "num_tokens": int(residual.numel() // (hc_mult * hidden_size)),
        "hidden_size": hidden_size,
        "buffer_offsets_fit_int32": residual.numel() < 2**31,
        "hc_mult": hc_mult,
        "sinkhorn_iters": int(sinkhorn_iters),
    }
    try:
        kernel = select_kernel(
            "residual",
            "mhc_pre_fp8_group128",
            format_signature(
                residual=dense_tensor_format(residual.dtype),
                fn=dense_tensor_format(fn.dtype),
                hc_scale=dense_tensor_format(hc_scale.dtype),
                hc_base=dense_tensor_format(hc_base.dtype),
            ),
            traits=traits,
            override=None,
            solution=None,
        )
    except NoKernelFoundError:
        return None
    with kernel_scope(
        "residual",
        "mhc_pre_fp8_group128",
        residual.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        return kernel(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
        )


def mhc_post(
    hidden_states: _torch.Tensor,
    residual: _torch.Tensor,
    post: _torch.Tensor,
    comb: _torch.Tensor,
    override: str | None = None,
    solution: str | None = None,
) -> _torch.Tensor:
    """Compute the mHC post-mapping and residual-stream update.

    Args:
        hidden_states: BF16 layer output shaped ``[..., hidden_size]``.
        residual: BF16 residual streams shaped
            ``[..., hc_mult, hidden_size]``.
        post: FP32 post mix shaped ``[..., hc_mult, 1]``.
        comb: FP32 combine mix shaped ``[..., hc_mult, hc_mult]``.
        override: Optional exact registered kernel name.
        solution: Optional registered solution name.

    Returns:
        Updated BF16 residual streams with the same shape as ``residual``.
    """
    hc_mult = int(residual.shape[-2])
    hidden_size = int(residual.shape[-1])
    num_tokens = int(residual.numel() // (hc_mult * hidden_size))
    traits = {
        "num_tokens": num_tokens,
        "buffer_offsets_fit_int32": residual.numel() < 2**31,
        "hc_mult": hc_mult,
        "hidden_size": hidden_size,
    }
    signature = format_signature(
        hidden_states=dense_tensor_format(hidden_states.dtype),
        residual=dense_tensor_format(residual.dtype),
        post=dense_tensor_format(post.dtype),
        comb=dense_tensor_format(comb.dtype),
    )
    kernel = select_kernel(
        "residual",
        "mhc_post",
        signature,
        traits=traits,
        override=override,
        solution=solution,
    )
    ShapeCapture.get().record(
        "residual", "mhc_post", kernel.name, residual.dtype, traits
    )
    with kernel_scope(
        "residual",
        "mhc_post",
        residual.dtype,
        kernel_name=kernel.name,
        **traits,
    ):
        return kernel(hidden_states, residual, post, comb)


def mhc_fused_hc(
    x_prev: _torch.Tensor,
    residual_prev: _torch.Tensor,
    post_prev: _torch.Tensor,
    comb_prev: _torch.Tensor,
    fn: _torch.Tensor,
    hc_scale: _torch.Tensor,
    hc_base: _torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    norm_weight: _torch.Tensor | None,
    norm_eps: float | None,
) -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor, _torch.Tensor]:
    """Compose the registered previous post-mapping and current pre-mapping.

    Args:
        x_prev: BF16 previous layer output shaped ``[..., hidden_size]``.
        residual_prev: BF16 previous residual streams shaped
            ``[..., hc_mult, hidden_size]``.
        post_prev: FP32 previous post mix shaped ``[..., hc_mult, 1]``.
        comb_prev: FP32 previous combine mix shaped
            ``[..., hc_mult, hc_mult]``.
        fn: FP32 current mixing projection shaped
            ``[2 * hc_mult + hc_mult**2, hc_mult * hidden_size]``.
        hc_scale: FP32 current pre, post, and combine scales shaped ``[3]``.
        hc_base: FP32 current mixing biases shaped
            ``[2 * hc_mult + hc_mult**2]``.
        rms_eps: Epsilon used by the residual RMS normalization.
        hc_eps: Epsilon added during pre-mix and Sinkhorn normalization.
        sinkhorn_iters: Number of Sinkhorn row/column normalization iterations.
        norm_weight: Optional RMSNorm weight applied to the current layer input.
        norm_eps: RMSNorm epsilon. This must be provided with ``norm_weight``.

    Returns:
        A tuple of the current BF16 residual streams, BF16 layer input, FP32
        post mix, and FP32 combine mix.
    """
    residual_cur = mhc_post(x_prev, residual_prev, post_prev, comb_prev)
    layer_input, post_cur, comb_cur = mhc_pre(
        residual_cur,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    return residual_cur, layer_input, post_cur, comb_cur


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.residual.cuda  # noqa: E402,F401
import tokenspeed_kernel.ops.residual._cute_dsl.gated_boundary  # noqa: E402,F401
import tokenspeed_kernel.ops.residual._triton.column_block_add  # noqa: E402,F401
import tokenspeed_kernel.ops.residual._triton.gated_boundary  # noqa: E402,F401
import tokenspeed_kernel.ops.residual._triton.gated_boundary_fp8  # noqa: E402,F401
import tokenspeed_kernel.ops.residual._triton.wide_residual  # noqa: E402,F401
import tokenspeed_kernel.ops.residual.cute_fused  # noqa: E402,F401
import tokenspeed_kernel.ops.residual.ascend  # noqa: E402,F401
import tokenspeed_kernel.ops.residual.deep_gemm  # noqa: E402,F401
import tokenspeed_kernel.ops.residual.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.residual.torch  # noqa: E402,F401
import tokenspeed_kernel.ops.residual.triton  # noqa: E402,F401
from tokenspeed_kernel.ops.residual.column_block_add import (  # noqa: E402
    column_block_add_,
)
from tokenspeed_kernel.ops.residual.cute_fused import (  # noqa: E402
    set_gated_residual_workspace_region,
)
from tokenspeed_kernel.ops.residual.gated_blend import (  # noqa: E402
    gated_blend_rmsnorm,
)
from tokenspeed_kernel.ops.residual.gated_boundary import (  # noqa: E402
    boundary_gathers_mailbox,
    post_norm_residual_pre_norm,
    post_norm_residual_pre_norm_bf16,
    post_norm_residual_pre_norm_bf16_fp8,
    residual_gate_coefficients,
)
from tokenspeed_kernel.ops.residual.wide_residual import (  # noqa: E402
    wide_residual_init,
    wide_residual_read,
    wide_residual_readout,
    wide_residual_write,
    wide_residual_write_read,
)

# isort: on


__all__ = [
    "attn_res_fwd",
    "attn_res_fwd_available",
    "boundary_gathers_mailbox",
    "column_block_add_",
    "gated_blend_rmsnorm",
    "gated_residual_combine",
    "gated_residual_finalize_combine_norm",
    "gated_residual_mix",
    "gated_residual_prefill_packed_rows",
    "mhc_apply_pre",
    "mhc_apply_pre_quantize_fp8",
    "mhc_fused_hc",
    "mhc_init",
    "mhc_mixes",
    "mhc_post",
    "mhc_post_normalized_dot_gate",
    "mhc_pre",
    "mhc_shifted_supports_elided_y_bf16",
    "mhc_stream_mean",
    "pad_gated_residual_projection_weight",
    "post_norm_residual_pre_norm",
    "post_norm_residual_pre_norm_bf16",
    "post_norm_residual_pre_norm_bf16_fp8",
    "prepare_mhc_decode_ffn",
    "prepare_mhc_decode_weight",
    "prepare_mhc_shifted_weight",
    "residual_gate_coefficients",
    "set_gated_residual_workspace_region",
    "try_gated_residual_prefill",
    "try_mhc_decode_boundary",
    "try_mhc_decode_boundary_quantize_fp8",
    "try_mhc_pre_quantize_fp8",
    "try_mhc_shifted_post_pre_norm",
    "try_mhc_shifted_post_pre_norm_quantize_fp8",
    "wide_residual_init",
    "wide_residual_read",
    "wide_residual_readout",
    "wide_residual_write",
    "wide_residual_write_read",
]


def _tensors_overlap(a: _torch.Tensor, b: _torch.Tensor) -> bool:
    """Returns whether two contiguous same-device tensors share bytes."""
    a_bytes = a.nbytes
    b_bytes = b.nbytes
    if a_bytes == 0 or b_bytes == 0:
        return False
    a_start = a.data_ptr()
    b_start = b.data_ptr()
    return a_start < b_start + b_bytes and b_start < a_start + a_bytes


def normalized_dot_gate(
    residual, key_value, query_weight, key_weight, mask, eps, *, out=None
):
    """Add a shared value to residual streams using a normalized dot gate.

    Args:
        residual: Contiguous BF16 residual streams ``[..., C, H]``.
        key_value: BF16 ``[..., (C + 1) * H]``, holding C keys followed by a
            shared value.
        query_weight: BF16 query normalization weights ``[C, H]``.
        key_weight: BF16 key normalization weights ``[C, H]``.
        mask: Boolean ``[...]`` participation mask; false rows pass through
            unchanged.
        eps: Positive epsilon for both RMS normalizations.
        out: Optional contiguous BF16 destination matching ``residual`` shape
            and device. Must either alias ``residual`` at the exact same
            address for an in-place update or be memory-disjoint from all
            inputs.

    Returns:
        BF16 ``[..., C, H]`` (``out`` when supplied). Each stream uses
        ``sigmoid(signed_sqrt(dot))`` as its value gate; ``dot`` is the
        weighted normalized dot divided by ``sqrt(H)`` with square-root
        magnitude floored at ``sqrt(1e-6)``, matching Engram.
    """
    if residual.ndim < 3 or min(residual.shape[-2:]) < 1:
        raise ValueError("normalized_dot_gate requires residual [...,C,H]")
    hc, dim = residual.shape[-2:]
    shape = residual.shape[:-2]
    if (
        key_value.shape != (*shape, (hc + 1) * dim)
        or query_weight.shape != (hc, dim)
        or key_weight.shape != (hc, dim)
        or mask.shape != shape
        or mask.dtype != _torch.bool
        or eps <= 0
    ):
        raise ValueError("normalized_dot_gate shapes, mask or epsilon are invalid")
    values = (residual, key_value, query_weight, key_weight)
    if (
        residual.device.type not in ("cuda", "npu")
        or any(t.dtype != _torch.bfloat16 for t in values)
        or any(
            not t.is_contiguous() or t.device != residual.device
            for t in (*values, mask)
        )
    ):
        raise ValueError(
            "normalized_dot_gate requires contiguous colocated BF16 accelerator operands"
        )
    if out is not None:
        if (
            out.shape != residual.shape
            or out.dtype != residual.dtype
            or out.device != residual.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "normalized_dot_gate out must be contiguous BF16 matching residual"
            )
        if (
            out.data_ptr() != residual.data_ptr() and _tensors_overlap(out, residual)
        ) or any(
            _tensors_overlap(out, src)
            for src in (key_value, query_weight, key_weight, mask)
        ):
            raise ValueError(
                "normalized_dot_gate out must alias residual exactly or be "
                "disjoint from all inputs"
            )
    kernel = select_kernel(
        "residual",
        "normalized_dot_gate",
        format_signature(residual=dense_tensor_format(residual.dtype)),
        traits={"hidden_size": int(dim)},
        override=None,
        solution=None,
    )
    return kernel(residual, key_value, query_weight, key_weight, mask, eps, out=out)


def mhc_post_normalized_dot_gate(
    hidden_states: _torch.Tensor,
    residual: _torch.Tensor,
    post: _torch.Tensor,
    comb: _torch.Tensor,
    key_value: _torch.Tensor,
    query_weight: _torch.Tensor,
    key_weight: _torch.Tensor,
    mask: _torch.Tensor,
    eps: float,
) -> _torch.Tensor:
    """Fuse mHC post-mapping with Engram normalized dot-product gating.

    Computes ``normalized_dot_gate(mhc_post(hidden_states, residual, post,
    comb), key_value, query_weight, key_weight, mask, eps)`` without
    materializing the intermediate post-mapped residual streams in HBM.

    Args:
        hidden_states: Contiguous BF16 sublayer output ``[..., H]``.
        residual: Contiguous BF16 residual streams ``[..., C, H]``.
        post: Contiguous FP32 post mix ``[..., C]`` or ``[..., C, 1]``.
        comb: Contiguous FP32 combine mix ``[..., C, C]``.
        key_value: Contiguous BF16 ``[..., (C + 1) * H]`` keys and value.
        query_weight: Contiguous BF16 query normalization weights ``[C, H]``.
        key_weight: Contiguous BF16 key normalization weights ``[C, H]``.
        mask: Contiguous boolean ``[...]`` participation mask; false rows keep
            the post-mapped streams unchanged.
        eps: Positive epsilon for both RMS normalizations.

    Returns:
        Contiguous BF16 ``[..., C, H]`` updated residual streams.
    """
    if residual.ndim < 3 or min(residual.shape[-2:]) < 1:
        raise ValueError("mhc_post_normalized_dot_gate requires residual [...,C,H]")
    hc, dim = residual.shape[-2:]
    shape = residual.shape[:-2]
    post_valid = post.shape in ((*shape, hc), (*shape, hc, 1))
    if (
        hidden_states.shape != (*shape, dim)
        or not post_valid
        or comb.shape != (*shape, hc, hc)
        or key_value.shape != (*shape, (hc + 1) * dim)
        or query_weight.shape != (hc, dim)
        or key_weight.shape != (hc, dim)
        or mask.shape != shape
        or mask.dtype != _torch.bool
        or eps <= 0
    ):
        raise ValueError(
            "mhc_post_normalized_dot_gate shapes, mask or epsilon are invalid"
        )
    bf16_values = (hidden_states, residual, key_value, query_weight, key_weight)
    fp32_values = (post, comb)
    if (
        residual.device.type != "cuda"
        or any(t.dtype != _torch.bfloat16 for t in bf16_values)
        or any(t.dtype != _torch.float32 for t in fp32_values)
        or any(
            not t.is_contiguous() or t.device != residual.device
            for t in (*bf16_values, *fp32_values, mask)
        )
    ):
        raise ValueError(
            "mhc_post_normalized_dot_gate requires contiguous colocated CUDA "
            "BF16/FP32 operands"
        )
    kernel = select_kernel(
        "residual",
        "mhc_post_normalized_dot_gate",
        format_signature(residual=dense_tensor_format(residual.dtype)),
        traits={"hc_mult": int(hc)},
        override=None,
        solution=None,
    )
    return kernel(
        hidden_states,
        residual,
        post,
        comb,
        key_value,
        query_weight,
        key_weight,
        mask,
        eps,
    )
