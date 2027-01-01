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

"""Layernorm kernel entry points."""

from __future__ import annotations

import os

import tokenspeed_kernel.ops.layernorm._triton.weightless  # noqa: F401
import tokenspeed_kernel.ops.layernorm.gluon  # noqa: F401

# Registers the ``layernorm.qk_rmsnorm_ssmax`` kernels at package import (the
# module itself imports ``tokenspeed_kernel.ops.layernorm.triton``). The package
# attribute ``qk_rmsnorm_ssmax`` stays the module, which holds the facade of the
# same name.
import tokenspeed_kernel.ops.layernorm.qk_rmsnorm_ssmax  # noqa: F401
import torch
from tokenspeed_kernel.ops.layernorm.fused_norm import (
    affine_rmsnorm,
    weightless_qk_rmsnorm,
    weightless_rmsnorm,
    weightless_rmsnorm_gated_sigmoid,
)
from tokenspeed_kernel.ops.layernorm.triton import (
    add_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm.triton import (
    gated_residual_combine_norm as _gated_residual_combine_norm,
)
from tokenspeed_kernel.ops.layernorm.triton import (
    grouped_gemma_rmsnorm as _grouped_gemma_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm.triton import grouped_rmsnorm as _grouped_rmsnorm
from tokenspeed_kernel.ops.layernorm.triton import (
    nextn_input_rmsnorm as _nextn_input_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm.triton import (
    nvfp4_copy_supported,
    reference_rmsnorm,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_platform = current_platform()

if _platform.is_npu:
    from tokenspeed_kernel.ops.layernorm.ascend import qk_rmsnorm as _qk_rmsnorm
    from tokenspeed_kernel.ops.layernorm.ascend import rmsnorm as _rmsnorm
elif _platform.is_amd:
    from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm as _qk_rmsnorm
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm as triton_rmsnorm
else:
    from tokenspeed_kernel.ops.layernorm.flashinfer import (
        fused_add_rmsnorm as _fused_add_rmsnorm,
    )
    from tokenspeed_kernel.ops.layernorm.flashinfer import rmsnorm as _rmsnorm
    from tokenspeed_kernel.ops.layernorm.triton import qk_rmsnorm as _qk_rmsnorm


def _cute_dsl_rmsnorm_routes(existing_rmsnorm, existing_fused_add_rmsnorm):
    """Build the opt-in NVIDIA ``(rmsnorm, fused_add_rmsnorm)`` backends.

    A call inside the support of the CuTe DSL kernels (README.md, "RMSNorm
    backend opt-in") launches them and propagates their errors; every other
    call goes to the existing backend unchanged.

    Args:
        existing_rmsnorm: The backend ``rmsnorm(x, weight, eps, out=...)``.
        existing_fused_add_rmsnorm: The backend
            ``fused_add_rmsnorm(x, residual, weight, eps)``.

    Returns:
        The routed pair, called the same way as the two arguments.
    """
    # Imported here so that only the opt-in loads the CuTe DSL module.
    from tokenspeed_kernel.ops.layernorm.cute_dsl import (
        fused_add_rmsnorm as cute_dsl_fused_add_rmsnorm,
    )
    from tokenspeed_kernel.ops.layernorm.cute_dsl import rmsnorm as cute_dsl_rmsnorm

    def admits_rows(rows: torch.Tensor) -> bool:
        return (
            rows.ndim == 2
            and rows.dtype == torch.bfloat16
            and rows.is_cuda
            and rows.is_contiguous()
            and 128 <= rows.shape[1] <= 8192
            and rows.shape[1] % 128 == 0
            and rows.data_ptr() % 16 == 0
        )

    def admits(x: torch.Tensor, weight: torch.Tensor, eps: float) -> bool:
        return (
            admits_rows(x)
            and weight.ndim == 1
            and weight.shape[0] == x.shape[1]
            and weight.dtype == torch.bfloat16
            and weight.device == x.device
            and weight.is_contiguous()
            and weight.data_ptr() % 16 == 0
            and isinstance(eps, float)
            and eps > 0.0
        )

    def admits_peer(peer: torch.Tensor, x: torch.Tensor, may_be_x: bool) -> bool:
        """Whether an output or residual has x's layout and, unless it is
        exactly x's memory where that is allowed, shares no byte with x."""
        if not (
            peer.shape == x.shape and peer.device == x.device and admits_rows(peer)
        ):
            return False
        byte_distance = abs(peer.data_ptr() - x.data_ptr())
        if may_be_x and byte_distance == 0:
            return True
        return byte_distance >= x.numel() * x.element_size()

    def rmsnorm(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        if admits(x, weight, eps) and (
            out is None or out is x or admits_peer(out, x, may_be_x=True)
        ):
            return cute_dsl_rmsnorm(x, weight, eps, out=out)
        return existing_rmsnorm(x, weight, eps, out=out)

    def fused_add_rmsnorm(
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        if admits(x, weight, eps) and admits_peer(residual, x, may_be_x=False):
            cute_dsl_fused_add_rmsnorm(x, residual, weight, eps)
        else:
            existing_fused_add_rmsnorm(x, residual, weight, eps)

    return rmsnorm, fused_add_rmsnorm


if _platform.is_nvidia:
    # Startup opt-in, read once here: rebinding the two backends leaves the
    # default ``rmsnorm`` path below without an added check or import.
    _rmsnorm_backend = os.environ.get("TOKENSPEED_KERNEL_RMSNORM_BACKEND")
    if _rmsnorm_backend == "cute_dsl":
        if _platform.arch_version not in (ArchVersion(10, 0), ArchVersion(10, 3)):
            raise RuntimeError(
                "TOKENSPEED_KERNEL_RMSNORM_BACKEND=cute_dsl needs NVIDIA SM100 or "
                f"SM103, got arch version {_platform.arch_version}"
            )
        _rmsnorm, _fused_add_rmsnorm = _cute_dsl_rmsnorm_routes(
            _rmsnorm, _fused_add_rmsnorm
        )
    elif _rmsnorm_backend:
        raise ValueError(
            "TOKENSPEED_KERNEL_RMSNORM_BACKEND must be unset or 'cute_dsl', got "
            f"{_rmsnorm_backend!r}"
        )


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply RMSNorm with one platform-independent call contract."""
    if _platform.is_amd:
        if residual is not None:
            if out is not None:
                raise ValueError("fused add rmsnorm does not support out")
            return triton_rmsnorm(
                x,
                weight,
                eps,
                residual=residual,
            )
        return triton_rmsnorm(
            x,
            weight,
            eps,
            out=out,
        )
    if _platform.is_nvidia and residual is not None:
        if out is not None:
            raise ValueError("fused_add_rmsnorm does not support out")
        _fused_add_rmsnorm(
            x,
            residual,
            weight,
            eps,
        )
        return x, residual
    if _platform.is_nvidia:
        return _rmsnorm(x, weight, eps, out=out)
    if residual is not None:
        if out is not None:
            raise ValueError("rmsnorm does not support residual and out together")
        return _rmsnorm(x, weight, eps, residual=residual)
    return _rmsnorm(x, weight, eps, out=out)


def gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply Gemma RMSNorm (multiplier ``1 + weight``) over the last dimension
    through kernel selection.

    Args:
        x: GPU input shaped ``[..., hidden_size]``.
        weight: Gemma checkpoint weight offset shaped ``[hidden_size]``.
        eps: Epsilon added to the mean of squares.
        residual: Optional ``x``-shaped residual stream. When given, the FP32
            sum ``x + residual`` is normalized and its rounded copy becomes the
            new residual; both results are written in place where the layouts
            allow (dense rows), as FlashInfer's ``gemma_fused_add_rmsnorm`` does.

    Returns:
        The normalized tensor, or ``(normalized, new_residual)`` with ``residual``.
    """
    kernel = select_kernel(
        "layernorm",
        "gemma_rmsnorm",
        format_signature(x=dense_tensor_format(x.dtype)),
    )
    return kernel(x, weight, eps, residual)


def qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    *,
    weight_offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the platform per-head Q/K RMSNorm implementation; heads scale by
    ``weight_offset + weight`` (1.0 for Gemma-style weights), formed in fp32
    except on Ascend, which rounds it to the weight dtype."""
    return _qk_rmsnorm(q, k, q_weight, k_weight, eps, weight_offset=weight_offset)


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int | None,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Gemma RMSNorm independently to last-dimension groups.

    Args:
        x: GPU input shaped ``[..., width]``.
        weight: Gemma checkpoint weight offset shaped ``[width]``; the
            effective multiplier is ``1 + weight``.
        group_size: Elements sharing one variance statistic. ``None`` means
            the full last dimension.
        eps: Epsilon added before reciprocal square root.
        out: Optional contiguous output matching ``x``.

    Returns:
        Normalized tensor matching ``x`` shape and dtype.
    """
    if not x.is_cuda:
        raise ValueError("grouped_gemma_rmsnorm requires GPU tensors")
    width = int(x.shape[-1])
    effective_group_size = width if group_size is None else int(group_size)
    return _grouped_gemma_rmsnorm(x, weight, effective_group_size, eps, out=out)


def grouped_rmsnorm(
    x: torch.Tensor,
    group_size: int,
    eps: float,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Apply weight-free RMSNorm to contiguous groups of the last dimension.

    Args:
        x: GPU input shaped ``[..., width]``.
        group_size: Number of contiguous values sharing one RMS statistic.
        eps: Epsilon added before reciprocal square root.
        out: Optional contiguous output matching ``x``; may alias ``x``.

    Returns:
        Normalized tensor matching ``x`` shape and dtype.
    """
    if not x.is_cuda:
        raise ValueError("grouped_rmsnorm requires GPU tensors")
    return _grouped_rmsnorm(x, int(group_size), eps, out=out)


def nextn_input_rmsnorm(
    embed_weight: torch.Tensor,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor | None,
    hidden_states: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    column_start: int,
    width: int,
) -> torch.Tensor:
    """A column window of a NextN (MTP) layer's ``eh_proj`` input.

    Row ``t`` of the whole input is ``[enorm(e_t) | hnorm(hidden_t)]``, where
    ``e_t`` is ``embed_weight[input_ids[t]]`` (``embed_weight[t]`` without
    ids), zero where ``positions[t] == 0`` when ``positions`` is given; this returns its columns
    ``[column_start, column_start + width)`` in one launch, bit-identical to
    the gather, the two ``rmsnorm`` calls and their concatenation.

    Args:
        embed_weight: The whole ``[vocab, hidden]`` embedding table, or with
            ``input_ids`` None the rows' ``[rows, hidden]`` embeddings (such
            as a vocab-parallel lookup's reduced rows).
        input_ids: ``[rows]`` token ids, or None.
        positions: ``[rows]`` positions, or None for no mask.
        hidden_states: ``[rows, hidden]`` target hidden states.
        enorm_weight: ``[hidden]`` embedding norm weight.
        hnorm_weight: ``[hidden]`` hidden-state norm weight.
        eps: Epsilon of both norms.
        column_start: First column of the window.
        width: Window width.

    Returns:
        ``[rows, width]`` contiguous tensor in ``hidden_states``' dtype.
    """
    if not hidden_states.is_cuda:
        raise ValueError("nextn_input_rmsnorm requires GPU tensors")
    return _nextn_input_rmsnorm(
        embed_weight,
        input_ids,
        positions,
        hidden_states,
        enorm_weight,
        hnorm_weight,
        eps,
        column_start=column_start,
        width=width,
    )


def gated_residual_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
    *,
    preload_residual: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inject a sublayer output and normalize each updated residual branch.

    One CTA computes both outputs for one token and branch. The updated
    residual is rounded to the input dtype before computing RMS statistics,
    matching a standalone combine followed by grouped Gemma RMSNorm.

    Args:
        block_output: GPU sublayer output shaped ``[..., hidden_size]``.
        residual: GPU residual streams shaped ``[..., hc_count * hidden_size]``.
        inject_logits: Per-branch gate logits shaped ``[..., hc_count]``.
            The injection multiplier is ``2 * sigmoid(inject_logits)``.
        weight: Gemma weight offsets shaped ``[hc_count * hidden_size]`` or
            ``[hidden_size]`` for weights shared across branches. The effective
            norm multiplier is ``1 + weight``.
        hc_count: Number of residual branches, greater than one.
        hidden_size: Width of one branch and the RMS reduction size.
        eps: Epsilon added to the per-branch mean square.
        preload_residual: Whether residual and weight are already visible before
            the current PDL producer starts. If true, load both before the PDL
            wait; block output and injection logits are always read after it.

    Returns:
        Updated residual and normalized residual, both matching the residual
        shape and dtype. Inputs are left unchanged.
    """
    if not residual.is_cuda:
        raise ValueError("gated_residual_combine_norm requires GPU tensors")
    if hc_count <= 1 or hidden_size <= 0:
        raise ValueError("hc_count must exceed one and hidden_size must be positive")
    if residual.ndim < 1 or residual.shape[-1] != hc_count * hidden_size:
        raise ValueError("residual last dimension must equal hc_count * hidden_size")
    return _gated_residual_combine_norm(
        block_output,
        residual,
        inject_logits,
        weight,
        hidden_size,
        eps,
        preload_residual,
    )


def gated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor | None,
    *,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    sigmoid_gate: bool,
    fp8_scale: torch.Tensor | None,
    weights_independent: bool,
) -> torch.Tensor:
    """Apply gated RMSNorm over groups of the last dimension through kernel selection.

    Args:
        x: GPU input shaped ``[..., width]``.
        weight: Norm weight shaped ``[width]``, or ``[group_size]`` shared by
            every group.
        z: Gate input shaped like ``x`` (unit inner stride, any row stride),
            or ``None`` for a plain grouped RMSNorm.
        eps: Epsilon added to each group's mean square.
        group_size: Features sharing one RMS statistic; ``None`` means the
            whole last dimension.
        norm_before_gate: ``norm(x) * gate(z)``; otherwise
            ``norm(x * gate(z))``.
        sigmoid_gate: Gate with ``sigmoid(z)``; otherwise ``silu(z)``.
        fp8_scale: Static FP8 scale of the consumer: the output is quantized
            to ``float8_e4m3fn`` with it. ``None`` keeps x's dtype.
        weights_independent: The weight is visible before the preceding PDL
            producer starts, so a PDL launch may load it before its wait.
            Pass False for producer-written weights.

    Returns:
        The normalized tensor, shaped like ``x``.
    """
    group = x.shape[-1] if group_size is None else int(group_size)
    kernel = select_kernel(
        "layernorm",
        "gated_rmsnorm",
        format_signature(x=dense_tensor_format(x.dtype)),
        traits={"group_size": group, "fp8_out": fp8_scale is not None},
    )
    return kernel(
        x,
        weight,
        z,
        eps,
        group,
        norm_before_gate,
        sigmoid_gate,
        fp8_scale,
        weights_independent,
    )


__all__ = [
    "add_rmsnorm",
    "affine_rmsnorm",
    "gated_residual_combine_norm",
    "gated_rmsnorm",
    "gemma_rmsnorm",
    "grouped_gemma_rmsnorm",
    "grouped_rmsnorm",
    "nextn_input_rmsnorm",
    "nvfp4_copy_supported",
    "qk_rmsnorm",
    "reference_rmsnorm",
    "rmsnorm",
    "weightless_qk_rmsnorm",
    "weightless_rmsnorm",
    "weightless_rmsnorm_gated_sigmoid",
]
