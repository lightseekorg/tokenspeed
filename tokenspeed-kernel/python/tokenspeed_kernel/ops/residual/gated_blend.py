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

"""Close one pass of a gated loop and normalize the next layer's input.

A loop pass that entered with rows ``e`` and left with ``x + residual`` blends
the two with one gate per row, ``e + sigmoid(g) * (x + residual - e)``, and the
next layer reads the RMSNorm of the blend. On AMD GPUs one Triton launch gives
the bits of the separate BF16 tensor ops; other devices run those ops.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.layernorm import rmsnorm
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)

__all__ = ["gated_blend_rmsnorm"]

_SIGNATURES = format_signatures("x", "dense", {torch.bfloat16})


@triton.jit
def _bf16(x):
    """Round as the store of an eager BF16 op does."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit(
    do_not_specialize_on_alignment=[
        "x_ptr",
        "residual_ptr",
        "entry_ptr",
        "logits_ptr",
        "blend_ptr",
        "copy_ptr",
        "normed_ptr",
    ],
)
def _gated_blend_rmsnorm_kernel(
    x_ptr,
    residual_ptr,
    entry_ptr,
    logits_ptr,
    weight_ptr,
    blend_ptr,
    copy_ptr,
    normed_ptr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    columns = row * N + offsets
    x = tl.load(x_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    x += tl.load(residual_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    x = _bf16(x)
    if entry_ptr is not None:
        entry = tl.load(entry_ptr + columns, mask=mask, other=0.0).to(tl.float32)
        logit = tl.load(logits_ptr + row).to(tl.float32)
        beta = _bf16(1.0 / (1.0 + tl.exp(-logit)))
        x = _bf16(entry + _bf16(beta * _bf16(x - entry)))
    tl.store(blend_ptr + columns, x, mask=mask)
    tl.store(copy_ptr + columns, x, mask=mask)

    # The arithmetic and the summation order of ops.layernorm's rmsnorm.
    variance = tl.sum(x * x, axis=0) / N
    x *= tl.rsqrt(variance + EPS)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(normed_ptr + columns, x * weight, mask=mask)


def gated_blend_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    entry: torch.Tensor | None,
    logits: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Add ``residual`` to ``x``, blend the sum with ``entry`` and normalize.

    Args:
        x: BF16 ``[rows, hidden]``, dense.
        residual: BF16 rows added to ``x``, shaped like it.
        weight: BF16 ``[hidden]`` RMSNorm weight.
        eps: Epsilon added to the mean of squares.
        entry: BF16 rows the pass started from, shaped like ``x``, or None
            to normalize the sum itself.
        logits: BF16 ``[rows, 1]`` gate logits; given exactly with ``entry``.

    Returns:
        ``(normed, blend, copy)``, new tensors shaped like ``x``. ``copy``
        holds the values of ``blend``: a layer may update its residual in
        place, and the next pass still needs its entry.

    Raises:
        ValueError: A tensor is not what the launch indexes with.
    """
    if x.dim() != 2:
        raise ValueError(f"x must be [rows, hidden], got {tuple(x.shape)}")
    rows, hidden = x.shape
    if (entry is None) != (logits is None):
        raise ValueError("entry and logits must be given together")
    shapes = {"x": (x, x.shape), "residual": (residual, x.shape)}
    shapes["weight"] = (weight, (hidden,))
    if entry is not None:
        shapes["entry"] = (entry, x.shape)
        shapes["logits"] = (logits, (rows, 1))
    for name, (tensor, shape) in shapes.items():
        if (
            tensor.shape != shape
            or tensor.dtype != torch.bfloat16
            or tensor.device != x.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be dense BF16 {tuple(shape)} on {x.device}")
    kernel = select_kernel(
        "residual",
        "gated_blend_rmsnorm",
        format_signature(x=dense_tensor_format(x.dtype)),
        solution=None if x.is_cuda else "torch",
    )
    return kernel(x, residual, weight, eps, entry, logits)


@register_kernel(
    "residual",
    "gated_blend_rmsnorm",
    name="torch_gated_blend_rmsnorm",
    solution="torch",
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def torch_gated_blend_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    entry: torch.Tensor | None,
    logits: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The separate BF16 tensor ops."""
    blend = x + residual
    if entry is not None:
        blend = entry + logits.sigmoid() * (blend - entry)
    if not blend.shape[0]:
        normed = torch.empty_like(blend)
    elif blend.is_cuda:
        normed = rmsnorm(blend, weight, eps)
    else:
        normed = F.rms_norm(blend, weight.shape, weight, eps)
    return normed, blend, blend.clone()


@register_kernel(
    "residual",
    "gated_blend_rmsnorm",
    name="triton_gated_blend_rmsnorm",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"amd"})),
    signatures=_SIGNATURES,
    priority=Priority.PERFORMANT,
)
def triton_gated_blend_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    entry: torch.Tensor | None,
    logits: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The bits of the separate ops in one launch."""
    rows, hidden = x.shape
    normed, blend, copy = (torch.empty_like(x) for _ in range(3))
    if rows:
        _gated_blend_rmsnorm_kernel[(rows,)](
            x,
            residual,
            entry,
            logits,
            weight,
            blend,
            copy,
            normed,
            N=hidden,
            EPS=eps,
            BLOCK=triton.next_power_of_2(hidden),
            num_warps=4,
        )
    return normed, blend, copy
