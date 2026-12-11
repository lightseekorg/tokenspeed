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

"""T-HEAD BF16 and per-channel FP8 GEMMs."""

from __future__ import annotations

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import ScaleFormat, format_signatures
from tokenspeed_kernel.thirdparty.sail import available, fp8_channel_mm

_PPU_15 = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


@register_kernel(
    "gemm",
    "mm",
    name="ppu_mm_fp8_channel",
    solution="ppu",
    capability=_PPU_15,
    signatures=format_signatures(
        ("a", "b"),
        "scaled-fp8",
        {torch.float8_e4m3fn},
        scale=ScaleFormat(storage_dtype=torch.float32, granularity="channel"),
    ),
    traits={
        "a_inner_stride_one": frozenset({True}),
        "a_contiguous": frozenset({True}),
        "b_inner_stride_one": frozenset({False}),
        "b_t_contiguous": frozenset({True}),
        "b_layout": frozenset({"KN"}),
        "out_dtype": frozenset({torch.bfloat16}),
        "out_contiguous": frozenset({True}),
        "has_alpha": frozenset({False}),
        "a_scales_per_row": frozenset({True}),
        "b_scales_per_channel": frozenset({True}),
    },
    features={"cuda_graph"},
    availability=available,
    priority=Priority.PERFORMANT,
)
def ppu_mm_fp8_channel(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    alpha: torch.Tensor | None = None,
    block_size: list[int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply FP8 [M,K] by [K,N], with FP32 row/column dequant scales."""
    if alpha is not None or block_size is not None:
        raise ValueError("PPU per-channel FP8 GEMM takes no alpha or block_size")
    if out_dtype != torch.bfloat16:
        raise ValueError("PPU FP8 GEMM requires BF16 output")
    if not A.is_contiguous() or not B.t().is_contiguous():
        raise ValueError("PPU FP8 GEMM requires row-major A and column-major B")
    m, n = A.shape[0], B.shape[1]
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=A.device)
    elif out.shape != (m, n) or out.dtype != out_dtype or not out.is_contiguous():
        raise ValueError("PPU FP8 GEMM output must be contiguous BF16 [M,N]")
    if m == 0:
        return out
    return fp8_channel_mm(A, B.t(), A_scales.reshape(m, 1), B_scales.reshape(n, 1), out)
