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

"""T-HEAD per-token FP8 quantization and channelwise projections."""

from __future__ import annotations

import torch
from tokenspeed_kernel_ppu.thirdparty.sail import get_deep_gemm


def token_quantization_warps(x: torch.Tensor) -> int | None:
    """Return the tuned warp count or None to keep the portable launch."""
    if (
        x.shape[1] != 2048
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
    ):
        return None
    # With enough aligned rows, vector loads let one warp handle the reduction.
    return 1 if x.shape[0] >= 4096 else 4


def ppu_mm_fp8_channel(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scales: torch.Tensor,
    B_scales: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    workspace_region,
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
    deep_gemm = get_deep_gemm(A.device.index, workspace_region=workspace_region)
    deep_gemm.fp8_gemm_nt(
        (A, A_scales.reshape(m, 1)), (B.t(), B_scales.reshape(n, 1)), out
    )
    return out
