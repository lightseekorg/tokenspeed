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

"""One-wave, original-layout BF16 decode projections for RDNA 3.5."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon


def _projection_metadata(grid, kernel, args):
    m, k = args["X"].shape
    n = args["W"].shape[0]
    return {
        "name": kernel.name,
        "flops16": 2 * m * n * k,
        "bytes": 2 * (m * k + n * k + m * n),
    }


@gluon.jit(launch_metadata=_projection_metadata, do_not_specialize=["M"])
def gluon_mm_bf16_decode_gfx1151(X, W, Y, M, N: gl.constexpr):
    K: gl.constexpr = 2048
    BK: gl.constexpr = 128
    WM: gl.constexpr = gl.amd.AMDWMMALayout(1, False, [])
    WL: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [1, 1], [1, 0])
    XL: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [1, 1], [1, 0])
    WA: gl.constexpr = gl.DotOperandLayout(0, WM, 16)
    XB: gl.constexpr = gl.DotOperandLayout(1, WM, 16)
    i = gl.arange(0, 16, layout=gl.SliceLayout(1, XL))
    a = gl.arange(0, BK, layout=gl.SliceLayout(0, XL))
    n = gl.arange(0, 16, layout=gl.SliceLayout(1, WL))
    b = gl.arange(0, BK, layout=gl.SliceLayout(0, WL))
    j = gl.arange(0, 16, layout=gl.SliceLayout(1, WM))
    c = gl.arange(0, 16, layout=gl.SliceLayout(0, WM))
    pid = gl.program_id(0)
    first = pid * 16
    base = W + first.to(gl.int64) * K + (n[:, None] * K + b[None, :])
    acc = gl.full((16, 16), 0.0, gl.float32, WM)
    # Stagger the first K block as in the measured library solution. Rotate
    # full tiles only, preserving the same FP32 WMMA accumulation sequence.
    start = (pid * BK) & (K - 1)
    w = gl.load(base + start)
    x = gl.load(X + (i & (M - 1))[:, None] * K + start + a[None, :])
    for r in range(BK, K, BK):
        step = (start + r) & (K - 1)
        w_next = gl.load(base + step)
        # Share one or two actual rows across the 16 logical columns of W @ X.T.
        lo = gl.load(X + step + a)
        hi = gl.load(X + (M - 1) * K + step + a)
        x_next = gl.where((i[:, None] & (M - 1)) != 0, hi[None, :], lo[None, :])
        lhs = gl.convert_layout(w, WA)
        rhs = gl.convert_layout(gl.permute(x, (1, 0)), XB)
        acc = gl.amd.rdna3.wmma(lhs, rhs, acc)
        w = w_next
        x = x_next
    lhs = gl.convert_layout(w, WA)
    rhs = gl.convert_layout(gl.permute(x, (1, 0)), XB)
    acc = gl.amd.rdna3.wmma(lhs, rhs, acc)
    gl.store(Y + c[None, :] * N + first + j[:, None], acc, mask=c[None, :] < M)


def launch_gluon_mm_bf16_decode_gfx1151(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None
) -> torch.Tensor:
    """Project contiguous BF16 rows onto the measured GDN or vocabulary width."""
    m, k = x.shape
    n, wk = weight.shape
    if (
        m not in (1, 2)
        or k != 2048
        or wk != k
        or n not in (12352, 248320)
        or (out is not None and out.shape != (m, n))
        or any(
            not t.is_contiguous()
            or not t.is_cuda
            or t.device != x.device
            or t.dtype != torch.bfloat16
            or t.data_ptr() % 32
            for t in (x, weight, out)
            if t is not None
        )
    ):
        raise ValueError("Expected contiguous, aligned BF16 decode operands")
    if out is None:
        out = x.new_empty((m, n))
    gluon_mm_bf16_decode_gfx1151[(n // 16,)](
        x, weight, out, m, n, num_warps=1, num_stages=1, waves_per_eu=2
    )
    return out
