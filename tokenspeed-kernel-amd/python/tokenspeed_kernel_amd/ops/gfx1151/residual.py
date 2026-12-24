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

"""Fuse the BF16 gate expansion and four-way residual mix for RDNA 3.5."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon


def _mix_metadata(grid, kernel, args):
    rows = args["X"].shape[0]
    return {
        "name": kernel.name,
        "flops16": 2 * rows * 8192 * 256,
        "bytes": sum(args[name].nbytes for name in ("X", "W", "H", "Y")),
    }


@gluon.jit(launch_metadata=_mix_metadata, do_not_specialize=["rows"])
def gluon_hyperconnection_mix_gfx1151(X, W, H, Y, rows):
    WM: gl.constexpr = gl.amd.AMDWMMALayout(1, False, [])
    WL: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [1, 1], [1, 0])
    XL: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [1, 1], [1, 0])
    A: gl.constexpr = gl.DotOperandLayout(0, WM, 16)
    B: gl.constexpr = gl.DotOperandLayout(1, WM, 16)
    i = gl.arange(0, 16, layout=gl.SliceLayout(1, XL))
    a = gl.arange(0, 128, layout=gl.SliceLayout(0, XL))
    n = gl.arange(0, 16, layout=gl.SliceLayout(1, WL))
    b = gl.arange(0, 128, layout=gl.SliceLayout(0, WL))
    j = gl.arange(0, 16, layout=gl.SliceLayout(1, WM))
    r = gl.arange(0, 16, layout=gl.SliceLayout(0, WM))
    # Each wave owns the same 16 consecutive features in all four branches.
    pid = gl.program_id(0)
    cols = pid * 16 + j[:, None]
    src = X + gl.where(i < rows, i, 0)[:, None] * 256 + a[None, :]
    mixed = gl.full((16, 16), 0.0, gl.float32, WM)
    for branch in gl.static_range(4):
        base = W + (branch * 2048 + pid * 16 + n[:, None]) * 256 + b[None, :]
        dot = gl.full((16, 16), 0.0, gl.float32, WM)
        # Match the K order of the BF16 library projection on gfx1151.
        for tile in gl.static_range(2):
            step = ((pid + tile) & 1) * 128
            weight = gl.convert_layout(gl.load(base + step), A)
            x = gl.convert_layout(gl.permute(gl.load(src + step), (1, 0)), B)
            dot = gl.amd.rdna3.wmma(weight, x, dot)
        # Keep the GEMM output rounding before sigmoid and mix in branch order.
        gate = dot.to(gl.bfloat16).to(gl.float32)
        h = gl.load(
            H + r[None, :] * 8192 + branch * 2048 + cols, r[None, :] < rows, 0.0
        )
        mixed += (1.0 / (1.0 + gl.exp(-gate))) * h.to(gl.float32)
    gl.store(Y + r[None, :] * 2048 + cols, mixed * 0.25, mask=r[None, :] < rows)


def launch_gluon_hyperconnection_mix_gfx1151(
    activated: torch.Tensor, up_weight: torch.Tensor, normalized: torch.Tensor
) -> torch.Tensor:
    """Expand 256 gates per row and combine four 2048-wide residual streams."""
    rows = normalized.shape[0]
    # One 16-row tile. All element offsets fit in the fixed 8192 x 256 weight.
    if (
        not 1 <= rows <= 16
        or normalized.shape != (rows, 8192)
        or activated.shape != (rows, 256)
        or up_weight.shape != (8192, 256)
        or any(
            not t.is_cuda
            or t.device != normalized.device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            for t in (activated, up_weight, normalized)
        )
    ):
        raise ValueError("Expected contiguous gfx1151 BF16 HC4 decode inputs")
    out = normalized.new_empty((rows, 2048))
    gluon_hyperconnection_mix_gfx1151[(128,)](
        activated, up_weight, normalized, out, rows, num_warps=1, num_stages=1
    )
    return out
