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

"""Residual add + Gemma RMSNorm into a CTA's MXFP4 activation (RDNA4).

Every CTA needs the whole normalized row as its next GEMV's input, and the
row is small, so every CTA computes the norm itself instead of waiting on a
norm stage: it sums the addend and the residual in FP32, normalizes with
``1 + weight`` and rounds to BF16 (the regular ``gemma_rmsnorm``), then
quantizes the row to MXFP4 into LDS. The new residual (the BF16-rounded sum)
is published by the CTAs that own its slices.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mx

# MXFP4 groups of a padded hidden row (up to 8192 values).
GROUPS = gl.constexpr(256)


@gluon.constexpr_function
def row_layout(num_warps):
    """A hidden row as ``[GROUPS, 4, 8]``: half an MXFP4 group per thread, so
    a CTA's threads cover the row once."""
    return gl.BlockedLayout([1, 2, 8], [16, 2, 1], [num_warps, 1, 1], [2, 1, 0])


@gluon.jit
def row_index(H: gl.constexpr):
    """``(index, valid)`` of a row of ``H`` values (a multiple of 32) in
    :func:`row_layout`: element indices with groups clamped to the row, so a
    thread's 32 values stay contiguous, and whether each is in it."""
    layout: gl.constexpr = row_layout(gl.num_warps())
    g = gl.arange(0, GROUPS, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    w = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, layout)))
    i = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    inner = w[None, :, None] * 8 + i[None, None, :]
    e = gl.minimum(g, H // 32 - 1)[:, None, None] * 32 + inner
    return e, (g < H // 32)[:, None, None] & (inner < 32)


@gluon.jit
def load_row(mb, flags: gl.constexpr, row, H: gl.constexpr):
    """The BF16 row of ``H`` values at ``row`` as FP32 in :func:`row_layout`
    (zero past ``H``), once the ``H / 32`` flags of region ``flags`` carry
    this launch's tag (``mx.put_row_bf16``)."""
    lanes: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    task = gl.minimum(gl.arange(0, 32 * gl.num_warps(), lanes), H // 32 - 1)
    mb.poll(flags, task, sem="acquire")
    index, valid = row_index(H)
    return gl.load(row + index, mask=valid, other=0.0).to(gl.float32)


@gluon.jit
def load_weight(weight, H: gl.constexpr):
    """``1 + weight`` of a Gemma RMS norm of ``H`` values in :func:`row_layout`."""
    index, _ = row_index(H)
    return 1.0 + gl.load(weight + index).to(gl.float32)


@gluon.jit
def add_gemma_rmsnorm(x, residual, weight, eps, act, row, H: gl.constexpr, w=None):
    """Normalize ``x + residual`` into row ``row`` of ``act`` as MXFP4.

    Args:
        x, residual: FP32 rows of ``H`` values in :func:`row_layout`, zero
            past ``H``.
        weight: The norm's BF16 ``[H]`` weight.
        eps: The norm's epsilon.
        act: The CTA's ``mx.Activation``; its row ``row`` is overwritten.
        row: The launch row to write.
        H: The row's values.
        w: :func:`load_weight`'s result when the caller issued that load
            earlier.

    Returns:
        The BF16-rounded ``x + residual`` (the new residual). The normalized
        row goes to ``act`` only.
    """
    index, valid = row_index(H)
    total = x + residual
    rstd = gl.rsqrt(gl.sum(gl.sum(gl.sum(total * total, 2), 1), 0) / H + eps)
    if w is None:
        w = load_weight(weight, H)
    normed = gl.where(valid, (total * rstd * w).to(gl.bfloat16).to(gl.float32), 0.0)
    words, scales = mx.quantize(normed)
    chunks: gl.constexpr = GROUPS // mx.CHUNK_GROUPS
    gl.barrier()
    act.store(
        row,
        0,
        gl.reshape(words, [chunks, mx.CHUNK_GROUPS, 4]),
        gl.reshape(scales, [chunks, mx.CHUNK_GROUPS]),
    )
    gl.barrier()
    return total.to(gl.bfloat16)


__all__ = [
    "GROUPS",
    "add_gemma_rmsnorm",
    "load_row",
    "load_weight",
    "row_index",
    "row_layout",
]
