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

"""Portable Triton kernels next to the decode monokernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# Rows of one launch of the fused MTP draft input: a decode step's rows (the
# draft's first step of 4 requests verifies 4 x 4 rows).
MTP_FUSE_INPUTS_MAX_ROWS = 16
# Rows up to which a program owns 16 output columns. Past them it owns 32.
_NARROW_ROWS = 8
# Hidden columns a program reads per MFMA operand. 512 beats 256 cold (fewer,
# longer weight runs).
_K_TILE = 512
# K steps a program holds at once: the one it multiplies and the next one's
# loads. A backend that stages a step in the block's shared memory holds, per
# step, 2 bytes x _K_TILE x (49 + 2 columns): 3 [16, K] rows, 1 [K] weight and
# 2 [K, columns] weights, all BF16; with the 2 normalized [16, K] operands that
# is 148,480 bytes at 32 columns. Backends default to different depths, and at
# 3 the 32-column program needs 264,192 bytes, past the 232,448 an NVIDIA block gets.
_STAGES = 2
# Rows of one 16-row MFMA tile: 4 streams of each.
_TILE_ROWS = 4
_STREAMS = 4  # hyper-connection streams of the hidden row


@triton.jit
def _qwen4_exp_mtp_fuse_inputs_kernel(
    ids,
    emb,
    emb_stride,
    hidden,
    hidden_stride,
    norm_e,
    norm_h,
    w_e,
    w_h,
    out,
    out_stride,
    rows,
    EPS: tl.constexpr,
    H: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Columns ``BN program_id(0) ..`` of 4 rows' MTP draft input.

    A program owns one 16-row MFMA tile: MFMA row ``m`` is stream ``m // 4``
    of row ``4 program_id(1) + m % 4``. Rows at or past ``rows`` are
    padding. Each row's sums and products do not depend on ``rows``, on
    the rows it shares a tile with or on ``BN``, so a row's result equals
    its one-row launch.
    """
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.arange(0, 16)
    r = tl.program_id(1) * 4 + m % 4
    s = m // 4
    live = r < rows
    token = tl.load(ids + r, mask=live, other=0).to(tl.int64)
    e_row = emb + token * emb_stride
    h_row = hidden + r.to(tl.int64) * hidden_stride + s * H
    kk = tl.arange(0, BK)

    # The rows' sums of squares: the embedding row, and each stream's part
    # of the hidden row (its norm spans all 4 streams).
    sum_e = tl.zeros([16], tl.float32)
    sum_h = tl.zeros([16], tl.float32)
    for k0 in range(0, H, BK):
        k = k0 + kk
        xe = tl.load(e_row[:, None] + k[None, :], mask=live[:, None], other=0.0)
        xh = tl.load(h_row[:, None] + k[None, :], mask=live[:, None], other=0.0)
        xe = xe.to(tl.float32)
        xh = xh.to(tl.float32)
        sum_e += tl.sum(xe * xe, 1)
        sum_h += tl.sum(xh * xh, 1)
    # Each row's total over its 4 streams, back on all 4 of its MFMA rows.
    per_row = tl.sum(tl.reshape(sum_h, [4, 4]), 0)
    total_h = tl.reshape(tl.broadcast_to(per_row[None, :], [4, 4]), [16])
    inv_e = tl.rsqrt(sum_e * (1.0 / H) + EPS)
    inv_h = tl.rsqrt(total_h * (1.0 / (4 * H)) + EPS)

    # Gemma RMSNorm (FP32 rows times rsqrt, times the FP32 1 + weight, one
    # BF16 cast), then the two BF16 linears with FP32 accumulation.
    acc_e = tl.zeros([16, BN], tl.float32)
    acc_h = tl.zeros([16, BN], tl.float32)
    for k0 in range(0, H, BK):
        k = k0 + kk
        xe = tl.load(e_row[:, None] + k[None, :], mask=live[:, None], other=0.0)
        xh = tl.load(h_row[:, None] + k[None, :], mask=live[:, None], other=0.0)
        ge = 1.0 + tl.load(norm_e + k).to(tl.float32)
        gh = 1.0 + tl.load(norm_h + s[:, None] * H + k[None, :]).to(tl.float32)
        xe = ((xe.to(tl.float32) * inv_e[:, None]) * ge[None, :]).to(tl.bfloat16)
        xh = ((xh.to(tl.float32) * inv_h[:, None]) * gh).to(tl.bfloat16)
        we = tl.load(w_e + n[None, :] * H + k[:, None])
        wh = tl.load(w_h + n[None, :] * H + k[:, None])
        acc_e = tl.dot(xe, we, acc_e)
        acc_h = tl.dot(xh, wh, acc_h)
    # Each linear's output is BF16; their sum rounds once more.
    y = acc_h.to(tl.bfloat16).to(tl.float32) + acc_e.to(tl.bfloat16).to(tl.float32)
    dst = out + r.to(tl.int64)[:, None] * out_stride + s[:, None] * H + n[None, :]
    tl.store(dst, y.to(tl.bfloat16), mask=live[:, None])


@register_kernel(
    "monokernel",
    "qwen4_exp_mtp_fuse_inputs",
    name="triton_qwen4_exp_mtp_fuse_inputs",
    solution="triton",
    signatures=format_signatures("hidden", "dense", {torch.bfloat16}),
    priority=Priority.PORTABLE,
    traits={"rows": frozenset(range(1, MTP_FUSE_INPUTS_MAX_ROWS + 1))},
)
def triton_qwen4_exp_mtp_fuse_inputs(
    input_ids: torch.Tensor,
    embedding: torch.Tensor,
    hidden: torch.Tensor,
    norm_embedding: torch.Tensor,
    norm_hidden: torch.Tensor,
    fc_embedding: torch.Tensor,
    fc_hidden: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> None:
    """See :func:`tokenspeed_kernel.ops.model.qwen4_exp.monokernel.qwen4_exp_mtp_fuse_inputs`."""
    size = embedding.shape[1]
    rows = input_ids.shape[0]
    if size % _K_TILE != 0:
        raise ValueError(
            f"the fused MTP draft input reads the hidden size in runs of {_K_TILE}, got {size}"
        )
    # One program per column tile and 4-row tile. A program's time is its own
    # instruction chain over K, not the weight bytes, so a second tile costs
    # less as programs of its own than as taller operands. A third tile's
    # programs no longer start with the others (the launch time then follows
    # the program count), so past 2 tiles a program takes 32 columns: half
    # the programs, each normalizing its rows once for twice the columns.
    columns = 16 if rows <= _NARROW_ROWS else 32
    _qwen4_exp_mtp_fuse_inputs_kernel[(size // columns, triton.cdiv(rows, _TILE_ROWS))](
        input_ids,
        embedding,
        embedding.stride(0),
        hidden,
        hidden.stride(0),
        norm_embedding,
        norm_hidden,
        fc_embedding,
        fc_hidden,
        out,
        out.stride(0),
        rows,
        EPS=eps,
        H=size,
        BN=columns,
        BK=_K_TILE,
        num_warps=4,
        num_stages=_STAGES,
    )


__all__ = ["MTP_FUSE_INPUTS_MAX_ROWS", "triton_qwen4_exp_mtp_fuse_inputs"]
