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

"""Kimi-K3's TP8 LM-head vocab shard at 17-64 decode rows on gfx1250."""

from __future__ import annotations

import torch

from .mm import _WARP_BASES_4, _launch_wmma_tdm_dense_tiles

# The TP8 vocab shard (163840 / 8 rows) of the 7168-wide hidden state.
K3_LM_HEAD_SHAPE = (20480, 7168)
# One 64-row tile of 128 columns per program streams each weight row once
# (MI455X, cold weights: 20.6-22.6 us at 17-64 rows, hipBLASLt 28.1-35.0).
# Past 64 rows the tile re-reads the weight per row tile and hipBLASLt wins;
# through 16 rows the decode GEMV already streams it once.
K3_LM_HEAD_ROWS = (17, 64)


def lm_head_rows_supported(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``gluon_lm_head_gfx1250`` takes these operands: 17-64
    contiguous BF16 rows and the contiguous BF16 K3 TP8 vocab-shard weight on
    one device."""
    return (
        hidden.ndim == 2
        and tuple(weight.shape) == K3_LM_HEAD_SHAPE
        and hidden.shape[1] == weight.shape[1]
        and K3_LM_HEAD_ROWS[0] <= hidden.shape[0] <= K3_LM_HEAD_ROWS[1]
        and hidden.dtype == weight.dtype == torch.bfloat16
        and hidden.is_cuda
        and hidden.device == weight.device
        and hidden.is_contiguous()
        and weight.is_contiguous()
    )


def gluon_lm_head_gfx1250(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``hidden @ weight.T`` for the K3 TP8 LM head at 17-64 rows.

    Every logit sums its 7168 products over 128-deep K tiles in order, in
    FP32, rounded once to BF16; hipBLASLt orders the sum otherwise.

    Args:
        hidden: Contiguous BF16 ``[M, 7168]`` rows, 17 <= M <= 64.
        weight: Contiguous BF16 ``[20480, 7168]`` vocab shard.

    Returns:
        The BF16 ``[M, 20480]`` logits.
    """
    if not lm_head_rows_supported(hidden, weight):
        raise ValueError(
            f"the K3 LM head takes 17-64 contiguous BF16 rows of "
            f"{K3_LM_HEAD_SHAPE[1]} and the {K3_LM_HEAD_SHAPE} BF16 weight, got "
            f"{tuple(hidden.shape)} {hidden.dtype} and {tuple(weight.shape)} "
            f"{weight.dtype}"
        )
    out = hidden.new_empty((hidden.shape[0], weight.shape[0]))
    _launch_wmma_tdm_dense_tiles(
        hidden,
        weight,
        out,
        block_m=64,
        block_n=128,
        block_k=128,
        warp_bases=_WARP_BASES_4,
        split_k=1,
        num_buffers=8,
    )
    return out
