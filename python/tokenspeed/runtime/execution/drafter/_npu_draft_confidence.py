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

# SPDX-License-Identifier: MIT
"""Compact confidence of greedy draft tokens; no proposal law or RNG changes.

Use the existing greedy head's global peak/id. Sum exp(z - peak) excluding
that exact id, using the Ascend sampler's 1024-column partial-reduction layout.
Only tile registers are FP32; no full-vocabulary FP32/probability tensor exists.
"""

import os

import torch

from tokenspeed.runtime.utils.triton import tl, triton


@triton.jit
def _excluded_partials(
    logits,
    peaks,
    ids,
    partials,
    ROW: tl.constexpr,
    PART: tl.constexpr,
    VOCAB: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    col = block * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(logits + row * ROW + col, col < VOCAB, other=-float("inf"))
    peak = tl.load(peaks + row)
    chosen = tl.load(ids + row).to(tl.int32)
    mass = tl.exp(value.to(tl.float32) - peak.to(tl.float32))
    mass = tl.where((col < VOCAB) & (START + col != chosen), mass, 0.0)
    tl.store(partials + row * PART + block, tl.sum(mass, 0))


@triton.jit
def _sum_partials(
    partials, result, PART: tl.constexpr, N: tl.constexpr, PAD: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, PAD)
    value = tl.load(partials + row * PART + col, col < N, other=0.0)
    tl.store(result + row, tl.sum(value, 0))


@triton.jit
def _excluded_row(
    logits,
    peaks,
    ids,
    result,
    ROW: tl.constexpr,
    VOCAB: tl.constexpr,
    START: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program reads one local-vocabulary row once and writes its E.

    A scalar accumulator avoids a [rows, vocabulary_blocks] intermediate.
    The loop follows the persistent-loop pattern already used by Ascend DSA.
    Only the exact globally selected ID is excluded; tied peaks still count.
    """
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    peak = tl.load(peaks + row).to(tl.float32)
    chosen = tl.load(ids + row).to(tl.int32)
    total = tl.full((), 0.0, tl.float32)
    begin = 0
    while begin < VOCAB:
        col = begin + lane
        value = tl.load(logits + row * ROW + col, col < VOCAB, other=-float("inf")).to(
            tl.float32
        )
        mass = tl.exp(value - peak)
        mass = tl.where((col < VOCAB) & (START + col != chosen), mass, 0.0)
        total += tl.sum(mass, 0)
        begin += BLOCK
    tl.store(result + row, total)


@triton.jit(do_not_specialize=["ROWS"])
def _normalize(excluded, out, ROWS, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mass = tl.load(excluded + row, row < ROWS, other=0.0)
    inverse = 1.0 / (1.0 + mass)
    tl.store(out + row * 3, inverse, row < ROWS)
    tl.store(out + row * 3 + 1, inverse, row < ROWS)
    tl.store(out + row * 3 + 2, mass * inverse, row < ROWS)


class NpuDraftConfidence:
    """Scratch is allocated once before any serving graph capture."""

    def __init__(
        self,
        max_rows,
        vocab_columns,
        device,
        *,
        scale=None,
        softcap=None,
        reduction=None,
        row_block=None
    ):
        self.vocab_columns = int(vocab_columns)
        self.blocks = triton.cdiv(self.vocab_columns, 1024)
        self.scale = 1.0 if scale is None else float(scale)
        self.softcap = 0.0 if softcap is None else float(softcap)
        # Ascend packed LM head projection uses neither transform.
        # Do not silently extend this reducer to unvalidated rounding rules.
        if self.scale != 1.0 or self.softcap != 0.0:
            raise ValueError(
                "Compact Ascend confidence requires unscaled, uncapped logits"
            )
        # Resolve once before graph capture. The accepted 441db96 implementation
        # remains the default until the opt-in row kernel passes device gates.
        self.reduction = (
            reduction
            if reduction is not None
            else os.environ.get("TOKENSPEED_NPU_DRAFT_CONFIDENCE_REDUCTION", "partial")
        )
        self.row_block = int(
            row_block
            if row_block is not None
            else os.environ.get("TOKENSPEED_NPU_DRAFT_CONFIDENCE_ROW_BLOCK", "4096")
        )
        if self.reduction not in ("partial", "row"):
            raise ValueError("Draft confidence reduction must be partial or row")
        if self.row_block not in (2048, 4096):
            raise ValueError("Draft confidence row block must be 2048 or 4096")
        self.partials = (
            torch.empty((max_rows, self.blocks), dtype=torch.float32, device=device)
            if self.reduction == "partial"
            else None
        )
        self.excluded = torch.empty(max_rows, dtype=torch.float32, device=device)

    def local_excluded(self, logits, peaks, ids, vocab_start):
        rows, columns = logits.shape
        if not 0 <= vocab_start <= 2**31 - 1 - columns:
            raise ValueError("Compact confidence vocabulary must fit int32 token IDs")
        if (
            columns != self.vocab_columns
            or rows > self.excluded.numel()
            or logits.stride(1) != 1
        ):
            raise ValueError("Draft confidence exceeds its declared head workspace")
        if rows:
            if self.reduction == "row":
                _excluded_row[(rows,)](
                    logits,
                    peaks,
                    ids,
                    self.excluded,
                    ROW=logits.stride(0),
                    VOCAB=columns,
                    START=vocab_start,
                    BLOCK=self.row_block,
                    num_warps=4,
                )
            else:
                _excluded_partials[(rows, self.blocks)](
                    logits,
                    peaks,
                    ids,
                    self.partials,
                    ROW=logits.stride(0),
                    PART=self.partials.stride(0),
                    VOCAB=columns,
                    START=vocab_start,
                    BLOCK=1024,
                    num_warps=4,
                )
                _sum_partials[(rows,)](
                    self.partials,
                    self.excluded,
                    PART=self.partials.stride(0),
                    N=self.blocks,
                    PAD=triton.next_power_of_2(self.blocks),
                    num_warps=1,
                )
        return self.excluded[:rows]

    @staticmethod
    def normalize(excluded, out):
        if excluded.numel():
            _normalize[(triton.cdiv(excluded.numel(), 128),)](
                excluded,
                out,
                ROWS=excluded.numel(),
                BLOCK=128,
                num_warps=1,
            )
