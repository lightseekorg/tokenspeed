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

"""Portable CSR chain verifier with bounded vocabulary scratch per program."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@triton.jit
def _packed_chain_from_row_decisions(
    RowToken,
    RowAccept,
    Candidates,
    Indptr,
    Predict,
    Indices,
    Lengths,
    W: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    start = tl.load(Indptr + req).to(tl.int64)
    end = tl.load(Indptr + req + 1).to(tl.int64)
    length = tl.full((), 0, tl.int32)
    stopped = False
    for col in range(W):
        row = start + col
        if row < end and not stopped:
            token = tl.load(RowToken + row)
            draft = tl.load(
                Candidates + req * W + col + 1, mask=row + 1 < end, other=-1
            )
            if RowAccept is None:
                accept = token == draft
            else:
                accept = tl.load(RowAccept + row) != 0
            accept = accept & (row + 1 < end)
            tl.store(Predict + req * W + col, tl.where(accept, draft, token))
            tl.store(Indices + req * W + col, req * W + col)
            length += 1
            stopped = not accept
        else:
            tl.store(Predict + req * W + col, 0)
            tl.store(Indices + req * W + col, -1)
    tl.store(Lengths + req, length)


def packed_chain_from_row_decisions(
    row_token,
    row_accept,
    candidates,
    indptr,
    predict,
    indices,
    lengths,
):
    """Commit a CSR prefix using the native per-row decisions and fixed output ABI."""
    _packed_chain_from_row_decisions[(candidates.shape[0],)](
        row_token,
        row_accept,
        candidates,
        indptr,
        predict,
        indices,
        lengths,
        W=candidates.shape[1],
    )


@triton.jit(do_not_specialize=["index_stride", "token_stride", "token_col_stride"])
def _proposal_row_maxima(
    Q,
    Slots,
    Out,
    Tokens,
    Selected,
    token_stride,
    token_col_stride,
    slot_stride,
    row_stride,
    vocab_stride,
    index_stride,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    READ_SELECTED: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    step = tl.program_id(1)
    tile = tl.program_id(2)
    slot = tl.load(Slots + req * index_stride).to(tl.int64)
    ids = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        Q
        + slot * slot_stride
        + step.to(tl.int64) * row_stride
        + ids.to(tl.int64) * vocab_stride,
        ids < VOCAB,
        other=-float("inf"),
    )
    if READ_SELECTED and tile == 0:
        token = tl.load(
            Tokens + req * token_stride + step.to(tl.int64) * token_col_stride
        ).to(tl.int64)
        selected = tl.load(
            Q
            + slot * slot_stride
            + step.to(tl.int64) * row_stride
            + token * vocab_stride,
            (token >= 0) & (token < VOCAB),
            other=0.0,
        )
        tl.store(Selected + req * WIDTH + step, selected)
    # Torch amax propagates NaN, including malformed proposal rows.
    maximum = tl.max(values, 0)
    maximum = tl.where(
        tl.sum((values != values).to(tl.int32), 0) > 0, float("nan"), maximum
    )
    tl.store(Out + (req * WIDTH + step) * tl.cdiv(VOCAB, BLOCK) + tile, maximum)


@register_kernel(
    "sampling",
    "proposal_row_maxima",
    name="triton_proposal_row_maxima",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("q", "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_proposal_row_maxima(q, slots, tokens=None):
    """Reduce selected [slot,step,vocabulary] rows without copying their laws."""
    batch, width, vocab = slots.numel(), q.shape[1] - 1, q.shape[2]
    block = 4096
    tiles = triton.cdiv(vocab, block)
    partial = q.new_empty((batch, width, tiles))
    selected = q.new_empty((batch, width)) if tokens is not None else None
    _proposal_row_maxima[(batch, width, tiles)](
        q,
        slots,
        partial,
        tokens,
        selected,
        tokens.stride(0) if tokens is not None else 0,
        tokens.stride(1) if tokens is not None else 0,
        *q.stride(),
        slots.stride(0),
        VOCAB=vocab,
        WIDTH=width,
        BLOCK=block,
        READ_SELECTED=tokens is not None,
    )
    maxima = partial.amax(-1)
    return maxima if tokens is None else (maxima, selected)
