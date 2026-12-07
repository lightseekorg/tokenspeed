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

"""One launch per round of DSpark's greedy proposal walk.

A round proposes block position k from the hoisted base logits of position
k-1 plus the Markov bias of the token proposed at k-1. Each rank packs its
vocab shard's best logit and token id into one int64 per row, so a single
all-gather of those words, or an all-reduce MAX of them, lets every rank, in
the next round's launch, decode the winner that the walk then conditions on.
The words order by BF16 logit, then by lower token id, as the reference's
first-index max does.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.utils.triton import tl, triton

_BLOCK_V = 64
# On CDNA5 64-row tiles take twice the vocab columns per program: half the
# programs, each reading the tile's 64 embedding rows (48 rows, five rank-512
# rounds on MI455X: 64.4 -> 38.5 us). Each logit's K steps are unchanged.
_WIDE_ROWS_BLOCK_V = 128
# On CDNA5 16-row tiles (a few requests) run unpipelined at two waves per SIMD
# (one request, seven rounds: 36.4 -> 31.6 us); launch settings only.
_FEW_ROWS_LAUNCH = {"num_stages": 1, "waves_per_eu": 2}
_BLOCK_K = 128
# On CDNA5 each dot step takes 256 latent columns: K3's rank-256 bias is one
# step, whose loads all issue at once, 0.6-0.8 us a round faster on MI455X
# than two 128-wide steps. The K steps accumulate in the same order either
# way, so the logits keep their bits.
_CDNA5_BLOCK_K = 256


@triton.jit(do_not_specialize=["rows", "column", "vocab_start", "anchor_stride"])
def _dspark_walk_round_kernel(
    base_ptr,  # [rows, num_org] BF16: this round's hoisted base logits
    latent_table_ptr,  # [markov_vocab, RANK]: the Markov embedding
    bias_weight_ptr,  # [num_org, RANK]: this rank's rows of markov_w2
    tokens_ptr,  # [rows, tokens_stride] int32 proposal block
    packed_ptr,  # [rows] int64, zeroed: this round's shard winners
    gathered_ptr,  # [tp, rows] int64: the previous round's gathered winners
    anchor_ptr,  # [rows] int32, anchor_stride apart: the block's anchor
    clear_ptr,  # CLEAR_SLOTS [rows] int64 words, clear_stride apart, to zero
    rows,
    num_org,
    base_row_stride,
    vocab_start,
    markov_vocab,
    tp,
    tokens_stride,
    column,
    anchor_stride,
    clear_stride,
    RANK: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FROM_GATHER: tl.constexpr,
    FROM_ANCHOR: tl.constexpr,
    FINISH: tl.constexpr,
    CLEAR_SLOTS: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_ok = row < rows
    low_bits = tl.full([], 0xFFFFFFFF, tl.int64)
    if FROM_GATHER:
        # Every program decodes the previous round's winner itself; the first
        # writes it into the block.
        best = tl.zeros([ROWS], dtype=tl.int64)
        for t in range(tp):
            word = tl.load(
                gathered_ptr + t.to(tl.int64) * rows + row, mask=row_ok, other=0
            )
            best = tl.maximum(best, word)
        prev = (low_bits - (best & low_bits)).to(tl.int32)
        if tl.program_id(0) == 0:
            tl.store(tokens_ptr + row * tokens_stride + column - 1, prev, mask=row_ok)
    elif FROM_ANCHOR:
        prev = tl.load(anchor_ptr + row * anchor_stride, mask=row_ok, other=0)
        prev = prev.to(tl.int32)
        if tl.program_id(0) == 0:
            tl.store(tokens_ptr + row * tokens_stride + column - 1, prev, mask=row_ok)
    else:
        prev = tl.load(
            tokens_ptr + row * tokens_stride + column - 1, mask=row_ok, other=0
        )
    if CLEAR_SLOTS > 0:
        # Words no launch reads again, zeroed for the next block's rounds.
        if tl.program_id(0) == 0:
            for slot in tl.static_range(CLEAR_SLOTS):
                tl.store(clear_ptr + slot * clear_stride + row, 0, mask=row_ok)
    if not FINISH:
        # The anchor is the target's last output (garbage in warmup), so the
        # embedding row must be clamped into the table.
        prev = tl.minimum(tl.maximum(prev, 0), markov_vocab - 1).to(tl.int64)
        vocab = tl.program_id(0) * BLOCK_V + tl.arange(0, BLOCK_V)
        vocab_ok = vocab < num_org
        acc = tl.zeros([ROWS, BLOCK_V], dtype=tl.float32)
        for k0 in range(0, RANK, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            latent = tl.load(
                latent_table_ptr + prev[:, None] * RANK + k[None, :],
                mask=row_ok[:, None],
                other=0.0,
            )
            weight = tl.load(
                bias_weight_ptr + vocab[:, None].to(tl.int64) * RANK + k[None, :],
                mask=vocab_ok[:, None],
                other=0.0,
            )
            acc = tl.dot(latent, tl.trans(weight), acc)
        # Rounded as the reference rounds: the bias GEMM's output, then the sum.
        bias = acc.to(tl.bfloat16).to(tl.float32)
        valid = row_ok[:, None] & vocab_ok[None, :]
        base = tl.load(
            base_ptr + row[:, None].to(tl.int64) * base_row_stride + vocab[None, :],
            mask=valid,
            other=0.0,
        )
        logit = (base.to(tl.float32) + bias).to(tl.bfloat16)
        # BF16 bits mapped to an order-preserving unsigned key.
        bits = logit.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        key = tl.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)
        word = (key.to(tl.int64) << 32) | (
            low_bits - (vocab_start + vocab).to(tl.int64)
        )
        word = tl.where(valid, word, 0)
        tl.atomic_max(
            packed_ptr + row, tl.max(word, axis=1), mask=row_ok, sem="relaxed"
        )


def dspark_walk_round(
    base_logits: torch.Tensor,
    latent_table: torch.Tensor,
    bias_weight: torch.Tensor,
    tokens: torch.Tensor,
    packed: torch.Tensor,
    gathered: torch.Tensor | None,
    *,
    column: int,
    vocab_start: int,
    tp: int,
    anchor: torch.Tensor | None = None,
    clear: torch.Tensor | None = None,
) -> None:
    """Propose ``tokens[:, column]``'s shard winner into ``packed``.

    ``gathered`` holds the previous round's ``tp`` gathered words, rank-major
    (``tp`` is 1 once they were reduced with MAX); None reads the previous
    token from ``tokens[:, column - 1]`` instead, or from ``anchor`` (int32
    ``[rows]``), which the round then also writes there. ``packed`` must be
    zero on entry. ``clear`` (``[slots, rows]`` int64 words no launch reads
    again) is zeroed.
    """
    rows, num_org = base_logits.shape
    rank = int(latent_table.shape[1])
    row_tile = min(64, max(16, triton.next_power_of_2(rows)))
    block_v = _BLOCK_V
    block_k = min(_BLOCK_K, rank)
    launch = {}
    if current_platform().is_cdna5:
        if row_tile == 64:
            block_v = _WIDE_ROWS_BLOCK_V
        elif row_tile == 16:
            launch = _FEW_ROWS_LAUNCH
        if rank % _CDNA5_BLOCK_K == 0:
            block_k = _CDNA5_BLOCK_K
    _dspark_walk_round_kernel[
        (triton.cdiv(num_org, block_v), triton.cdiv(rows, row_tile))
    ](
        base_logits,
        latent_table,
        bias_weight,
        tokens,
        packed,
        packed if gathered is None else gathered,
        tokens if anchor is None else anchor,
        packed if clear is None else clear,
        rows,
        num_org,
        base_logits.stride(0),
        vocab_start,
        int(latent_table.shape[0]),
        tp,
        tokens.stride(0),
        column,
        0 if anchor is None else anchor.stride(0),
        0 if clear is None else clear.stride(0),
        RANK=rank,
        ROWS=row_tile,
        BLOCK_V=block_v,
        BLOCK_K=block_k,
        FROM_GATHER=gathered is not None,
        FROM_ANCHOR=gathered is None and anchor is not None,
        FINISH=False,
        CLEAR_SLOTS=0 if clear is None else int(clear.shape[0]),
        num_warps=4,
        **launch,
    )


def dspark_walk_finish(
    tokens: torch.Tensor,
    gathered: torch.Tensor,
    *,
    column: int,
    tp: int,
    clear: torch.Tensor | None = None,
) -> None:
    """Write the last round's winner, decoded from ``gathered``, into
    ``tokens[:, column]``, then zero ``clear`` (``[slots, rows]`` int64 words,
    which may hold ``gathered``)."""
    rows = int(tokens.shape[0])
    row_tile = min(64, max(16, triton.next_power_of_2(rows)))
    _dspark_walk_round_kernel[(1, triton.cdiv(rows, row_tile))](
        tokens,
        tokens,
        tokens,
        tokens,
        gathered,
        gathered,
        tokens,
        gathered if clear is None else clear,
        rows,
        0,
        0,
        0,
        1,
        tp,
        tokens.stride(0),
        column + 1,
        0,
        0 if clear is None else clear.stride(0),
        RANK=16,
        ROWS=row_tile,
        BLOCK_V=_BLOCK_V,
        BLOCK_K=16,
        FROM_GATHER=True,
        FROM_ANCHOR=False,
        FINISH=True,
        CLEAR_SLOTS=0 if clear is None else int(clear.shape[0]),
        num_warps=1,
    )
