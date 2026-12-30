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

"""Build W8 row slots and validate dense proposal scalars without touching RNG."""

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.jit
def _logprob_rows(indices, starts, output, N: tl.constexpr, CAP: tl.constexpr):
    i = tl.arange(0, 128 if N > 64 else 64)
    row = tl.load(indices + i, i < N, -1)
    start = tl.load(starts + i // 8, i < N, 0)
    offset = tl.where(row < 0, 0, row - (i // 8) * 8)
    tl.store(output + i, tl.minimum(start + offset, CAP - 1), i < N)


def logprob_rows(indices, starts, capacity):
    out = starts.new_empty(indices.numel(), dtype=torch.int64)
    _logprob_rows[(1,)](indices, starts, out, indices.numel(), capacity, num_warps=2)
    return out


@triton.jit
def _dense_rows(
    Q,
    starts,
    slots,
    candidates,
    rows,
    good,
    threshold,
    vocab: tl.constexpr,
    BS: tl.constexpr,
    capacity: tl.constexpr,
    SLOT_COUNT: tl.constexpr,
):
    i = tl.arange(0, 128 if capacity > 64 else 64)
    r = tl.arange(0, 16 if BS > 8 else 8)
    stop = tl.load(starts + r + 1, r < BS, capacity + 1)
    # Right-sided search, including repeated offsets and a padded tail.
    owner = tl.sum((i[:, None] >= stop[None, :]).to(tl.int32), 1)
    owner = tl.minimum(owner, BS - 1)
    slot = tl.load(slots + owner)
    tl.store(rows + i, slot, i < capacity)
    left = tl.load(starts + owner)
    right = tl.load(starts + owner + 1)
    take = (i < capacity) & (i + 1 < right)
    col = i - left
    token = tl.load(candidates + owner * 8 + col + 1, take, 0)
    legal = (token >= 0) & (token < vocab)
    # Preserve torch's negative slot indexing. Never read an out-of-range slot.
    pool_row = tl.where(slot < 0, slot + SLOT_COUNT, slot)
    valid_slot = (pool_row >= 0) & (pool_row < SLOT_COUNT)
    legal = legal & valid_slot
    idx = (pool_row.to(tl.int64) * 8 + col) * vocab + token
    q = tl.load(Q + idx, take & legal, 0.0)
    allowed = ((q > 0.0) & (q <= 1.0)) | (q > threshold)
    ok = (q < float("inf")) & allowed & legal
    bad = (take & ~ok) | ((i < capacity) & ~valid_slot)
    tl.store(good, tl.sum(bad.to(tl.int32), 0) == 0)


def supported(q, slots, candidates, starts, capacity, vocab):
    bs = candidates.size(0)
    return (
        q.is_cuda
        and q.ndim == 3
        and q.dtype == torch.float32
        and q.shape[1:] == (8, vocab)
        and candidates.shape == (bs, 8)
        and 0 < bs <= 12
        and (bs <= 8 or capacity < bs * 8)
        and 0 < capacity <= bs * 8
        and starts.shape == (bs + 1,)
        and slots.shape == (bs,)
        and all(t.is_contiguous() for t in (slots, candidates, q, starts))
        and all(
            t.dtype in (torch.int64, torch.int32) for t in (slots, candidates, starts)
        )
    )


def row_slots(q, slots, candidates, starts, capacity, threshold, *, check=True):
    out = slots.new_empty(capacity)
    ok = slots.new_empty((), dtype=torch.bool)
    _dense_rows[(1,)](
        q,
        starts,
        slots,
        candidates,
        out,
        ok,
        float(threshold),
        q.shape[2],
        candidates.shape[0],
        capacity,
        q.shape[0],
        num_warps=1,
    )
    if check:
        torch._assert_async(ok, "invalid recorded proposal q")
    return out, ok


@triton.jit
def _greedy_overlay(
    choices,
    candidates,
    starts,
    slots,
    top_k,
    predicts,
    indices,
    lengths,
):
    r = tl.program_id(0)
    slot = tl.load(slots + r)
    if tl.load(top_k + slot) == 1:
        col = tl.arange(0, 8)
        start = tl.load(starts + r)
        n = (tl.load(starts + r + 1) - start).to(tl.int32)
        token = tl.load(choices + start + col, col < n, -1)
        pos = r * 8 + col
        proposal = tl.load(candidates + pos + 1, col + 1 < n, -1)
        # The first mismatching prediction is itself emitted. If every
        # candidate matches, the final computed row supplies the bonus.
        stop = tl.min(tl.where(token != proposal, col + 1, 8), axis=0)
        size = tl.minimum(n, stop)
        tl.store(predicts + pos, tl.where(col < size, token, 0))
        tl.store(indices + pos, tl.where(col < size, pos, -1))
        tl.store(lengths + r, size)


def greedy_overlay(
    choices, candidates, starts, slots, top_k, predicts, indices, lengths
):
    _greedy_overlay[(candidates.shape[0],)](
        choices,
        candidates,
        starts,
        slots,
        top_k,
        predicts,
        indices,
        lengths,
        num_warps=1,
    )
