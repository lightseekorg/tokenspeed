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

"""Bounded nucleus normalization, sampler materialization and binary packing."""

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import _ordered_key32
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@triton.jit
def _truncated_select_keys(
    Values, Out, WIDTH: tl.constexpr, BLOCK: tl.constexpr, KEEP: tl.constexpr
):
    # Merge the winning keys from each tile until one tile remains per row.
    # A key's low 31 bits order tied scores by original vocabulary ID.
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Values + row * WIDTH + col, col < WIDTH, other=0)
    if Values.dtype.element_ty == tl.float32:
        value = tl.where(x == 0.0, 0x80000000, _ordered_key32(x))
        x = (value << 31) | (0x7FFFFFFF - col)
    best = tl.topk(tl.where(col < WIDTH, x, -1), KEEP)
    slot = (row * tl.cdiv(WIDTH, BLOCK) + tile) * KEEP + tl.arange(0, KEEP)
    tl.store(Out + slot, best)


def _select(values, k):
    rows, width = values.shape
    keep = triton.next_power_of_2(k)
    while True:
        block = min(2048, triton.next_power_of_2(width))
        tiles = triton.cdiv(width, block)
        keys = values.new_empty((rows, tiles * keep), dtype=torch.int64)
        _truncated_select_keys[(rows, tiles)](
            values, keys, WIDTH=width, BLOCK=block, KEEP=keep
        )
        if tiles == 1:
            return keys
        values, width = keys, tiles * keep


@triton.jit
def _truncated_sum(weights):
    # Keep adjacent groups of four in the same FP32 sum tree. Reducing
    # all 128 at once lets the input stride change the lane grouping.
    even, odd = tl.split(tl.reshape(weights, (64, 2)))
    left, right = tl.split(tl.reshape(even + odd, (32, 2)))
    return tl.sum(left + right, 0)


@triton.jit
def _truncated_normalize(values, valid):
    shifted = tl.where(valid, values - tl.max(values, 0), -float("inf"))
    weights = libdevice.exp(shifted)
    return shifted, weights, _truncated_sum(weights)


@triton.jit
def _truncated_normalize_prefix(
    Vals, Ids, Limits, OutIds, Logq, K: tl.constexpr, STRIDE: tl.constexpr
):
    # One warp with a fixed reduction tree, independent of batch and live K.
    row = tl.program_id(0).to(tl.int64)
    rank = tl.arange(0, 128)
    offset = row * K + rank
    k = tl.load(Limits + 2 * row).to(tl.int32)
    p = tl.load(Limits + 2 * row + 1)
    if Ids is None:
        ordered = tl.load(Vals + row * STRIDE + rank, rank < K, other=-1)
    else:
        x = tl.load(Vals + offset, rank < K, other=-float("inf"))
        token = tl.load(Ids + offset, rank < K, other=0).to(tl.int64)
        # The selector keeps lower IDs across the K-th tie. Its final small
        # sort need not be stable, so explicitly order the returned pairs.
        key = (_ordered_key32(x) << 31) | (0x7FFFFFFF - token)
        ordered = tl.sort(tl.where(rank < K, key, -1), descending=True)
    token = 0x7FFFFFFF - (ordered & 0x7FFFFFFF)
    value = ordered >> 31
    bits = tl.where(value >= 0x80000000, value ^ 0x80000000, value ^ 0xFFFFFFFF)
    x = tl.where(
        rank < K, bits.to(tl.uint32).to(tl.float32, bitcast=True), -float("inf")
    )
    valid = (rank < k) & (x != -float("inf"))
    shifted, weights, total = _truncated_normalize(x, valid)
    inclusive = tl.cumsum(tl.div_rn(weights, tl.where(k > 0, total, 1.0)), 0)
    # First crossing, including exact equality. At p=1 a rounded prefix
    # must never discard finite scores, even if their exp underflows.
    last = tl.min(tl.where(inclusive >= p, rank, 128), 0)
    keep = valid & ((p == 1.0) | (rank <= last))
    mass = _truncated_sum(tl.where(keep, weights, 0.0))
    logq = shifted - tl.log(tl.where(k > 0, mass, 1.0))
    tl.store(OutIds + offset, tl.where(keep, token, -1), rank < K)
    tl.store(Logq + offset, tl.where(keep, logq, -float("inf")), rank < K)


@triton.jit(do_not_specialize_on_alignment=["Ids", "Target"])
def _truncated_clear_support(
    Target,
    Ids,
    K: tl.constexpr,
    V: tl.constexpr,
    PROBS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    row = block // tl.cdiv(V, BLOCK)
    if tl.load(Ids + row * K) >= 0:
        cols = (block % tl.cdiv(V, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        if PROBS:
            tl.store(Target + row * V + cols, 0.0, cols < V)
        else:
            tl.store(Target + row * V + cols, -float("inf"), cols < V)


@triton.jit(do_not_specialize_on_alignment=["Ids", "Logq", "Target"])
def _truncated_scatter_support(
    Target,
    Ids,
    Logq,
    K: tl.constexpr,
    V: tl.constexpr,
    PROBS: tl.constexpr,
    PAD_EMPTY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rank = tl.arange(0, 128)
    offset = row * K + rank
    token = tl.load(Ids + offset, rank < K, other=-1)
    x = tl.load(Logq + offset, rank < K, other=-float("inf"))
    if PROBS:
        x = libdevice.exp(x)
    if PAD_EMPTY:
        # In a pure batch any empty row is graph padding. Give it a legal
        # point mass so the verifier always has an in-range prediction.
        pad = (rank == 0) & (token < 0)
        token = tl.where(pad, 0, token)
        x = tl.where(pad, 1.0, x)
    tl.store(Target + row * V + token, x, token >= 0)


@triton.jit(do_not_specialize_on_alignment=["Ids", "Logq", "Slots", "Out"])
def _truncated_draw(Ids, Logq, Slots, Seeds, Offsets, Out, K: tl.constexpr):
    # The same token-keyed Gumbels as the dense, unfiltered pool path.
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row)
    seed = tl.load(Seeds + slot).to(tl.int64)
    position = tl.load(Offsets + slot).to(tl.int64)
    rank = tl.arange(0, 128)
    offset = row * K + rank
    ids = tl.load(Ids + offset, rank < K, other=-1)
    x = tl.load(Logq + offset, rank < K, other=-float("inf"))
    uniform = tl.maximum(
        tl.rand(tl.randint(seed, position), tl.maximum(ids, 0)), 1.0e-7
    )
    scores = tl.where(ids >= 0, x - tl.log(-tl.log(uniform)), -float("inf"))
    winner = tl.min(tl.where(scores == tl.max(scores, 0), ids, 2147483647), 0)
    tl.store(Out + row, tl.maximum(winner, 0))


@triton.jit(do_not_specialize_on_alignment=["Ids", "Logq", "Tokens"])
def _truncated_pack(Ids, Logq, Tokens, Out, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    rank = tl.arange(0, 128)
    offset = row * K + rank
    token = tl.load(Tokens + row)
    ids = tl.load(Ids + offset, rank < K, other=-1)
    bits = tl.load(Logq + offset, rank < K, other=-float("inf")).to(
        tl.int32, bitcast=True
    )
    base = Out + row * (3 + 2 * K)
    tl.store(base, token)
    tl.store(base + 1, -8388608)  # FP32 -inf
    tl.store(base + 2 + rank, ids, rank < K)
    tl.store(base + 2 + K + rank, bits, rank < K)
    # Token IDs are unique. Copy the exact score bits, including signed zero.
    chosen = tl.sum(tl.where((ids >= 0) & (ids == token), bits, 0), 0)
    tl.store(base + 2 + 2 * K, chosen)


@register_kernel(
    "sampling",
    "truncate",
    name="triton_truncate",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PERFORMANT,
)
def triton_truncate(values, ids, limits, *, k):
    """Select and normalize a prefix from raw logits or CUDA-selected pairs."""
    rows = values.shape[0]
    head = torch.empty((rows, k), dtype=torch.int32, device=values.device)
    logq = torch.empty((rows, k), dtype=torch.float32, device=values.device)
    if rows:
        if ids is None:
            values = _select(values, k)
        _truncated_normalize_prefix[(rows,)](
            values,
            ids,
            limits,
            head,
            logq,
            K=k,
            STRIDE=values.shape[1],
            num_warps=1,
            enable_fp_fusion=False,
        )
    return head, logq


@register_kernel(
    "sampling",
    "write_truncated",
    name="triton_write_truncated",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PERFORMANT,
)
def triton_write_truncated(target, ids, logq, *, probabilities, zeroed=False):
    """Install selected log scores or probabilities, preserving ordinary rows."""
    rows, vocab = target.shape
    k = ids.shape[1]
    if rows:
        if not zeroed:
            _truncated_clear_support[(rows * triton.cdiv(vocab, 1024),)](
                target, ids, K=k, V=vocab, PROBS=probabilities, BLOCK=1024
            )
        _truncated_scatter_support[(rows,)](
            target,
            ids,
            logq,
            K=k,
            V=vocab,
            PROBS=probabilities,
            PAD_EMPTY=zeroed,
            num_warps=1,
            enable_fp_fusion=False,
        )


@register_kernel(
    "sampling",
    "pack_truncated",
    name="triton_pack_truncated",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PERFORMANT,
)
def triton_pack_truncated(ids, logq, tokens):
    """Return wire columns and a private selected FP32 bit column."""
    rows, k = ids.shape
    out = torch.empty((rows, 3 + 2 * k), device=ids.device, dtype=torch.int32)
    if rows:
        _truncated_pack[(rows,)](ids, logq, tokens, out, K=k, num_warps=1)
    return out


@register_kernel(
    "sampling",
    "draw_truncated",
    name="triton_draw_truncated",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures("values", "dense", {torch.float32}),
    priority=Priority.PERFORMANT,
)
def triton_draw_truncated(ids, logq, slots, seeds, offsets, out):
    """Draw from a bounded nucleus with the per-request token stream."""
    rows, k = ids.shape
    if rows:
        _truncated_draw[(rows,)](
            ids, logq, slots, seeds, offsets, out, K=k, num_warps=1
        )
