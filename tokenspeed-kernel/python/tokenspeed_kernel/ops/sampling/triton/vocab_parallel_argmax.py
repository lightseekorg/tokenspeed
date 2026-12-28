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

"""Argmax over a vocabulary sharded across ranks.

Each rank packs its shard's row maximum and global index into one int64 key
that orders like ``(value, -index)``, so an all-reduce MAX of the keys picks
the global maximum with ties toward the lowest index, as ``argmax`` over the
gathered row would. NaN follows the local ``argmax``: a NaN it picks outranks
every number, and a row it reports as ``-1`` on every shard decodes to ``-1``.
A shard can also hand over several keys per row (one per column block, as
``capped_logit_sum`` writes them): gathered, :func:`merge_argmax_keys` takes
their maximum.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling import argmax
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_LOW_WORD = 0xFFFFFFFF
# Logits dtypes the portable keys take: every dtype ``argmax`` takes on the
# GPU (through a kernel or its ``torch.argmax`` fallback) and the packing
# loads as FP32. Other solutions take FP16, BF16 and FP32 only; the logits
# processor sends logits of any other dtype here too.
_KEY_LOGITS_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


@triton.jit
def argmax_key(value, index):
    """The int64 key of FP32 ``value`` at global ``index`` (int64): MAX over
    keys picks the largest value, the lowest index among equal ones."""
    bits = value.to(tl.int32, bitcast=True)
    # Canonicalize signed zero explicitly: compilers may fold away x + 0.0.
    bits = tl.where(value == 0.0, 0, bits)
    # Flip the magnitude bits of negatives so int32 order matches float order.
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    # A NaN ranks above every number, as torch.argmax does; any NaN sign bit
    # is ignored.
    ordered = tl.where(value != value, 0x7FFFFFFF, ordered).to(tl.int64)
    return (ordered << 32) | (0xFFFFFFFF - index)


@triton.jit
def _pack_argmax_key_kernel(
    logits_ptr,
    stride_m,
    index_ptr,
    key_ptr,
    vocab_offset,
):
    row = tl.program_id(0)
    index = tl.load(index_ptr + row).to(tl.int64)
    safe_index = tl.maximum(index, 0)
    value = tl.load(logits_ptr + row.to(tl.int64) * stride_m + safe_index).to(
        tl.float32
    )
    key = argmax_key(value, safe_index + vocab_offset)
    # The local argmax returns -1 for an all-NaN row; it never wins.
    key = tl.where(index < 0, -0x7FFFFFFFFFFFFFFF - 1, key)
    tl.store(key_ptr + row, key)


@triton.jit
def _argmax_key_index_kernel(key_ptr, out_ptr):
    row = tl.program_id(0)
    key = tl.load(key_ptr + row)
    # An all-NaN row keeps the sentinel on every rank; report -1 like argmax.
    index = tl.where(
        key == -0x7FFFFFFFFFFFFFFF - 1, -1, 0xFFFFFFFF - (key & 0xFFFFFFFF)
    )
    tl.store(out_ptr + row, index.to(out_ptr.dtype.element_ty))


@triton.jit
def _merge_argmax_keys_kernel(
    keys_ptr,
    out_ptr,
    stride_rank,
    stride_row,
    RANKS: tl.constexpr,
    BLOCKS: tl.constexpr,
    RANKS_PAD: tl.constexpr,
    BLOCKS_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rank = tl.arange(0, RANKS_PAD)[:, None]
    block = tl.arange(0, BLOCKS_PAD)[None, :]
    keys = tl.load(
        keys_ptr + rank * stride_rank + row * stride_row + block,
        mask=(rank < RANKS) & (block < BLOCKS),
        other=-0x7FFFFFFFFFFFFFFF - 1,
    )
    key = tl.max(tl.max(keys, axis=1), axis=0)
    tl.store(
        out_ptr + row, (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(out_ptr.dtype.element_ty)
    )


def merge_argmax_keys(keys: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """Each row's global argmax from every rank's block keys (as
    ``capped_logit_sum`` writes them with ``keys_out``): the largest value,
    the lowest global index among equal ones.

    Args:
        keys: ``[R, M, B]`` int64 view of the gathered keys, rank-major, any
            rank and row strides, unit block stride.
        out: ``[M]`` int32 or int64 destination for the global indices.

    Returns:
        ``out``.
    """
    ranks, rows, blocks = keys.shape
    if keys.dtype != torch.int64 or keys.stride(2) != 1:
        raise ValueError("keys must be an int64 [R, M, B] view with unit block stride")
    if out.shape != (rows,) or out.dtype not in (torch.int32, torch.int64):
        raise ValueError("out must be an int32 or int64 tensor with one index per row")
    if rows:
        # The rank and block counts are fixed per server.
        _merge_argmax_keys_kernel[(rows,)](
            keys,
            out,
            keys.stride(0),
            keys.stride(1),
            RANKS=ranks,
            BLOCKS=blocks,
            RANKS_PAD=triton.next_power_of_2(ranks),
            BLOCKS_PAD=triton.next_power_of_2(blocks),
            num_warps=1,
        )
    return out


def vocab_parallel_argmax_keys(
    logits: torch.Tensor, *, vocab_offset: int, out: torch.Tensor
) -> torch.Tensor:
    """Pack each row's shard argmax into an all-reduce-MAX-able key.

    Args:
        logits: This rank's ``[M, V_shard]`` logits shard; rows may be strided.
        vocab_offset: Global vocabulary index of the shard's first column.
        out: Contiguous ``[M]`` int64 destination for the keys, on the
            logits' device. The packing writes it at unit stride.

    Returns:
        ``out``. Reduce it with MAX across the vocabulary-parallel group, then
        decode with :func:`argmax_key_index`.
    """
    if logits.dim() != 2 or logits.stride(1) != 1:
        raise ValueError("logits must be a 2D tensor with unit column stride")
    if out.shape != (logits.shape[0],) or out.dtype != torch.int64:
        raise ValueError("out must be an int64 tensor with one key per row")
    if out.stride(0) != 1 or out.device != logits.device:
        raise ValueError("out must be contiguous on the logits' device")
    if vocab_offset < 0 or vocab_offset + logits.shape[1] > _LOW_WORD:
        raise ValueError("global vocabulary indices must fit in 32 bits")
    rows = logits.shape[0]
    if rows == 0:
        return out
    local_index = argmax(logits)
    _pack_argmax_key_kernel[(rows,)](
        logits, logits.stride(0), local_index, out, vocab_offset
    )
    return out


@register_kernel(
    "sampling",
    "vocab_parallel_argmax_keys",
    name="triton_vocab_parallel_argmax_keys",
    solution="triton",
    priority=Priority.PORTABLE,
    signatures=frozenset(
        format_signature(logits=dense_tensor_format(dtype))
        for dtype in _KEY_LOGITS_DTYPES
    ),
)
def triton_vocab_parallel_argmax_keys(
    logits: torch.Tensor, *, vocab_offset: int, out: torch.Tensor
) -> torch.Tensor:
    """The shard's argmax, then one launch packing its keys."""
    return vocab_parallel_argmax_keys(logits, vocab_offset=vocab_offset, out=out)


def argmax_key_index(keys: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """Decode the global vocabulary index from reduced argmax keys.

    Rows that are NaN on every shard decode to ``-1``, the ``argmax``
    sentinel.

    Args:
        keys: ``[M]`` int64 keys after the cross-rank MAX reduction.
        out: ``[M]`` int32 or int64 destination for the indices.

    Returns:
        ``out``.
    """
    if keys.dtype != torch.int64 or keys.dim() != 1:
        raise ValueError("keys must be a 1D int64 tensor")
    if out.shape != keys.shape or out.dtype not in (torch.int32, torch.int64):
        raise ValueError("out must be an int32 or int64 tensor shaped like keys")
    if keys.numel():
        _argmax_key_index_kernel[(keys.numel(),)](keys, out)
    return out
