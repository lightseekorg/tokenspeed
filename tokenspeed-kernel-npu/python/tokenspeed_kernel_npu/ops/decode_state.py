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

"""Triton operations for Ascend decode flags and logit sanitation."""

from __future__ import annotations

import torch
from tokenspeed_kernel_npu._triton import tl, triton

_TILE_V_NAN = 4096
_BF16_SANITIZE_LIMIT = tl.constexpr(
    float(torch.tensor(1.0e30, dtype=torch.bfloat16, device="cpu").float().item())
)


@triton.jit
def _is_nan(vals):
    return vals != vals  # noqa: PLR0124


@triton.jit
def _sanitize_logits(vals, SANITIZE_MODE: tl.constexpr, LOGITS_DTYPE: tl.constexpr):
    if SANITIZE_MODE == 2 and LOGITS_DTYPE == tl.bfloat16:
        # Use the host-rounded value to match BF16 stores in the in-place audit.
        replacement = _BF16_SANITIZE_LIMIT
    else:
        replacement = 1.0e30
    if SANITIZE_MODE != 0:
        vals = tl.where(_is_nan(vals), -replacement, vals)
    if SANITIZE_MODE == 2:
        vals = tl.where(vals == float("inf"), replacement, vals)
        vals = tl.where(vals == float("-inf"), -replacement, vals)
    return vals


@triton.jit(do_not_specialize=["bs", "indices_stride", "ready_stride"])
def _mark_ready_kernel(
    ready_ptr,
    req_pool_indices_ptr,
    bs,
    indices_stride,
    ready_stride,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < bs
    slots = tl.load(req_pool_indices_ptr + offsets * indices_stride, mask=mask, other=0)
    tl.store(
        ready_ptr + slots.to(tl.int64) * ready_stride,
        tl.full((BLOCK,), 1, dtype=tl.int8),
        mask=mask,
    )


@triton.jit(do_not_specialize=["logits_row_stride"])
def _nan_audit_req_tile_kernel(
    logits_ptr,
    tile_nan_ptr,
    logits_row_stride,
    num_tiles: tl.constexpr,
    vocab_size: tl.constexpr,
    TILE_V: tl.constexpr,
    NUM_TOKENS_PER_REQ: tl.constexpr,
    RECORD_FLAGS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * TILE_V + tl.arange(0, TILE_V)
    mask = cols < vocab_size
    any_nan = tl.full((), 0, tl.int32)
    for token_row in range(NUM_TOKENS_PER_REQ):
        row = req * NUM_TOKENS_PER_REQ + token_row
        row_logits = logits_ptr + row * logits_row_stride
        vals = tl.load(row_logits + cols, mask=mask, other=0.0).to(tl.float32)
        is_nan = _is_nan(vals)
        is_bad = is_nan | (vals == float("inf")) | (vals == float("-inf"))
        if RECORD_FLAGS:
            any_nan = any_nan | (tl.sum(is_nan.to(tl.int32), axis=0) > 0).to(tl.int32)
        if tl.sum(is_bad.to(tl.int32), axis=0) > 0:
            tl.store(
                row_logits + cols, _sanitize_logits(vals, 2, tl.float32), mask=mask
            )
    if RECORD_FLAGS:
        tl.store(tile_nan_ptr + req * num_tiles + tile, any_nan)


@triton.jit(do_not_specialize=["flags_stride"])
def _nan_reduce_req_flags_kernel(
    tile_nan_ptr,
    flags_ptr,
    flags_stride,
    num_tiles: tl.constexpr,
    TILE_PAD: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, TILE_PAD)
    vals = tl.load(
        tile_nan_ptr + req * num_tiles + offsets, mask=offsets < num_tiles, other=0
    )
    if tl.sum(vals, axis=0) > 0:
        flags = flags_ptr + req * flags_stride
        tl.store(flags, tl.load(flags) | 1)


@triton.jit(do_not_specialize=["tokens_stride", "flags_stride"])
def _merge_oov_decode_kernel(
    tokens_ptr,
    flags_ptr,
    tokens_stride,
    flags_stride,
    vocab_size: tl.constexpr,
    DECODE_WIDTH: tl.constexpr,
    WIDTH_PAD: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, WIDTH_PAD)
    mask = cols < DECODE_WIDTH
    offsets = (req * DECODE_WIDTH + cols) * tokens_stride
    toks = tl.load(tokens_ptr + offsets, mask=mask, other=0)
    oov = mask & ((toks < 0) | (toks >= vocab_size))
    if tl.sum(oov.to(tl.int32), axis=0) > 0:
        flags = flags_ptr + req * flags_stride
        tl.store(flags, tl.load(flags) | 1)


def nan_audit_decode_npu(
    logits: torch.Tensor,
    flags: torch.Tensor,
    bs: int,
    num_tokens_per_req: int,
    *,
    record_flags: bool,
) -> None:
    """Sanitize packed fixed-width decode logits in place and OR NaN flags.

    With sharded logits record_flags is false, since the logits rows can't be
    directly attributed to the full batch flags.
    """
    rows, vocab_size = logits.shape
    if bs < 0 or num_tokens_per_req <= 0 or rows != bs * num_tokens_per_req:
        raise ValueError("logits rows must match the packed decode batch")
    if record_flags and (flags.ndim != 1 or flags.numel() < bs):
        raise ValueError("flags must have room for the decode batch")
    if logits.stride(1) != 1 or logits.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            "logits must be float32 or bfloat16 with contiguous vocab rows"
        )
    if rows == 0 or vocab_size == 0:
        return
    tile_v = min(_TILE_V_NAN, max(64, triton.next_power_of_2(vocab_size)))
    num_tiles = triton.cdiv(vocab_size, tile_v)
    # Keep scratch in the call's allocator scope, or the NPUGraph's pool.
    tile_nan = flags
    if record_flags:
        tile_nan = torch.empty((bs, num_tiles), dtype=torch.int32, device=logits.device)
    _nan_audit_req_tile_kernel[(bs, num_tiles)](
        logits,
        tile_nan,
        logits_row_stride=logits.stride(0),
        num_tiles=num_tiles,
        vocab_size=vocab_size,
        TILE_V=tile_v,
        NUM_TOKENS_PER_REQ=num_tokens_per_req,
        RECORD_FLAGS=record_flags,
    )
    if record_flags:
        _nan_reduce_req_flags_kernel[(bs,)](
            tile_nan,
            flags,
            flags_stride=flags.stride(0),
            num_tiles=num_tiles,
            TILE_PAD=max(2, triton.next_power_of_2(num_tiles)),
        )


def nan_merge_oov_decode_npu(
    output_tokens: torch.Tensor,
    flags: torch.Tensor,
    bs: int,
    decode_width: int,
    vocab_size: int,
) -> None:
    """OR an out-of-vocabulary flag for each request's packed decode tokens."""
    if (
        bs < 0
        or decode_width <= 0
        or output_tokens.ndim != 1
        or output_tokens.numel() < bs * decode_width
        or flags.ndim != 1
        or flags.numel() < bs
    ):
        raise ValueError("tokens and flags must cover the packed decode batch")
    if bs:
        _merge_oov_decode_kernel[(bs,)](
            output_tokens,
            flags,
            tokens_stride=output_tokens.stride(0),
            flags_stride=flags.stride(0),
            vocab_size=vocab_size,
            DECODE_WIDTH=decode_width,
            WIDTH_PAD=max(2, triton.next_power_of_2(decode_width)),
        )


def mark_spec_candidates_drafted_npu(
    spec_candidates_ready: torch.Tensor,
    req_pool_indices: torch.Tensor,
) -> None:
    """Set the candidate-ready flag for each specified request slot."""
    bs = req_pool_indices.shape[0]
    if bs:
        block = 64
        _mark_ready_kernel[(triton.cdiv(bs, block),)](
            spec_candidates_ready.view(torch.int8),
            req_pool_indices,
            bs=bs,
            indices_stride=req_pool_indices.stride(0),
            ready_stride=spec_candidates_ready.stride(0),
            BLOCK=block,
        )
