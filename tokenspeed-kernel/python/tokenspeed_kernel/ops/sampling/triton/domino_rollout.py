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

"""Steps of a DFlash2 Domino corrector's greedy block rollout.

A slot's two streams (the token stream, then the hidden stream) are the rows
``2b`` and ``2b + 1`` of a ``[2 * bs, width]`` BF16 tensor. Each kernel here
fuses a projection with the norm before it or the steps after it, and rounds
where the eager rollout (``domino_propose`` in the runtime's ``dflash2_domino``
model) rounds: products and attention are FP32, and every output that eager
materializes rounds once.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = [
    "domino_context_attention",
    "domino_correction",
    "domino_project",
    "domino_score",
    "domino_slot_attention",
    "domino_start_streams",
    "domino_take_best",
]

_FP32_MIN = -3.4028234663852886e38
# tl.dot needs 16 rows; a request's two streams fill the first two.
_DOT_ROWS = 16


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


@triton.jit
def _norm_rows(x, weight_ptr, eps, WIDTH: tl.constexpr, dtype: tl.constexpr):
    """``weight * x / rms(x)`` per row of FP32 ``[rows, WIDTH]``, rounded."""
    x = x * tl.rsqrt(tl.sum(x * x, axis=1) / WIDTH + eps)[:, None]
    weight = tl.load(weight_ptr + tl.arange(0, WIDTH)).to(tl.float32)
    return (x * weight[None, :]).to(dtype)


@triton.jit
def _project_kernel(
    x_ptr,
    norm_ptr,
    weight_ptr,
    out_ptr,
    rows_total,
    eps,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NORM: tl.constexpr,
    GATED: tl.constexpr,
    RESIDUAL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    live = (rows < rows_total)[:, None]
    WEIGHT_COLS: tl.constexpr = 2 * N if GATED else N
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    up = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    if NORM:
        ks = tl.arange(0, K)
        x = tl.load(x_ptr + rows[:, None] * K + ks[None, :], mask=live, other=0.0)
        x = _norm_rows(x.to(tl.float32), norm_ptr, eps, K, x_ptr.dtype.element_ty)
        weight = weight_ptr + ks[:, None] * WEIGHT_COLS + cols[None, :]
        acc = tl.dot(x, tl.load(weight), acc)
        if GATED:
            up = tl.dot(x, tl.load(weight + N), up)
    else:
        for k in tl.static_range(0, K, BLOCK_K):
            ks = k + tl.arange(0, BLOCK_K)
            x = tl.load(x_ptr + rows[:, None] * K + ks[None, :], mask=live, other=0.0)
            weight = tl.load(weight_ptr + ks[:, None] * WEIGHT_COLS + cols[None, :])
            acc = tl.dot(x, weight, acc)
    out = out_ptr + rows[:, None] * N + cols[None, :]
    if GATED:
        gate = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
        up = up.to(out_ptr.dtype.element_ty).to(tl.float32)
        acc = gate * tl.sigmoid(gate) * up
    if RESIDUAL:
        acc += tl.load(out, mask=live, other=0.0).to(tl.float32)
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=live)


def domino_project(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    norm: torch.Tensor | None = None,
    eps: float = 0.0,
    gated: bool = False,
    residual: bool = False,
) -> torch.Tensor:
    """``out = x @ weight`` for a few rows, each product summed in FP32.

    Args:
        x: ``[rows, k]`` input.
        weight: ``[k, n]`` input-major weight; ``[k, 2 * n]`` (gate columns,
            then up columns) when ``gated``.
        out: ``[rows, n]`` output.
        norm: First RMS-norm each row of ``x`` with this ``[k]`` weight (FP32
            statistics, rounded once).
        eps: The norm's epsilon.
        gated: ``out = silu(gate) * up`` of the two products, each rounded,
            in FP32.
        residual: ``out += x @ weight``, rounded once.
    """
    rows, k = x.shape
    n = out.shape[1]
    assert x.is_contiguous() and weight.is_contiguous() and out.is_contiguous()
    assert weight.shape == (k, 2 * n if gated else n) and _pow2(k)
    # Narrow tiles spread the weight over more compute units; a long
    # reduction takes the narrowest.
    block_k = min(k, 256)
    block_n = 16 if k > block_k else 32
    assert n % block_n == 0 and (norm is None or k == block_k)
    block_m = _DOT_ROWS
    if rows:
        _project_kernel[(triton.cdiv(rows, block_m), n // block_n)](
            x,
            x if norm is None else norm,
            weight,
            out,
            rows,
            float(eps),
            K=k,
            N=n,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            NORM=norm is not None,
            GATED=gated,
            RESIDUAL=residual,
            num_warps=2,
        )
    return out


@triton.jit
def _slot_attention_kernel(
    qkv_ptr,
    history_ptr,
    out_ptr,
    slot,
    num_slots,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOT_TILE: tl.constexpr,
):
    req = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, HEAD_DIM)
    slots = tl.arange(0, SLOT_TILE)
    token_row = qkv_ptr + req * 6 * WIDTH
    kv_col = WIDTH + 2 * head * HEAD_DIM
    key = tl.load(token_row + kv_col + dims)
    value = tl.load(token_row + kv_col + HEAD_DIM + dims)
    history = history_ptr + (req * HEADS + head) * num_slots * 2 * HEAD_DIM
    tl.store(history + slot * 2 * HEAD_DIM + dims, key)
    tl.store(history + slot * 2 * HEAD_DIM + HEAD_DIM + dims, value)
    # Earlier slots come from the history; this slot's row from registers.
    earlier = (slots < slot)[:, None]
    current = (slots == slot)[:, None]
    rows = history + slots[:, None] * 2 * HEAD_DIM + dims[None, :]
    keys = tl.load(rows, mask=earlier, other=0.0).to(tl.float32)
    values = tl.load(rows + HEAD_DIM, mask=earlier, other=0.0).to(tl.float32)
    keys = tl.where(current, key.to(tl.float32)[None, :], keys)
    values = tl.where(current, value.to(tl.float32)[None, :], values)
    seen = slots <= slot
    for stream in tl.static_range(2):
        query = tl.load(token_row + stream * 3 * WIDTH + head * HEAD_DIM + dims)
        scores = tl.sum(keys * query.to(tl.float32)[None, :], axis=1)
        scores = tl.where(seen, scores, float("-inf"))
        probs = tl.exp(scores - tl.max(scores, axis=0))
        probs = probs / tl.sum(probs, axis=0)
        attended = tl.sum(values * probs[:, None], axis=0)
        tl.store(
            out_ptr + (req * 2 + stream) * WIDTH + head * HEAD_DIM + dims,
            attended.to(out_ptr.dtype.element_ty),
        )


def domino_slot_attention(
    qkv: torch.Tensor, history: torch.Tensor, slot: int, out: torch.Tensor
) -> torch.Tensor:
    """Record slot ``slot``'s token-stream keys and values, then attend both
    streams to the token stream's slots up to it.

    Args:
        qkv: ``[2 * bs, 3 * width]`` each stream's query, then each head's
            key and value.
        history: ``[bs, heads, slots, 2 * head_dim]`` each slot's key and
            value; row ``slot`` is written.
        slot: The slot this step runs.
        out: ``[2 * bs, width]`` attention output.
    """
    bs, heads, num_slots, kv = history.shape
    width = qkv.shape[1] // 3
    head_dim = kv // 2
    assert qkv.is_contiguous() and history.is_contiguous() and out.is_contiguous()
    assert _pow2(head_dim) and 0 <= slot < num_slots
    if bs:
        _slot_attention_kernel[(bs, heads)](
            qkv,
            history,
            out,
            slot,
            num_slots,
            WIDTH=width,
            HEADS=heads,
            HEAD_DIM=head_dim,
            SLOT_TILE=max(16, triton.next_power_of_2(num_slots)),
            num_warps=1,
        )
    return out


@triton.jit
def _context_attention_kernel(
    streams_ptr,
    norm_ptr,
    eps,
    query_weight_ptr,
    context_ptr,
    context_req_stride,
    context_row_stride,
    valid_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    FP32_MIN: tl.constexpr,
):
    req = tl.program_id(0)
    head = tl.program_id(1)
    row = req * 2 + tl.program_id(2)
    HALF: tl.constexpr = HEAD_DIM // 2
    cols = tl.arange(0, WIDTH)
    window = tl.arange(0, WINDOW)
    half = tl.arange(0, HALF)
    dims = tl.arange(0, HEAD_DIM)
    dtype = streams_ptr.dtype.element_ty
    x = tl.load(streams_ptr + row * WIDTH + cols).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps)
    x = (x * tl.load(norm_ptr + cols).to(tl.float32)).to(dtype).to(tl.float32)
    weight = query_weight_ptr + cols[:, None] * WIDTH + head * HEAD_DIM + half[None, :]
    query_lo = tl.sum(x[:, None] * tl.load(weight).to(tl.float32), axis=0)
    query_hi = tl.sum(x[:, None] * tl.load(weight + HALF).to(tl.float32), axis=0)
    query_lo = query_lo.to(dtype).to(tl.float32)
    query_hi = query_hi.to(dtype).to(tl.float32)
    rows = context_ptr + req * context_req_stride + window[:, None] * context_row_stride
    k_lo = tl.load(rows + head * HEAD_DIM + half[None, :]).to(tl.float32)
    k_hi = tl.load(rows + head * HEAD_DIM + HALF + half[None, :]).to(tl.float32)
    cos = tl.load(cos_ptr + window[:, None] * HALF + half[None, :])
    sin = tl.load(sin_ptr + window[:, None] * HALF + half[None, :])
    # A row's key rotates by its offset before the block.
    key_lo = k_lo * cos - k_hi * sin
    key_hi = k_hi * cos + k_lo * sin
    values = tl.load(rows + WIDTH + head * HEAD_DIM + dims[None, :]).to(tl.float32)
    valid = tl.load(valid_ptr + req * WINDOW + window) != 0
    # A request holding no row attends to nothing.
    any_valid = tl.max(valid.to(tl.float32), axis=0)
    scores = tl.sum(key_lo * query_lo[None, :], axis=1)
    scores += tl.sum(key_hi * query_hi[None, :], axis=1)
    scores = tl.where(valid, scores, FP32_MIN)
    probs = tl.exp(scores - tl.max(scores, axis=0))
    probs = probs / tl.sum(probs, axis=0) * any_valid
    attended = tl.sum(values * probs[:, None], axis=0)
    tl.store(
        out_ptr + row * WIDTH + head * HEAD_DIM + dims,
        attended.to(out_ptr.dtype.element_ty),
    )


def domino_context_attention(
    streams: torch.Tensor,
    norm: torch.Tensor,
    eps: float,
    query_weight: torch.Tensor,
    context: torch.Tensor,
    valid: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Project the RMS-normed streams to queries and attend them to one
    layer's context rows.

    Args:
        streams: ``[2 * bs, width]`` the streams.
        norm: ``[width]`` the norm's weight.
        eps: The norm's epsilon.
        query_weight: ``[width, width]`` input-major query projection (rotated
            and scaled).
        context: ``[bs, window, 2 * width]`` (rows may be strided) each row's
            key, then value, oldest row first.
        valid: ``[bs, window]`` bool, the rows each request holds.
        cos, sin: ``[window, head_dim / 2]`` FP32 rotation of each row.
        out: ``[2 * bs, width]`` attention output.
    """
    bs, window, kv = context.shape
    width = kv // 2
    half = cos.shape[1]
    heads = width // (2 * half)
    assert streams.is_contiguous() and query_weight.is_contiguous()
    assert out.is_contiguous() and valid.is_contiguous() and context.stride(2) == 1
    assert _pow2(width) and _pow2(window) and _pow2(half)
    if bs:
        _context_attention_kernel[(bs, heads, 2)](
            streams,
            norm,
            float(eps),
            query_weight,
            context,
            context.stride(0),
            context.stride(1),
            valid,
            cos,
            sin,
            out,
            WIDTH=width,
            HEAD_DIM=2 * half,
            WINDOW=window,
            FP32_MIN=_FP32_MIN,
            num_warps=4,
        )
    return out


@triton.jit
def _correction_kernel(
    streams_ptr,
    norm_ptr,
    head_hidden_ptr,
    head_hidden_stride,
    head_state_ptr,
    out_ptr,
    eps,
    WIDTH: tl.constexpr,
    EMB: tl.constexpr,
    EMB_TILE: tl.constexpr,
):
    req = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    emb = tl.program_id(1) * EMB_TILE + tl.arange(0, EMB_TILE)
    x = tl.load(streams_ptr + (req * 2 + 1) * WIDTH + cols).to(tl.float32)
    weight = tl.load(norm_ptr + cols).to(tl.float32)
    state = x * tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps) * weight
    head_state = tl.load(head_state_ptr + cols[:, None] * EMB + emb[None, :])
    pre = tl.sum(state[:, None] * head_state, axis=0)
    pre += tl.load(head_hidden_ptr + req * head_hidden_stride + emb)
    tl.store(out_ptr + req * EMB + emb, pre * tl.sigmoid(pre))


def domino_correction(
    streams: torch.Tensor,
    output_norm: torch.Tensor,
    head_hidden: torch.Tensor,
    head_state: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """``out = silu(head_hidden + rms_norm(hidden stream) @ head_state)``, FP32.

    Args:
        streams: ``[2 * bs, width]`` BF16 streams.
        output_norm: ``[width]`` the hidden stream's final norm.
        head_hidden: ``[bs, emb]`` FP32 (rows may be strided), the correction
            head's first layer on each slot's hidden state.
        head_state: ``[width, emb]`` FP32, that layer on the hidden stream.
        out: ``[bs, emb]`` FP32.
    """
    bs, emb = out.shape
    width = streams.shape[1]
    tile = min(emb, 64)
    assert (
        streams.is_contiguous() and head_hidden.stride(1) == 1 and out.is_contiguous()
    )
    assert _pow2(width) and _pow2(emb)
    if bs:
        _correction_kernel[(bs, emb // tile)](
            streams,
            output_norm,
            head_hidden,
            head_hidden.stride(0),
            head_state,
            out,
            float(eps),
            WIDTH=width,
            EMB=emb,
            EMB_TILE=tile,
            num_warps=4,
        )
    return out


@triton.jit
def _score_kernel(
    correction_ptr,
    head_out_ptr,
    candidate_ids_ptr,
    base_ptr,
    base_stride,
    scores_ptr,
    POOL: tl.constexpr,
    EMB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    lanes = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    emb = tl.arange(0, EMB)
    ids = tl.load(candidate_ids_ptr + req * POOL + lanes).to(tl.int64)
    rows = tl.load(head_out_ptr + ids[:, None] * EMB + emb[None, :]).to(tl.float32)
    correction = tl.load(correction_ptr + req * EMB + emb)
    scores = tl.sum(rows * correction[None, :], axis=1)
    scores += tl.load(base_ptr + req * base_stride + lanes)
    tl.store(scores_ptr + req * POOL + lanes, scores)


def domino_score(
    correction: torch.Tensor,
    head_out: torch.Tensor,
    candidate_ids: torch.Tensor,
    base_scores: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``out = base_scores + head_out[candidate_ids] @ correction``, FP32.

    Args:
        correction: ``[bs, emb]`` FP32 corrections.
        head_out: ``[vocab, emb]`` the correction head's output rows.
        candidate_ids: ``[bs, pool]`` candidate token ids.
        base_scores: ``[bs, pool]`` FP32 (rows may be strided) base scores.
        out: ``[bs, pool]`` FP32.
    """
    bs, pool = out.shape
    emb = head_out.shape[1]
    block = min(pool, 64)
    assert correction.is_contiguous() and head_out.is_contiguous()
    assert candidate_ids.is_contiguous() and out.is_contiguous()
    assert base_scores.stride(1) == 1 and _pow2(pool) and _pow2(emb)
    if bs:
        _score_kernel[(bs, pool // block)](
            correction,
            head_out,
            candidate_ids,
            base_scores,
            base_scores.stride(0),
            out,
            POOL=pool,
            EMB=emb,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _write_streams(
    token, token_table_ptr, query_ptr, streams_ptr, req, WIDTH: tl.constexpr
):
    """A slot's streams for ``token``: its token-table row, and that plus the
    slot's hidden query."""
    cols = tl.arange(0, WIDTH)
    row = tl.load(token_table_ptr + token * WIDTH + cols)
    query = tl.load(query_ptr + cols)
    hidden = row.to(tl.float32) + query.to(tl.float32)
    tl.store(streams_ptr + req * 2 * WIDTH + cols, row)
    tl.store(streams_ptr + (req * 2 + 1) * WIDTH + cols, hidden.to(row.dtype))


@triton.jit
def _start_streams_kernel(
    tokens_ptr,
    token_table_ptr,
    query_ptr,
    query_stride,
    streams_ptr,
    WIDTH: tl.constexpr,
):
    req = tl.program_id(0)
    token = tl.load(tokens_ptr + req).to(tl.int64)
    _write_streams(
        token, token_table_ptr, query_ptr + req * query_stride, streams_ptr, req, WIDTH
    )


def domino_start_streams(
    tokens: torch.Tensor,
    token_table: torch.Tensor,
    query: torch.Tensor,
    streams: torch.Tensor,
) -> torch.Tensor:
    """Slot 0's streams: ``tokens``' token-table rows, and those plus
    ``query [bs, width]`` (rows may be strided)."""
    bs = tokens.shape[0]
    width = token_table.shape[1]
    assert query.stride(1) == 1 and streams.is_contiguous() and _pow2(width)
    if bs:
        _start_streams_kernel[(bs,)](
            tokens,
            token_table,
            query,
            query.stride(0),
            streams,
            WIDTH=width,
            num_warps=2,
        )
    return streams


@triton.jit
def _take_best_kernel(
    scores_ptr,
    candidate_ids_ptr,
    picks_ptr,
    picks_stride,
    token_table_ptr,
    query_ptr,
    query_stride,
    streams_ptr,
    POOL: tl.constexpr,
    WIDTH: tl.constexpr,
    NEXT: tl.constexpr,
):
    req = tl.program_id(0)
    lanes = tl.arange(0, POOL)
    scores = tl.load(scores_ptr + req * POOL + lanes)
    best = tl.max(scores, axis=0)
    lane = tl.min(tl.where(scores == best, lanes, POOL), axis=0)
    token = tl.load(candidate_ids_ptr + req * POOL + lane).to(tl.int64)
    tl.store(picks_ptr + req * picks_stride, token.to(picks_ptr.dtype.element_ty))
    if NEXT:
        _write_streams(
            token,
            token_table_ptr,
            query_ptr + req * query_stride,
            streams_ptr,
            req,
            WIDTH,
        )


def domino_take_best(
    scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    picks: torch.Tensor,
    token_table: torch.Tensor,
    next_query: torch.Tensor | None,
    streams: torch.Tensor,
) -> torch.Tensor:
    """Take each request's best candidate (the first on ties) into ``picks``
    and, given the next slot's ``next_query``, write its streams.

    Args:
        scores: ``[bs, pool]`` FP32 corrected scores.
        candidate_ids: ``[bs, pool]`` candidate token ids.
        picks: ``[bs]`` integer output (may be strided).
        token_table: ``[vocab, width]`` what a token id adds to the streams.
        next_query: ``[bs, width]`` the next slot's hidden query (rows may be
            strided), or None at the block's last slot.
        streams: ``[2 * bs, width]`` the next slot's streams.
    """
    bs, pool = scores.shape
    width = token_table.shape[1]
    assert scores.is_contiguous() and candidate_ids.is_contiguous() and _pow2(pool)
    query = next_query if next_query is not None else streams
    assert query.stride(-1) == 1
    if bs:
        _take_best_kernel[(bs,)](
            scores,
            candidate_ids,
            picks,
            picks.stride(0),
            token_table,
            query,
            query.stride(0),
            streams,
            POOL=pool,
            WIDTH=width,
            NEXT=next_query is not None,
            num_warps=4,
        )
    return picks
