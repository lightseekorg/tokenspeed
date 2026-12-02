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

"""Graph-safe Ascend sampling and decode guards using Triton and flash_ops."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tokenspeed_kernel_npu._triton import tl, triton

try:
    import flash_ops  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "Ascend full sampling requires flash_ops built with the npu_sample "
        "operators (fused_topk_topp_renorm and sorted_topk_topp_renorm)"
    ) from exc

for _name in (
    "fused_topk_topp_renorm",
    "npu_sampling_workspace",
    "npu_verify_chain_greedy",
):
    if not hasattr(torch.ops.custom, _name):
        raise RuntimeError(
            f"Missing custom::{_name}; rebuild flash_ops with sampling operators"
        )


# Limit the UB footprint of penalty and NaN audit tiles with auto multi-buffering.
_TILE_V_PEN = 2048
_TILE_V_NAN = 4096
_TILE_V_MINP = 4096
_TILE_V_CHAIN = 1024
_SANITIZE_MODES = {"none": 0, "nan_only": 1, "nonfinite": 2}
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


@triton.jit
def _store_penalty_tile(
    vals,
    cols,
    mask,
    row,
    tile,
    out_ptr,
    tile_max_ptr,
    tile_id_ptr,
    out_row_stride,
    vocab_size: tl.constexpr,
    NUM_TILES: tl.constexpr,
    ARGMAX: tl.constexpr,
):
    if ARGMAX:
        scores = tl.where(mask & ~_is_nan(vals), vals, float("-inf"))
        max_score = tl.max(scores, axis=0)
        # The mask also excludes padding when every valid score is -inf.
        token = tl.min(tl.where(mask & (scores == max_score), cols, vocab_size), axis=0)
        offset = row * NUM_TILES + tile
        tl.store(tile_max_ptr + offset, max_score)
        tl.store(tile_id_ptr + offset, token)
    else:
        tl.store(out_ptr + row * out_row_stride + cols, vals, mask=mask)


@triton.jit(
    do_not_specialize=[
        "logits_row_stride",
        "out_row_stride",
        "indices_stride",
        "candidate_row_stride",
        "candidate_col_stride",
    ],
    do_not_specialize_on_alignment=["candidates_ptr"],
)
def _fused_nan_penalties_bias_kernel(
    logits_ptr,
    out_ptr,
    tile_max_ptr,
    tile_id_ptr,
    req_pool_indices_ptr,
    counts_ptr,
    logit_bias_ptr,
    has_bias_pool_ptr,
    rep_pen_pool_ptr,
    freq_pen_pool_ptr,
    pres_pen_pool_ptr,
    temp_pool_ptr,
    top_k_pool_ptr,
    candidates_ptr,
    logits_row_stride,
    out_row_stride,
    indices_stride,
    candidate_row_stride,
    candidate_col_stride,
    vocab_size: tl.constexpr,
    counts_row_stride: tl.constexpr,
    bias_row_stride: tl.constexpr,
    TILE_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
    NUM_TOKENS_PER_REQ: tl.constexpr,
    SANITIZE_MODE: tl.constexpr,
    HAS_BIAS_POOL: tl.constexpr,
    HAS_TOP_K_POOL: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
    ARGMAX: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * TILE_V + tl.arange(0, TILE_V)
    mask = cols < vocab_size

    pool_idx = tl.load(req_pool_indices_ptr + req * indices_stride).to(tl.int64)
    rep = tl.load(rep_pen_pool_ptr + pool_idx).to(tl.float32)
    freq = tl.load(freq_pen_pool_ptr + pool_idx).to(tl.float32)
    pres = tl.load(pres_pen_pool_ptr + pool_idx).to(tl.float32)
    if not ARGMAX:
        temp = tl.maximum(
            tl.load(temp_pool_ptr + pool_idx).to(tl.float32),
            tl.full((), 1.0e-20, tl.float32),
        )
        if HAS_TOP_K_POOL:
            top_k = tl.load(top_k_pool_ptr + pool_idx)
            # Keep greedy ordering exact even when division would round adjacent
            # scores together or overflow. A positive temperature cannot change
            # the selected token of a top-k=1 row.
            temp = tl.where(top_k == 1, 1.0, temp)
    if HAS_BIAS_POOL:
        has_bias = tl.load(has_bias_pool_ptr + pool_idx).to(tl.int32)
    else:
        has_bias = tl.full((), 1, tl.int32)

    is_neutral = (rep == 1.0) & (freq == 0.0) & (pres == 0.0) & (has_bias == 0)
    if is_neutral:
        for token_row in range(NUM_TOKENS_PER_REQ):
            row = req * NUM_TOKENS_PER_REQ + token_row
            row_logits = logits_ptr + row * logits_row_stride
            vals = tl.load(row_logits + cols, mask=mask, other=0.0).to(tl.float32)
            vals = _sanitize_logits(vals, SANITIZE_MODE, logits_ptr.dtype.element_ty)
            # Add +0.0 exactly as a zero-filled bias row would.
            vals = vals + 0.0
            if not ARGMAX:
                vals = vals / temp
            _store_penalty_tile(
                vals,
                cols,
                mask,
                row,
                tile,
                out_ptr,
                tile_max_ptr,
                tile_id_ptr,
                out_row_stride,
                vocab_size,
                NUM_TILES,
                ARGMAX,
            )
    else:
        counts = tl.load(
            counts_ptr + pool_idx * counts_row_stride + cols, mask=mask, other=0
        ).to(tl.int32)
        bias = tl.zeros((TILE_V,), dtype=tl.float32)
        if has_bias != 0:
            bias = tl.load(
                logit_bias_ptr + pool_idx * bias_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        has_penalties = (rep != 1.0) | (freq != 0.0) | (pres != 0.0)

        for token_row in range(NUM_TOKENS_PER_REQ):
            if HAS_CANDIDATES and NUM_TOKENS_PER_REQ > 1:
                if token_row > 0 and has_penalties:
                    # Column zero anchors the window; row k predicts after drafts 1..k.
                    draft_tok = tl.load(
                        candidates_ptr
                        + req * candidate_row_stride
                        + token_row * candidate_col_stride
                    ).to(tl.int64)
                    counts = counts + (mask & (cols.to(tl.int64) == draft_tok)).to(
                        tl.int32
                    )
            active = counts > 0
            counts_f = counts.to(tl.float32)
            active_f = active.to(tl.float32)
            row = req * NUM_TOKENS_PER_REQ + token_row
            row_logits = logits_ptr + row * logits_row_stride
            vals = tl.load(row_logits + cols, mask=mask, other=0.0).to(tl.float32)
            vals = _sanitize_logits(vals, SANITIZE_MODE, logits_ptr.dtype.element_ty)
            rep_vals = tl.where(vals > 0.0, vals / rep, vals * rep)
            rep_vals = tl.where(active, rep_vals, vals)
            if SANITIZE_MODE == 1:
                excluded = vals == float("-inf")
            vals = rep_vals - freq * counts_f - pres * active_f + bias
            if SANITIZE_MODE == 1:
                # Grammar exclusions survive even an infinite positive bias.
                vals = tl.where(excluded, float("-inf"), vals)
            if not ARGMAX:
                vals = vals / temp
            _store_penalty_tile(
                vals,
                cols,
                mask,
                row,
                tile,
                out_ptr,
                tile_max_ptr,
                tile_id_ptr,
                out_row_stride,
                vocab_size,
                NUM_TILES,
                ARGMAX,
            )


@triton.jit(do_not_specialize=["out_stride"])
def _reduce_penalty_tile_argmax(
    tile_max_ptr,
    tile_id_ptr,
    out_ptr,
    out_stride,
    vocab_size: tl.constexpr,
    NUM_TILES: tl.constexpr,
    TILES_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tiles = tl.arange(0, TILES_PAD)
    mask = tiles < NUM_TILES
    offsets = row * NUM_TILES + tiles
    scores = tl.load(tile_max_ptr + offsets, mask=mask, other=float("-inf"))
    tokens = tl.load(tile_id_ptr + offsets, mask=mask, other=vocab_size)
    best_score = tl.max(scores, axis=0)
    token = tl.min(tl.where(mask & (scores == best_score), tokens, vocab_size), axis=0)
    tl.store(out_ptr + row * out_stride, token)


def _penalty_tile_geometry(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    num_tokens_per_req: int,
    sanitize_mode: str,
) -> tuple[int, int, int]:
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D, got {logits.ndim}D")
    rows, vocab_size = logits.shape
    if not 0 < vocab_size <= torch.iinfo(torch.int32).max:
        raise ValueError(f"vocab_size={vocab_size} must fit in a positive int32")
    if num_tokens_per_req <= 0 or rows % num_tokens_per_req:
        raise ValueError(
            f"rows={rows} must be divisible by num_tokens_per_req={num_tokens_per_req}"
        )
    bs = rows // num_tokens_per_req
    if req_pool_indices.shape != (bs,):
        raise ValueError(f"req_pool_indices must have shape ({bs},)")
    if sanitize_mode not in _SANITIZE_MODES:
        raise ValueError(f"invalid sanitize_mode={sanitize_mode!r}")
    tile_v = min(_TILE_V_PEN, max(64, triton.next_power_of_2(vocab_size)))
    return bs, tile_v, triton.cdiv(vocab_size, tile_v)


def _launch_penalty_tiles(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    rep_pen_pool: torch.Tensor,
    freq_pen_pool: torch.Tensor,
    pres_pen_pool: torch.Tensor,
    *,
    temp_pool: torch.Tensor | None,
    top_k_pool: torch.Tensor | None,
    has_logit_bias_pool: torch.Tensor | None,
    candidates: torch.Tensor | None = None,
    num_tokens_per_req: int,
    sanitize_mode: str,
    out: torch.Tensor,
    tile_max: torch.Tensor | None,
    tile_ids: torch.Tensor | None,
    bs: int,
    tile_v: int,
    num_tiles: int,
) -> None:
    if (
        counts.ndim != 2
        or counts.shape[1] != logits.shape[1]
        or counts.stride(1) != 1
        or logit_bias.shape != counts.shape
        or logit_bias.stride(1) != 1
    ):
        raise ValueError(
            "counts and logit_bias must have matching contiguous vocab rows"
        )
    if candidates is not None and (
        candidates.shape != (bs, num_tokens_per_req)
        or candidates.device != logits.device
        or candidates.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "candidates must be integer token IDs shaped [bs, num_tokens_per_req] "
            "on the logits device"
        )
    if logits.stride(1) != 1:
        # _fused_nan_penalties_bias_kernel reads contiguous vocab tiles; non-unit
        # column strides would overflow UB during Ascend scatter vectorization.
        logits = logits.contiguous()
    argmax = tile_max is not None
    _fused_nan_penalties_bias_kernel[(bs, num_tiles)](
        logits,
        out,
        out if tile_max is None else tile_max,
        out if tile_ids is None else tile_ids,
        req_pool_indices,
        counts,
        logit_bias,
        req_pool_indices if has_logit_bias_pool is None else has_logit_bias_pool,
        rep_pen_pool,
        freq_pen_pool,
        pres_pen_pool,
        rep_pen_pool if temp_pool is None else temp_pool,
        req_pool_indices if top_k_pool is None else top_k_pool,
        req_pool_indices if candidates is None else candidates,
        logits_row_stride=logits.stride(0),
        out_row_stride=0 if argmax else out.stride(0),
        indices_stride=req_pool_indices.stride(0),
        candidate_row_stride=0 if candidates is None else candidates.stride(0),
        candidate_col_stride=0 if candidates is None else candidates.stride(1),
        vocab_size=logits.shape[1],
        counts_row_stride=counts.stride(0),
        bias_row_stride=logit_bias.stride(0),
        TILE_V=tile_v,
        NUM_TILES=num_tiles,
        NUM_TOKENS_PER_REQ=num_tokens_per_req,
        SANITIZE_MODE=_SANITIZE_MODES[sanitize_mode],
        HAS_BIAS_POOL=has_logit_bias_pool is not None,
        HAS_TOP_K_POOL=top_k_pool is not None,
        HAS_CANDIDATES=candidates is not None,
        ARGMAX=argmax,
    )


def fused_nan_penalties_bias_temp(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    rep_pen_pool: torch.Tensor,
    freq_pen_pool: torch.Tensor,
    pres_pen_pool: torch.Tensor,
    temp_pool: torch.Tensor,
    *,
    has_logit_bias_pool: torch.Tensor | None = None,
    top_k_pool: torch.Tensor | None = None,
    candidates: torch.Tensor | None = None,
    num_tokens_per_req: int = 1,
    sanitize_mode: str = "nonfinite",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return float32 logits with sanitization, pooled modifiers and temperature.

    Rows are grouped by request and the request selects its history counts,
    bias, repetition/frequency/presence penalties and temperature by pool slot.
    Optional true entries of has_logit_bias_pool identify slots with bias.
    If supplied, top_k_pool keeps top-k=1 rows at their unscaled scores.
    When candidates is provided for chain verification, each row includes the
    draft prefix preceding it when applying penalties.
    sanitize_mode selects which nonfinite input logits to replace.
    out can reuse a float32 logits buffer with a contiguous vocabulary axis.
    """
    bs, tile_v, num_tiles = _penalty_tile_geometry(
        logits, req_pool_indices, num_tokens_per_req, sanitize_mode
    )
    if out is None:
        out = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    elif (
        out.shape != logits.shape
        or out.dtype != torch.float32
        or out.device != logits.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            "out must match logits in shape/device with contiguous float32 rows"
        )
    if bs:
        _launch_penalty_tiles(
            logits,
            req_pool_indices,
            counts,
            logit_bias,
            rep_pen_pool,
            freq_pen_pool,
            pres_pen_pool,
            temp_pool=temp_pool,
            top_k_pool=top_k_pool,
            has_logit_bias_pool=has_logit_bias_pool,
            candidates=candidates,
            num_tokens_per_req=num_tokens_per_req,
            sanitize_mode=sanitize_mode,
            out=out,
            tile_max=None,
            tile_ids=None,
            bs=bs,
            tile_v=tile_v,
            num_tiles=num_tiles,
        )
    return out


def fused_nan_penalties_bias_argmax_npu(
    logits: torch.Tensor,
    req_pool_indices: torch.Tensor,
    counts: torch.Tensor,
    logit_bias: torch.Tensor,
    rep_pen_pool: torch.Tensor,
    freq_pen_pool: torch.Tensor,
    pres_pen_pool: torch.Tensor,
    *,
    has_logit_bias_pool: torch.Tensor | None = None,
    candidates: torch.Tensor | None = None,
    num_tokens_per_req: int = 1,
    sanitize_mode: str = "nonfinite",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the lowest-index argmax for every row as int32 token IDs.

    Modifier and sanitizer inputs follow fused_nan_penalties_bias_temp.
    Each tile emits only its maximum and winning index for a final reduction.
    out can reuse a caller-owned int32 vector of length logits.shape[0].
    """
    bs, tile_v, num_tiles = _penalty_tile_geometry(
        logits, req_pool_indices, num_tokens_per_req, sanitize_mode
    )
    rows, vocab_size = logits.shape
    if out is None:
        out = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    elif (
        out.shape != (rows,) or out.dtype != torch.int32 or out.device != logits.device
    ):
        raise ValueError("out must be int32 with shape [rows] on the logits device")
    if not bs:
        return out

    # Call-local eager scratch or graph-private capture storage.
    tile_max = torch.empty((rows, num_tiles), dtype=torch.float32, device=logits.device)
    tile_ids = torch.empty_like(tile_max, dtype=torch.int32)
    _launch_penalty_tiles(
        logits,
        req_pool_indices,
        counts,
        logit_bias,
        rep_pen_pool,
        freq_pen_pool,
        pres_pen_pool,
        temp_pool=None,
        top_k_pool=None,
        has_logit_bias_pool=has_logit_bias_pool,
        candidates=candidates,
        num_tokens_per_req=num_tokens_per_req,
        sanitize_mode=sanitize_mode,
        out=out,
        tile_max=tile_max,
        tile_ids=tile_ids,
        bs=bs,
        tile_v=tile_v,
        num_tiles=num_tiles,
    )
    _reduce_penalty_tile_argmax[(rows,)](
        tile_max,
        tile_ids,
        out,
        out_stride=out.stride(0),
        vocab_size=vocab_size,
        NUM_TILES=num_tiles,
        TILES_PAD=max(2, triton.next_power_of_2(num_tiles)),
    )
    return out


@triton.jit(
    do_not_specialize=[
        "probs_row_stride",
        "out_row_stride",
        "logits_row_stride",
        "min_p_stride",
        "top_k_stride",
    ]
)
def _min_p_renorm_kernel(
    probs_ptr,
    min_p_ptr,
    top_k_ptr,
    logits_ptr,
    out_ptr,
    probs_row_stride,
    out_row_stride,
    logits_row_stride,
    min_p_stride,
    top_k_stride,
    vocab_size: tl.constexpr,
    TILE_V: tl.constexpr,
    HAS_TOP_K: tl.constexpr,
    HAS_LOGITS: tl.constexpr,
    INPLACE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_in = probs_ptr + row * probs_row_stride
    row_out = out_ptr + row * out_row_stride
    offsets = tl.arange(0, TILE_V)
    mp = tl.load(min_p_ptr + row * min_p_stride).to(tl.float32)
    is_top_one = tl.full((), False, tl.int1)
    if HAS_TOP_K:
        is_top_one = tl.load(top_k_ptr + row * top_k_stride) == 1

    if is_top_one:
        if HAS_LOGITS:
            # Native TopK softmax can leave no usable output when its maximum
            # is infinite. Read the logits to detect this even if native
            # output storage retained values from a preceding replay.
            max_score = tl.full((), float("-inf"), tl.float32)
            token = tl.full((), vocab_size, tl.int32)
            row_logits = logits_ptr + row * logits_row_stride
            for start in range(0, vocab_size, TILE_V):
                cols = start + offsets
                mask = cols < vocab_size
                scores = tl.load(row_logits + cols, mask=mask, other=float("-inf"))
                scores = tl.where(_is_nan(scores), float("-inf"), scores)
                tile_max = tl.max(scores, axis=0)
                tile_token = tl.min(
                    tl.where(mask & (scores == tile_max), cols, vocab_size), axis=0
                )
                token = tl.where(
                    (tile_max > max_score) | (token == vocab_size), tile_token, token
                )
                max_score = tl.maximum(max_score, tile_max)
            if (max_score == float("-inf")) | (max_score == float("inf")):
                for start in range(0, vocab_size, TILE_V):
                    cols = start + offsets
                    tl.store(
                        row_out + cols,
                        (cols == token).to(tl.float32),
                        cols < vocab_size,
                    )
    else:
        threshold = tl.full((), 0.0, tl.float32)
        if mp != 0.0:
            max_prob = tl.full((), 0.0, tl.float32)
            for start in range(0, vocab_size, TILE_V):
                cols = start + offsets
                vals = tl.load(row_in + cols, mask=cols < vocab_size, other=0.0)
                max_prob = tl.maximum(max_prob, tl.max(vals, axis=0))
            threshold = max_prob * mp

        retained_sum = tl.full((), 0.0, tl.float32)
        for start in range(0, vocab_size, TILE_V):
            cols = start + offsets
            vals = tl.load(row_in + cols, mask=cols < vocab_size, other=0.0)
            retained_sum += tl.sum(tl.where(vals >= threshold, vals, 0.0), axis=0)
        if (not INPLACE) | (mp != 0.0) | (retained_sum != 1.0):
            denom = tl.maximum(retained_sum, tl.full((), 1.17549435e-38, tl.float32))
            for start in range(0, vocab_size, TILE_V):
                cols = start + offsets
                mask = cols < vocab_size
                vals = tl.load(row_in + cols, mask=mask, other=0.0)
                result = tl.where(vals >= threshold, vals / denom, 0.0)
                tl.store(row_out + cols, result, mask=mask)


def min_p_renorm_prob(
    probs: torch.Tensor,
    min_ps: torch.Tensor,
    *,
    top_ks: torch.Tensor | None = None,
    inplace: bool = False,
    scaled_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Filter float32 probability rows by min-p and normalize retained mass.

    For in-place top-k=1 rows, the supplied probabilities are already one-hot.
    If scaled_logits is supplied, repair rows whose maximum logit is infinite,
    since native top-k softmax does not produce a valid probability in that case.
    """
    if probs.ndim != 2 or probs.dtype != torch.float32 or probs.stride(1) != 1:
        raise ValueError("probs must be a 2D float32 tensor with contiguous vocab rows")
    rows, vocab_size = probs.shape
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if min_ps.shape != (rows,) or min_ps.dtype != torch.float32:
        raise ValueError("min_ps must be float32 with one value per row")
    if top_ks is not None and (top_ks.shape != (rows,) or top_ks.dtype != torch.int32):
        raise ValueError("top_ks must be int32 with one value per row")
    if scaled_logits is not None and (
        not inplace
        or top_ks is None
        or scaled_logits.shape != probs.shape
        or scaled_logits.stride(1) != 1
        or scaled_logits.dtype != torch.float32
        or scaled_logits.device != probs.device
    ):
        raise ValueError(
            "scaled_logits requires matching float32 rows and in-place top-k"
        )
    out = probs if inplace else torch.empty_like(probs)
    if rows == 0:
        return out
    tile_v = min(_TILE_V_MINP, max(64, triton.next_power_of_2(vocab_size)))
    _min_p_renorm_kernel[(rows,)](
        probs,
        min_ps,
        min_ps if top_ks is None else top_ks,
        probs if scaled_logits is None else scaled_logits,
        out,
        probs_row_stride=probs.stride(0),
        out_row_stride=out.stride(0),
        logits_row_stride=0 if scaled_logits is None else scaled_logits.stride(0),
        min_p_stride=min_ps.stride(0),
        top_k_stride=0 if top_ks is None else top_ks.stride(0),
        vocab_size=vocab_size,
        TILE_V=tile_v,
        HAS_TOP_K=inplace and top_ks is not None,
        HAS_LOGITS=scaled_logits is not None,
        INPLACE=inplace,
    )
    return out


@triton.jit(
    do_not_specialize=[
        "candidate_stride",
        "coin_stride",
        "prob_req_stride",
        "prob_token_stride",
    ]
)
def _chain_verify_prefix_kernel(
    predicts_ptr,
    accept_index_ptr,
    accept_len_ptr,
    candidates_ptr,
    coins_ptr,
    target_probs_ptr,
    rejected_ids_ptr,
    sample_positions_ptr,
    candidate_stride,
    coin_stride,
    prob_req_stride,
    prob_token_stride,
    NUM_TOKENS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    THRESHOLD_SINGLE: tl.constexpr,
    THRESHOLD_ACC: tl.constexpr,
    LEN_OFFSET: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * NUM_TOKENS
    tl.store(accept_index_ptr + base, base.to(tl.int32))

    prob_row = target_probs_ptr + row * prob_req_stride
    coin_row = coins_ptr + row * coin_stride
    coin = tl.load(coin_row).to(tl.float32)
    active = tl.full((), 1, tl.int32)
    accepted_count = tl.full((), 0, tl.int32)
    rejected_id = tl.full((), -1, tl.int32)
    sample_pos = tl.full((), NUM_TOKENS - 1, tl.int32)

    for idx in tl.static_range(1, NUM_TOKENS):
        draft_id = tl.load(candidates_ptr + row * candidate_stride + idx)
        in_vocab = (draft_id >= 0) & (draft_id < VOCAB_SIZE)
        tprob = tl.load(prob_row + draft_id, mask=in_vocab & (active != 0), other=0.0)
        accepted = (
            (active != 0)
            & in_vocab
            & ((tprob >= THRESHOLD_SINGLE) | (coin <= tprob / THRESHOLD_ACC))
        )
        rejected = (active != 0) & ~accepted
        tl.store(predicts_ptr + base + idx - 1, draft_id, mask=accepted)
        tl.store(
            accept_index_ptr + base + idx,
            tl.where(accepted, (base + idx).to(tl.int32), -1),
        )
        accepted_count += accepted.to(tl.int32)
        rejected_id = tl.where(rejected, draft_id, rejected_id)
        sample_pos = tl.where(rejected, idx - 1, sample_pos)
        prob_row += tl.where(accepted, prob_token_stride, 0)
        coin = tl.where(accepted, tl.load(coin_row + idx).to(tl.float32), coin)
        active = accepted.to(tl.int32)

    tl.store(accept_len_ptr + row, accepted_count + LEN_OFFSET)
    tl.store(rejected_ids_ptr + row, rejected_id)
    tl.store(sample_positions_ptr + row, sample_pos)


@triton.jit(do_not_specialize=["prob_req_stride", "prob_token_stride"])
def _chain_partial_sums_kernel(
    target_probs_ptr,
    partial_sums_ptr,
    rejected_ids_ptr,
    sample_positions_ptr,
    prob_req_stride,
    prob_token_stride,
    partial_row_stride: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    TILE_V: tl.constexpr,
    MASK_NEEDED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    pos = tl.load(sample_positions_ptr + row).to(tl.int64)
    rej = tl.load(rejected_ids_ptr + row)
    cols = tile * TILE_V + tl.arange(0, TILE_V)
    prob_row = target_probs_ptr + row * prob_req_stride + pos * prob_token_stride
    if MASK_NEEDED:
        mask = cols < VOCAB_SIZE
        vals = tl.load(
            prob_row + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    else:
        vals = tl.load(prob_row + cols).to(tl.float32)
    vals = tl.where(cols == rej, 0.0, vals)
    tl.store(partial_sums_ptr + row * partial_row_stride + tile, tl.sum(vals, axis=0))


@triton.jit(do_not_specialize=["prob_req_stride", "prob_token_stride", "coin_stride"])
def _chain_select_block_and_token_kernel(
    predicts_ptr,
    target_probs_ptr,
    partial_sums_ptr,
    final_coins_ptr,
    rejected_ids_ptr,
    sample_positions_ptr,
    prob_req_stride,
    prob_token_stride,
    coin_stride,
    partial_row_stride: tl.constexpr,
    num_tiles: tl.constexpr,
    TILES_PAD: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    TILE_V: tl.constexpr,
    MASK_NEEDED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * NUM_TOKENS
    offs_b = tl.arange(0, TILES_PAD)
    mask_b = offs_b < num_tiles
    pvals = tl.load(
        partial_sums_ptr + row * partial_row_stride + offs_b,
        mask=mask_b,
        other=0.0,
    ).to(tl.float32)
    prefix_b = tl.cumsum(pvals, axis=0)
    coin = tl.load(final_coins_ptr + row * coin_stride).to(tl.float32)
    target = tl.minimum(coin, 0.9999999403953552) * tl.sum(pvals, axis=0)
    sel_block = tl.min(
        tl.where(mask_b & (prefix_b > target), offs_b, num_tiles - 1), axis=0
    )
    before = tl.sum(tl.where(mask_b & (offs_b < sel_block), pvals, 0.0), axis=0)
    residual = target - before

    pos = tl.load(sample_positions_ptr + row).to(tl.int64)
    rej = tl.load(rejected_ids_ptr + row)
    cols = sel_block * TILE_V + tl.arange(0, TILE_V)
    prob_row = target_probs_ptr + row * prob_req_stride + pos * prob_token_stride
    if MASK_NEEDED:
        mask_v = cols < VOCAB_SIZE
        vals = tl.load(
            prob_row + cols,
            mask=mask_v,
            other=0.0,
        ).to(tl.float32)
    else:
        vals = tl.load(prob_row + cols).to(tl.float32)
    vals = tl.where(cols == rej, 0.0, vals)
    prefix_v = tl.cumsum(vals, axis=0)
    if MASK_NEEDED:
        token = tl.min(
            tl.where(mask_v & (prefix_v > residual), cols, VOCAB_SIZE - 1), axis=0
        )
    else:
        token = tl.min(tl.where(prefix_v > residual, cols, VOCAB_SIZE - 1), axis=0)
    tl.store(predicts_ptr + base + pos, token)


@triton.jit(do_not_specialize=["probs_row_stride"])
def _sample_partial_sums_kernel(
    probs_ptr,
    partial_sums_ptr,
    probs_row_stride,
    partial_row_stride: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    TILE_V: tl.constexpr,
    MASK_NEEDED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * TILE_V + tl.arange(0, TILE_V)
    if MASK_NEEDED:
        mask = cols < VOCAB_SIZE
        vals = tl.load(
            probs_ptr + row * probs_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    else:
        vals = tl.load(probs_ptr + row * probs_row_stride + cols).to(tl.float32)
    tl.store(partial_sums_ptr + row * partial_row_stride + tile, tl.sum(vals, axis=0))


@triton.jit(do_not_specialize=["probs_row_stride", "coin_stride", "out_stride"])
def _sample_select_block_and_token_kernel(
    probs_ptr,
    partial_sums_ptr,
    coins_ptr,
    out_ptr,
    probs_row_stride,
    coin_stride,
    out_stride,
    partial_row_stride: tl.constexpr,
    num_tiles: tl.constexpr,
    TILES_PAD: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    TILE_V: tl.constexpr,
    MASK_NEEDED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_b = tl.arange(0, TILES_PAD)
    mask_b = offs_b < num_tiles
    pvals = tl.load(
        partial_sums_ptr + row * partial_row_stride + offs_b,
        mask=mask_b,
        other=0.0,
    ).to(tl.float32)
    prefix_b = tl.cumsum(pvals, axis=0)
    coin = tl.load(coins_ptr + row * coin_stride).to(tl.float32)
    target = tl.minimum(coin, 0.9999999403953552) * tl.sum(pvals, axis=0)
    sel_block = tl.min(
        tl.where(mask_b & (prefix_b > target), offs_b, num_tiles - 1), axis=0
    )
    before = tl.sum(tl.where(mask_b & (offs_b < sel_block), pvals, 0.0), axis=0)
    residual = target - before

    cols = sel_block * TILE_V + tl.arange(0, TILE_V)
    if MASK_NEEDED:
        mask_v = cols < VOCAB_SIZE
        vals = tl.load(
            probs_ptr + row * probs_row_stride + cols,
            mask=mask_v,
            other=0.0,
        ).to(tl.float32)
    else:
        vals = tl.load(probs_ptr + row * probs_row_stride + cols).to(tl.float32)
    prefix_v = tl.cumsum(vals, axis=0)
    if MASK_NEEDED:
        token = tl.min(
            tl.where(mask_v & (prefix_v > residual), cols, VOCAB_SIZE - 1), axis=0
        )
    else:
        token = tl.min(tl.where(prefix_v > residual, cols, VOCAB_SIZE - 1), axis=0)
    tl.store(out_ptr + row * out_stride, token)


@triton.jit(do_not_specialize=["bs", "pool_stride", "predict_stride", "length_stride"])
def _accum_counts_kernel(
    counts_ptr,
    pool_indices_ptr,
    predicts_ptr,
    accept_len_ptr,
    bs,
    pool_stride,
    predict_stride,
    length_stride,
    counts_row_stride: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    SINGLE: tl.constexpr,
):
    # One program serializes updates when batches repeat a pool slot or token.
    for batch_row in range(bs):
        row = batch_row.to(tl.int64)
        pool_idx = tl.load(pool_indices_ptr + row * pool_stride).to(tl.int64)
        length = tl.full((), 1, tl.int32)
        if not SINGLE:
            length = tl.load(accept_len_ptr + row * length_stride)
        base = row * NUM_TOKENS
        for j in tl.static_range(NUM_TOKENS):
            if j < length:
                token = tl.load(predicts_ptr + (base + j) * predict_stride)
                if (token >= 0) & (token < VOCAB_SIZE):
                    offset = pool_idx * counts_row_stride + token
                    count = tl.load(counts_ptr + offset)
                    tl.store(counts_ptr + offset, count + 1)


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


def accumulate_accepted_prefix_npu(
    counts: torch.Tensor,
    pool_indices: torch.Tensor,
    predicts: torch.Tensor,
    accept_length: torch.Tensor,
    num_tokens_per_req: int,
) -> None:
    """Count each emitted token in the accepted prefix of a request."""
    bs = pool_indices.shape[0]
    if bs:
        predicts = predicts.view(-1)
        _accum_counts_kernel[(1,)](
            counts,
            pool_indices,
            predicts,
            accept_length,
            bs=bs,
            pool_stride=pool_indices.stride(0),
            predict_stride=predicts.stride(0),
            length_stride=accept_length.stride(0),
            counts_row_stride=counts.stride(0),
            NUM_TOKENS=num_tokens_per_req,
            VOCAB_SIZE=counts.shape[1],
            SINGLE=False,
        )


def accumulate_counts_single_npu(
    counts: torch.Tensor,
    pool_indices: torch.Tensor,
    tokens: torch.Tensor,
) -> None:
    """Count one emitted token for each request's history slot."""
    bs = pool_indices.shape[0]
    if bs:
        _accum_counts_kernel[(1,)](
            counts,
            pool_indices,
            tokens,
            tokens,
            bs=bs,
            pool_stride=pool_indices.stride(0),
            predict_stride=tokens.stride(0),
            length_stride=0,
            counts_row_stride=counts.stride(0),
            NUM_TOKENS=1,
            VOCAB_SIZE=counts.shape[1],
            SINGLE=True,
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


@dataclass(frozen=True)
class SamplingWorkspace:
    """Retain the operator-allocated scratch tensors across graph replay."""

    partial_sums: torch.Tensor
    selected_blocks: torch.Tensor
    residuals: torch.Tensor
    rejected_ids: torch.Tensor
    sample_positions: torch.Tensor

    @classmethod
    def create(cls, max_rows: int, vocab_size: int, device: torch.device | str):
        return cls(
            *torch.ops.custom.npu_sampling_workspace(
                max_rows, vocab_size, torch.device(device)
            )
        )


def fused_topk_topp_renorm(probs, top_ks, top_ps, *, out=None):
    """Filter each row through the native top-k/top-p operator."""
    if out is not None and (
        out.shape != probs.shape
        or out.dtype != torch.float32
        or out.device != probs.device
    ):
        raise ValueError(
            "out must match probs in shape and device and have float32 dtype"
        )
    result = torch.ops.custom.fused_topk_topp_renorm(probs, top_ks, top_ps)
    if out is not None:
        out.copy_(result)
        return out
    return result


def sample_from_probs(probs, coins, workspace, *, out=None):
    """Sample using caller-provided coins, outputs and retained scratch."""
    if probs.ndim != 2 or probs.dtype != torch.float32 or probs.stride(1) != 1:
        raise ValueError("probs must be a 2D float32 tensor with contiguous vocab rows")
    rows, vocab_size = probs.shape
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if coins.shape != (rows,) or coins.dtype != torch.float32:
        raise ValueError("coins must be float32 with shape [rows]")
    if out is None:
        out = torch.empty((rows,), dtype=torch.int32, device=probs.device)
    elif out.shape != (rows,) or out.dtype != torch.int32 or out.device != probs.device:
        raise ValueError("out must be int32 with shape [rows] on the probs device")
    if rows == 0:
        return out
    tile_v = min(_TILE_V_CHAIN, max(64, triton.next_power_of_2(vocab_size)))
    num_tiles = triton.cdiv(vocab_size, tile_v)
    if (
        workspace.partial_sums.shape[0] < rows
        or workspace.partial_sums.shape[1] < num_tiles
    ):
        raise ValueError("sampling workspace is too small")
    mask_needed = (vocab_size % tile_v) != 0
    _sample_partial_sums_kernel[(rows, num_tiles)](
        probs,
        workspace.partial_sums,
        probs_row_stride=probs.stride(0),
        partial_row_stride=workspace.partial_sums.stride(0),
        VOCAB_SIZE=vocab_size,
        TILE_V=tile_v,
        MASK_NEEDED=mask_needed,
    )
    _sample_select_block_and_token_kernel[(rows,)](
        probs,
        workspace.partial_sums,
        coins,
        out,
        probs_row_stride=probs.stride(0),
        coin_stride=coins.stride(0),
        out_stride=out.stride(0),
        partial_row_stride=workspace.partial_sums.stride(0),
        num_tiles=num_tiles,
        TILES_PAD=max(2, triton.next_power_of_2(num_tiles)),
        VOCAB_SIZE=vocab_size,
        TILE_V=tile_v,
        MASK_NEEDED=mask_needed,
    )
    return out


def chain_speculative_sampling_target_only(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    workspace,
    *,
    threshold_single=1.0,
    threshold_acc=1.0,
    increment_accept_len=False,
):
    """Verify a chain with fused prefix/block/token kernels and caller-owned outputs."""
    if candidates.ndim != 2:
        raise ValueError("candidates must be 2D")
    batch_size, num_tokens = candidates.shape
    if target_probs.ndim != 3 or target_probs.shape[:2] != candidates.shape:
        raise ValueError("target_probs must have shape [batch, tokens, vocab]")
    if target_probs.dtype != torch.float32 or target_probs.stride(2) != 1:
        raise ValueError("target_probs must have contiguous float32 vocab rows")
    if uniform_samples.shape != candidates.shape:
        raise ValueError("uniform_samples must match candidates")
    if uniform_samples_for_final_sampling.shape != (batch_size,):
        raise ValueError("final uniform samples must have shape [batch]")
    if candidates.dtype != torch.int32 or candidates.stride(1) != 1:
        raise ValueError("candidates must have contiguous int32 token rows")
    if uniform_samples.dtype != torch.float32 or uniform_samples.stride(1) != 1:
        raise ValueError("uniform_samples must have contiguous float32 token rows")
    if uniform_samples_for_final_sampling.dtype != torch.float32:
        raise ValueError("final uniform samples must be float32")
    if num_tokens <= 0 or batch_size * num_tokens > torch.iinfo(torch.int32).max:
        raise ValueError("packed token count must fit in a positive int32")
    if (
        predicts.numel() < batch_size * num_tokens
        or accept_index.shape != candidates.shape
        or accept_token_num.shape != (batch_size,)
        or any(
            tensor.dtype != torch.int32 or not tensor.is_contiguous()
            for tensor in (predicts, accept_index, accept_token_num)
        )
    ):
        raise ValueError(
            "verify outputs must be contiguous int32 buffers for the batch"
        )
    if threshold_acc <= 0:
        raise ValueError("threshold_acc must be positive")
    if batch_size == 0:
        return

    vocab_size = target_probs.shape[-1]
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    tile_v = min(_TILE_V_CHAIN, max(64, triton.next_power_of_2(vocab_size)))
    num_tiles = triton.cdiv(vocab_size, tile_v)
    if (
        workspace.partial_sums.shape[0] < batch_size
        or workspace.partial_sums.shape[1] < num_tiles
    ):
        raise ValueError("sampling workspace is too small")
    mask_needed = (vocab_size % tile_v) != 0

    _chain_verify_prefix_kernel[(batch_size,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        uniform_samples,
        target_probs,
        workspace.rejected_ids,
        workspace.sample_positions,
        candidate_stride=candidates.stride(0),
        coin_stride=uniform_samples.stride(0),
        prob_req_stride=target_probs.stride(0),
        prob_token_stride=target_probs.stride(1),
        NUM_TOKENS=num_tokens,
        VOCAB_SIZE=vocab_size,
        THRESHOLD_SINGLE=threshold_single,
        THRESHOLD_ACC=threshold_acc,
        LEN_OFFSET=1 if increment_accept_len else 0,
    )
    _chain_partial_sums_kernel[(batch_size, num_tiles)](
        target_probs,
        workspace.partial_sums,
        workspace.rejected_ids,
        workspace.sample_positions,
        prob_req_stride=target_probs.stride(0),
        prob_token_stride=target_probs.stride(1),
        partial_row_stride=workspace.partial_sums.stride(0),
        VOCAB_SIZE=vocab_size,
        TILE_V=tile_v,
        MASK_NEEDED=mask_needed,
    )
    _chain_select_block_and_token_kernel[(batch_size,)](
        predicts,
        target_probs,
        workspace.partial_sums,
        uniform_samples_for_final_sampling,
        workspace.rejected_ids,
        workspace.sample_positions,
        prob_req_stride=target_probs.stride(0),
        prob_token_stride=target_probs.stride(1),
        coin_stride=uniform_samples_for_final_sampling.stride(0),
        partial_row_stride=workspace.partial_sums.stride(0),
        num_tiles=num_tiles,
        TILES_PAD=max(2, triton.next_power_of_2(num_tiles)),
        NUM_TOKENS=num_tokens,
        VOCAB_SIZE=vocab_size,
        TILE_V=tile_v,
        MASK_NEEDED=mask_needed,
    )


def verify_chain_greedy(
    predicts, accept_index, accept_token_num, candidates, target_predict
):
    """Verify the greedy prefix into the caller-owned output tensors."""
    if candidates.ndim != 2 or candidates.shape[1] <= 0:
        raise ValueError("candidates must have a positive token width")
    if candidates.numel() > torch.iinfo(torch.int32).max:
        raise ValueError("packed token count must fit in int32")
    torch.ops.custom.npu_verify_chain_greedy(
        predicts,
        accept_index,
        accept_token_num,
        candidates.contiguous(),
        target_predict.contiguous(),
    )


__all__ = [
    "SamplingWorkspace",
    "accumulate_accepted_prefix_npu",
    "accumulate_counts_single_npu",
    "chain_speculative_sampling_target_only",
    "fused_nan_penalties_bias_argmax_npu",
    "fused_nan_penalties_bias_temp",
    "fused_topk_topp_renorm",
    "mark_spec_candidates_drafted_npu",
    "min_p_renorm_prob",
    "nan_audit_decode_npu",
    "nan_merge_oov_decode_npu",
    "sample_from_probs",
    "verify_chain_greedy",
]
