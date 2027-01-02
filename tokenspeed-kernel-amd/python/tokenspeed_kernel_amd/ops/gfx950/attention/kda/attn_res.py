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

"""Fused Kimi K3 AttnRes mixing and optional output RMSNorm for gfx950."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, tl
from tokenspeed_kernel_amd.launch_cache import cached_launch

cdna4 = gl.amd.cdna4
_BLOCK_H = gl.constexpr(8192)
_LOAD_ELEMS = gl.constexpr(2)
# Through decode batches a row's serial snapshot chain, not bandwidth, bounds the mix,
# so from this many snapshots decode folds two per reduction round. Wider batches
# fill the CUs, where the single-snapshot loop streams faster.
_DECODE_CHUNK = 2
_DECODE_CHUNK_WARPS = 4
_DECODE_CHUNK_MIN_BLOCKS = 5
_DECODE_CHUNK_MAX_TOKENS = 192


@gluon.jit
def _attn_res_accumulate(
    value,
    scorer,
    max_logit,
    denominator,
    mixed,
    H: gl.constexpr,
    SCORE_EPS: gl.constexpr,
):
    """Fold one candidate into a normalized online softmax mixture."""
    square_sum = gl.sum(value * value, axis=0)
    dot = gl.sum(value * scorer, axis=0)
    score = dot * gl.rsqrt(square_sum / H + SCORE_EPS)
    score_delta = score - max_logit
    relative_scale = gl.exp2(-gl.abs(score_delta) * 1.4426950408889634)
    candidate_is_max = score_delta > 0.0
    old_scale = gl.where(candidate_is_max, relative_scale, 1.0)
    candidate_scale = gl.where(candidate_is_max, 1.0, relative_scale)
    denominator = denominator * old_scale + candidate_scale
    candidate_weight = candidate_scale / denominator
    mixed += candidate_weight * (value - mixed)
    return gl.maximum(max_logit, score), denominator, mixed


@gluon.jit
def _attn_res_mix_gfx950(
    prefix,
    block_residual,
    res_weight,
    score_rms_weight,
    output_rms_weight,
    token,
    hidden,
    hidden_mask,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    H: gl.constexpr,
    N: gl.constexpr,
    SCORE_EPS: gl.constexpr,
    OUTPUT_EPS: gl.constexpr,
):
    """Mix candidates and normalize, retaining both existing BF16 boundaries."""
    mixed = _attn_res_blend_gfx950(
        prefix,
        block_residual,
        res_weight,
        score_rms_weight,
        token,
        hidden,
        hidden_mask,
        stride_block_t,
        stride_block_n,
        H,
        N,
        SCORE_EPS,
    )
    return _attn_res_output_norm(
        mixed, output_rms_weight, hidden, hidden_mask, H, OUTPUT_EPS
    )


@gluon.jit
def _attn_res_blend_gfx950(
    prefix,
    block_residual,
    res_weight,
    score_rms_weight,
    token,
    hidden,
    hidden_mask,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    H: gl.constexpr,
    N: gl.constexpr,
    SCORE_EPS: gl.constexpr,
):
    """The FP32 softmax mixture of the candidates."""
    prefix = prefix.to(gl.float32)
    if N == 1:
        mixed = prefix
    else:
        scorer = cdna4.buffer_load(
            res_weight, hidden.to(gl.int32), mask=hidden_mask, other=0.0
        ).to(gl.float32)
        scorer *= cdna4.buffer_load(
            score_rms_weight, hidden.to(gl.int32), mask=hidden_mask, other=0.0
        ).to(gl.float32)
        # Consume the resident prefix first so it becomes the running mixture.
        mixed = prefix
        square_sum = gl.sum(prefix * prefix, axis=0)
        dot = gl.sum(prefix * scorer, axis=0)
        max_logit = dot * gl.rsqrt(square_sum / H + SCORE_EPS)
        denominator = 1.0
        # A runtime loop keeps two block snapshots live: the one being folded
        # and the next one in flight. Unrolling lets the compiler hoist every
        # snapshot load and halves occupancy.
        offsets = (token * stride_block_t + hidden).to(gl.int32)
        value = cdna4.buffer_load(block_residual, offsets, mask=hidden_mask, other=0.0)
        for candidate in range(1, N - 1):
            # The stride fits int32, but candidate * stride can exceed it at large T.
            following = cdna4.buffer_load(
                block_residual + candidate * stride_block_n.to(gl.int64),
                offsets,
                mask=hidden_mask,
                other=0.0,
            )
            max_logit, denominator, mixed = _attn_res_accumulate(
                value.to(gl.float32),
                scorer,
                max_logit,
                denominator,
                mixed,
                H,
                SCORE_EPS,
            )
            value = following
        max_logit, denominator, mixed = _attn_res_accumulate(
            value.to(gl.float32), scorer, max_logit, denominator, mixed, H, SCORE_EPS
        )
    return mixed


@gluon.jit
def _attn_res_output_norm(
    mixed, output_rms_weight, hidden, hidden_mask, H: gl.constexpr, OUTPUT_EPS
):
    mixed = mixed.to(gl.bfloat16).to(gl.float32)
    inverse_rms = gl.rsqrt(gl.sum(mixed * mixed, axis=0) / H + OUTPUT_EPS)
    output_weight = cdna4.buffer_load(
        output_rms_weight, hidden.to(gl.int32), mask=hidden_mask, other=0.0
    ).to(gl.float32)
    return (mixed * inverse_rms * output_weight).to(gl.bfloat16)


@gluon.jit
def _attn_res_load_chunk(
    block_residual,
    offsets,
    hidden_mask,
    chunk,
    candidate,
    stride_block_n,
    BLOCKS: gl.constexpr,
    CHUNK: gl.constexpr,
):
    index = chunk * CHUNK + candidate
    rows = block_residual + index.to(gl.int64)[:, None] * stride_block_n
    return gl.load(
        rows + offsets[None, :],
        mask=(index < BLOCKS)[:, None] & hidden_mask[None, :],
        other=0.0,
    )


@gluon.jit
def _attn_res_fold_chunk(
    value,
    chunk,
    candidate,
    scorer,
    max_logit,
    denominator,
    weighted,
    H: gl.constexpr,
    BLOCKS: gl.constexpr,
    CHUNK: gl.constexpr,
    SCORE_EPS: gl.constexpr,
):
    """Fold CHUNK snapshots into an unnormalized online softmax sum at once."""
    value = value.to(gl.float32)
    square_sum = gl.sum(value * value, axis=1)
    dot = gl.sum(value * scorer[None, :], axis=1)
    score = dot * gl.rsqrt(square_sum / H + SCORE_EPS)
    score = gl.where(chunk * CHUNK + candidate < BLOCKS, score, float("-inf"))
    new_max = gl.maximum(max_logit, gl.max(score, axis=0))
    old_scale = gl.exp2((max_logit - new_max) * 1.4426950408889634)
    scale = gl.exp2((score - new_max) * 1.4426950408889634)
    denominator = denominator * old_scale + gl.sum(scale, axis=0)
    weighted = weighted * old_scale + gl.sum(scale[:, None] * value, axis=0)
    return new_max, denominator, weighted


@gluon.jit
def _attn_res_blend_chunked_gfx950(
    prefix,
    block_residual,
    res_weight,
    score_rms_weight,
    token,
    hidden,
    hidden_mask,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    H: gl.constexpr,
    N: gl.constexpr,
    SCORE_EPS: gl.constexpr,
    CHUNK: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """``_attn_res_blend_gfx950`` folding CHUNK snapshots per reduction round.

    Each round's loads and score reductions are shared by CHUNK candidates and
    the next round's snapshots are in flight while one folds, so a decode row
    waits on N / CHUNK rounds rather than N. The softmax sum is unnormalized
    until the end, so results match the per-candidate fold to FP32 rounding.
    """
    BLOCKS: gl.constexpr = N - 1
    CHUNKS: gl.constexpr = (BLOCKS + CHUNK - 1) // CHUNK
    candidate = gl.arange(0, CHUNK, layout=gl.SliceLayout(1, LAYOUT))
    prefix = prefix.to(gl.float32)
    scorer = cdna4.buffer_load(
        res_weight, hidden.to(gl.int32), mask=hidden_mask, other=0.0
    ).to(gl.float32)
    scorer *= cdna4.buffer_load(
        score_rms_weight, hidden.to(gl.int32), mask=hidden_mask, other=0.0
    ).to(gl.float32)
    square_sum = gl.sum(prefix * prefix, axis=0)
    max_logit = gl.sum(prefix * scorer, axis=0) * gl.rsqrt(square_sum / H + SCORE_EPS)
    gl.static_assert(N > 1)
    denominator = 1.0
    weighted = prefix
    offsets = token * stride_block_t + hidden
    value = _attn_res_load_chunk(
        block_residual,
        offsets,
        hidden_mask,
        0,
        candidate,
        stride_block_n,
        BLOCKS,
        CHUNK,
    )
    for chunk in range(1, CHUNKS):
        following = _attn_res_load_chunk(
            block_residual,
            offsets,
            hidden_mask,
            chunk,
            candidate,
            stride_block_n,
            BLOCKS,
            CHUNK,
        )
        max_logit, denominator, weighted = _attn_res_fold_chunk(
            value,
            chunk - 1,
            candidate,
            scorer,
            max_logit,
            denominator,
            weighted,
            H,
            BLOCKS,
            CHUNK,
            SCORE_EPS,
        )
        value = following
    max_logit, denominator, weighted = _attn_res_fold_chunk(
        value,
        CHUNKS - 1,
        candidate,
        scorer,
        max_logit,
        denominator,
        weighted,
        H,
        BLOCKS,
        CHUNK,
        SCORE_EPS,
    )
    return weighted / denominator


def _attn_res_launch_metadata(grid, kernel, args):
    tensors_per_element = (
        args["N"]
        + 2
        + 2 * int(args["N"] > 1)
        + 2 * int(args["HAS_DELTA"])
        + int(args["WRITE_BLOCK"])
    )
    return {"name": kernel.name, "bytes": grid[0] * args["H"] * tensors_per_element * 2}


@cached_launch
@gluon.jit(launch_metadata=_attn_res_launch_metadata)
def gluon_attn_res_fwd_gfx950(
    layer_residual,
    delta,
    block_residual,
    res_weight,
    score_rms_weight,
    output_rms_weight,
    output,
    stride_layer_t: gl.constexpr,
    stride_delta_t: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
    N: gl.constexpr,
    BLOCK_WRITE_IDX: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    SCORE_EPS: gl.constexpr,
    OUTPUT_NORM: gl.constexpr,
    OUTPUT_EPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    CHUNK: gl.constexpr,
):
    token = gl.program_id(0)
    chunk_layout: gl.constexpr = gl.BlockedLayout(
        [1, _LOAD_ELEMS], [1, 64], [1, NUM_WARPS], [1, 0]
    )
    if CHUNK == 1:
        hidden = gl.arange(
            0,
            _BLOCK_H,
            layout=gl.BlockedLayout([_LOAD_ELEMS], [64], [NUM_WARPS], [0]),
        )
    else:
        hidden = gl.arange(0, _BLOCK_H, layout=gl.SliceLayout(0, chunk_layout))
    hidden_mask = hidden < H

    prefix = cdna4.buffer_load(
        layer_residual,
        (token * stride_layer_t + hidden).to(gl.int32),
        mask=hidden_mask,
        other=0.0,
    ).to(gl.float32)
    if HAS_DELTA:
        prefix += cdna4.buffer_load(
            delta,
            (token * stride_delta_t + hidden).to(gl.int32),
            mask=hidden_mask,
            other=0.0,
        ).to(gl.float32)
        prefix = prefix.to(layer_residual.dtype.element_ty).to(gl.float32)
        cdna4.buffer_store(
            prefix.to(layer_residual.dtype.element_ty),
            layer_residual,
            (token * stride_layer_t + hidden).to(gl.int32),
            mask=hidden_mask,
        )
    if WRITE_BLOCK:
        block_write_ptr = block_residual + BLOCK_WRITE_IDX * stride_block_n.to(gl.int64)
        cdna4.buffer_store(
            prefix.to(block_residual.dtype.element_ty),
            block_write_ptr,
            (token * stride_block_t + hidden).to(gl.int32),
            mask=hidden_mask,
        )

    if CHUNK == 1:
        mixed = _attn_res_blend_gfx950(
            prefix,
            block_residual,
            res_weight,
            score_rms_weight,
            token,
            hidden,
            hidden_mask,
            stride_block_t,
            stride_block_n,
            H,
            N,
            SCORE_EPS,
        )
    else:
        mixed = _attn_res_blend_chunked_gfx950(
            prefix,
            block_residual,
            res_weight,
            score_rms_weight,
            token,
            hidden,
            hidden_mask,
            stride_block_t,
            stride_block_n,
            H,
            N,
            SCORE_EPS,
            CHUNK,
            chunk_layout,
        )
    if OUTPUT_NORM:
        mixed = _attn_res_output_norm(
            mixed, output_rms_weight, hidden, hidden_mask, H, OUTPUT_EPS
        )
    cdna4.buffer_store(
        mixed.to(output.dtype.element_ty),
        output,
        (token * stride_output_t + hidden).to(gl.int32),
        mask=hidden_mask,
    )


def attn_res_rmsnorm_gfx950(
    *,
    layer_residual: torch.Tensor,
    block_residual: torch.Tensor,
    res_weight: torch.Tensor,
    score_rms_weight: torch.Tensor,
    score_eps: float,
    output_rms_weight: torch.Tensor | None,
    output_eps: float,
    num_valid_blocks: int,
    warmup: bool,
    delta: torch.Tensor | None = None,
    block_write_idx: int = -1,
) -> torch.Tensor:
    """Mix AttnRes candidates and apply the following RMSNorm in one launch.

    Without ``output_rms_weight`` the mixture itself is returned, rounded to
    BF16. ``warmup`` prepares both prefill and small-batch warp counts without
    executing additional residual updates.
    """
    tokens, hidden = layer_residual.shape
    if layer_residual.dtype != torch.bfloat16 or hidden not in {
        4096,
        5120,
        6144,
        7168,
        8192,
    }:
        raise ValueError(
            "gfx950 AttnRes requires BF16 input with "
            "H in {4096, 5120, 6144, 7168, 8192}"
        )
    if not 0 <= num_valid_blocks <= 11:
        raise ValueError("gfx950 AttnRes supports at most 11 block snapshots")
    if (
        block_residual.ndim != 3
        or block_residual.shape[0] != tokens
        or block_residual.shape[2] != hidden
    ):
        raise ValueError(
            "gfx950 AttnRes requires token-major block storage [T, blocks, H]"
        )
    if block_residual.shape[1] < num_valid_blocks:
        raise ValueError("num_valid_blocks is outside block_residual")
    if block_write_idx >= 0 and (
        block_write_idx != num_valid_blocks
        or block_write_idx >= block_residual.shape[1]
    ):
        raise ValueError("block_write_idx must append within block_residual")
    if delta is not None and (
        delta.shape != layer_residual.shape
        or delta.dtype != layer_residual.dtype
        or delta.device != layer_residual.device
        or delta.stride(1) != 1
    ):
        raise ValueError("gfx950 AttnRes delta must match layer_residual")
    if layer_residual.stride(1) != 1 or block_residual.stride(2) != 1:
        raise ValueError("gfx950 AttnRes requires a contiguous hidden dimension")

    output = torch.empty_like(layer_residual)
    chunked = (
        tokens <= _DECODE_CHUNK_MAX_TOKENS
        and num_valid_blocks >= _DECODE_CHUNK_MIN_BLOCKS
    )
    chunk = _DECODE_CHUNK if chunked else 1
    num_warps = (
        _DECODE_CHUNK_WARPS
        if chunk > 1
        else (4 if tokens >= 256 or num_valid_blocks <= 1 else 8)
    )
    delta_tensor = layer_residual if delta is None else delta
    launch_args = (
        layer_residual,
        delta_tensor,
        block_residual,
        res_weight,
        score_rms_weight,
        res_weight if output_rms_weight is None else output_rms_weight,
        output,
    )
    launch_kwargs = dict(
        stride_layer_t=layer_residual.stride(0),
        stride_delta_t=delta_tensor.stride(0),
        stride_block_t=block_residual.stride(0),
        stride_block_n=block_residual.stride(1),
        stride_output_t=output.stride(0),
        H=hidden,
        N=num_valid_blocks + 1,
        BLOCK_WRITE_IDX=0 if block_write_idx < 0 else block_write_idx,
        HAS_DELTA=delta is not None,
        WRITE_BLOCK=block_write_idx >= 0,
        SCORE_EPS=score_eps,
        OUTPUT_NORM=output_rms_weight is not None,
        OUTPUT_EPS=output_eps,
        NUM_WARPS=num_warps,
        CHUNK=chunk,
        num_warps=num_warps,
    )
    if warmup:
        # Graph capture can fuse this layer, so it need not visit the ordinary
        # small-batch kernel that an eager serving tail reaches later.
        def prepare(valid_blocks, options):
            variants = [(1, 4)] if valid_blocks <= 1 else [(1, 4), (1, 8)]
            if valid_blocks >= _DECODE_CHUNK_MIN_BLOCKS:
                variants.append((_DECODE_CHUNK, _DECODE_CHUNK_WARPS))
            for variant_chunk, warps in variants:
                compile_ahead(
                    gluon_attn_res_fwd_gfx950,
                    *launch_args,
                    **(
                        options
                        | {
                            "NUM_WARPS": warps,
                            "num_warps": warps,
                            "CHUNK": variant_chunk,
                        }
                    ),
                )

        prepare(num_valid_blocks, launch_kwargs)
        if (
            block_write_idx >= 0
            and num_valid_blocks < 11
            and output_rms_weight is not None
            and delta is None
        ):
            # A large prefill can fuse every mix between snapshot writes.
            # A short final chunk reads the newly appended bank directly,
            # with or without a pending attention delta. The prefix serves
            # as the delta's layout here. No extra updates are launched.
            for has_delta in (False, True):
                prepare(
                    num_valid_blocks + 1,
                    launch_kwargs
                    | {
                        "N": num_valid_blocks + 2,
                        "BLOCK_WRITE_IDX": 0,
                        "WRITE_BLOCK": False,
                        "HAS_DELTA": has_delta,
                    },
                )
    gluon_attn_res_fwd_gfx950[(tokens,)](*launch_args, **launch_kwargs)
    return output


__all__ = ["attn_res_rmsnorm_gfx950"]
