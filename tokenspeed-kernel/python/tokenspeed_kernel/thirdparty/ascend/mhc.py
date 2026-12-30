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


"""Standalone Ascend mHC stages used where the residual stream must be materialized."""

import torch
from deep_gemm import get_num_sms, tf32_hc_prenorm_gemm
from tile_kernels.engram import (
    engram_gate_fwd,
)
from tile_kernels.engram import fused_weight as engram_fused_weight
from tile_kernels.mhc import (
    default_n_splits,
    mhc_post_fwd,
    mhc_pre_apply_mix_fwd,
    mhc_pre_split_mixes_fwd,
    mhc_reduce_partials_and_rmsnorm_fwd,
    mhc_sinkhorn_fwd,
)
from tile_kernels.quant import norm_forward
from tokenspeed_kernel.thirdparty.ascend.tile_kernels import (
    ascend_tile_rmsnorm_fp8_group32,
)


def ascend_tile_mhc_post(x, residual, post, comb):
    hc, hidden = residual.shape[-2:]
    if not residual.numel():
        return torch.empty_like(residual)
    return mhc_post_fwd(
        x.reshape(1, -1, hidden).contiguous(),
        residual.reshape(1, -1, hc, hidden),
        post.reshape(1, -1, hc, 1).contiguous(),
        comb.reshape(1, -1, hc, hc).contiguous(),
    ).view_as(residual)


def _apply_pre(residual, pre):
    hc, hidden = residual.shape[-2:]
    out = residual.new_empty((*residual.shape[:-2], hidden))
    if out.numel():
        mhc_pre_apply_mix_fwd(
            residual.reshape(-1, hc, hidden).contiguous(),
            pre.reshape(-1, hc).contiguous(),
            out.view(-1, hidden),
        )
    return out


def ascend_tile_mhc_apply_pre(residual, pre, *, norm_weight, norm_eps):
    mixed = _apply_pre(residual, pre)
    if norm_weight is None or not mixed.numel():
        return mixed
    normalized, _, _ = norm_forward(
        mixed.view(-1, mixed.size(-1)), norm_weight, norm_eps
    )
    return normalized.view_as(mixed)


def ascend_tile_mhc_apply_pre_fp8_group32(
    residual, pre, norm_weight, norm_eps, *, scale_layout: str
):
    """Collapse streams with RMSNorm and emit canonical group-32 FP8 codes.

    Args:
        residual: Residual streams shaped ``[..., hc, H]``.
        pre: Pre-mix coefficients shaped ``[..., hc]``.
        norm_weight: RMSNorm weight shaped ``[H]``.
        norm_eps: Positive RMSNorm epsilon.
        scale_layout: Must be ``"canonical"``.

    Returns:
        Tuple of BF16 normalized rows, E4M3 codes, and uint8 UE8M0 scales.
    """
    if scale_layout != "canonical":
        raise ValueError(
            f"ascend_tile_mhc_apply_pre_fp8_group32 requires canonical scales, "
            f"got {scale_layout!r}"
        )
    mixed = _apply_pre(residual, pre)
    rows = mixed.view(-1, mixed.size(-1))
    if not rows.shape[0]:
        return (
            mixed,
            rows.to(torch.float8_e4m3fn),
            rows.new_empty((0, rows.size(1) // 32), dtype=torch.uint8),
        )
    normalized, codes, scales = ascend_tile_rmsnorm_fp8_group32(
        rows, norm_weight, norm_eps, scale_layout="canonical", return_normalized=True
    )
    return normalized.view_as(mixed), codes, scales


def ascend_tile_mhc_mixes(
    residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
):
    tokens, hc, hidden = residual.shape
    width = hc * hidden
    coefficients = hc * (hc + 2)
    pre = weight.new_empty((tokens, hc))
    post = torch.empty_like(pre)
    comb = weight.new_empty((tokens, hc, hc))
    if not tokens:
        return pre, post, comb
    # DeepGEMM gives each split at least one cube core and one complete K block.
    splits = min(default_n_splits(width), get_num_sms())
    partials = weight.new_empty((splits, tokens, 1, coefficients))
    sums = weight.new_empty((splits, tokens, 1))
    tf32_hc_prenorm_gemm(
        residual.view(tokens, width),
        weight,
        partials.view(splits, tokens, coefficients),
        sums.view(splits, tokens),
        splits,
    )
    mixes = weight.new_empty((tokens, coefficients))
    mhc_reduce_partials_and_rmsnorm_fwd(
        partials,
        sums,
        torch.empty_like(partials[0]),
        torch.empty_like(sums[0]),
        mixes,
        rms_group_size=width,
        rms_eps=rms_eps,
        n_splits=splits,
    )
    logits = torch.empty_like(comb)
    mhc_pre_split_mixes_fwd(
        mixes, scale, base, pre, post, logits.view(tokens, hc * hc), 2.0, hc_eps
    )
    mhc_sinkhorn_fwd(logits, comb, sinkhorn_iters, hc_eps)
    return pre, post, comb


def ascend_tile_normalized_dot_gate(
    residual, key_value, query_weight, key_weight, mask, eps, *, out=None
):
    """Apply Ascend TileKernels Engram normalized dot gate for 128-aligned dims.

    Args:
        residual: Contiguous BF16 residual streams ``[..., C, H]``.
        key_value: Contiguous BF16 ``[..., (C + 1) * H]`` keys and value.
        query_weight: Contiguous BF16 query weights ``[C, H]``.
        key_weight: Contiguous BF16 key weights ``[C, H]``.
        mask: Contiguous boolean ``[...]`` participation mask.
        eps: Positive RMSNorm epsilon.
        out: Optional contiguous BF16 destination matching ``residual``; may
            alias ``residual`` to update in place.

    Returns:
        Contiguous BF16 tensor ``[..., C, H]`` (``out`` when supplied).
    """
    hc, dim = residual.shape[-2:]
    tokens = residual.numel() // (hc * dim)
    if not tokens:
        return torch.empty_like(residual) if out is None else out
    # Recompute the small [hc, dim] fused weight rather than holding a global
    # device cache so memory-saver release and in-place weight reload stay
    # stateless with zero retained HBM.
    fused_w = engram_fused_weight(query_weight, key_weight)
    image_token_mask = mask.reshape(tokens).eq(0).contiguous()
    in_place = out is not None and out.data_ptr() == residual.data_ptr()
    result, *_ = engram_gate_fwd(
        residual.reshape(tokens, hc, dim),
        key_value.reshape(tokens, hc + 1, dim),
        fused_w,
        None,
        eps,
        1e-6,
        save_for_backward=False,
        image_token_mask=image_token_mask,
        inplace=in_place,
    )
    result = result.view_as(residual)
    if out is not None and not in_place:
        out.copy_(result)
        return out
    return result
