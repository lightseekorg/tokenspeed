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

"""Ascend shifted hyper-connection with optional group-32 E4M3 output."""

import deep_gemm
import torch


def _launch(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
    quantize_fp8,
    routed_out,
):
    new_residual, y = torch.empty_like(residual), torch.empty_like(x)
    new_pre, new_post, new_comb = (
        torch.empty_like(tensor) for tensor in (pre, post, comb)
    )
    tokens, hidden = x.shape
    y_fp8 = y_sf = None
    routed_sf = None
    if routed_out is not None:
        y_fp8, routed_sf = routed_out
    elif quantize_fp8:
        # Packed group-32 scales, MN-major with the token count padded to four
        # as required by the Ascend output layout.
        y_fp8 = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        y_sf = torch.empty(
            hidden // 64, (tokens + 3) // 4 * 4, dtype=torch.int16, device=x.device
        ).mT[:tokens]
    deep_gemm.mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1),
        post_mix=post.unsqueeze(-1),
        comb_res_mix=comb,
        fn=weight,
        mix_scales=scale,
        mix_bases=base,
        hc_mult=4,
        hc_norm_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        num_sinkhorn_iters=sinkhorn_iters,
        rmsnorm_weight=norm_weight,
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=new_residual,
        new_prev_mix=new_pre.unsqueeze(-1),
        new_post_mix=new_post.unsqueeze(-1),
        new_comb_res_mix=new_comb,
        y_bf16=y,
        y_fp8=y_fp8,
        y_gemm_sf=y_sf,
        y_routed_sf=routed_sf,
    )
    if quantize_fp8:
        return (
            new_residual,
            y,
            new_pre,
            new_post,
            new_comb,
            y_fp8,
            y_sf if routed_out is None else routed_sf,
        )
    return new_residual, y, new_pre, new_post, new_comb


def ascend_mhc_shifted_post_pre_norm(*args):
    return _launch(*args, quantize_fp8=False, routed_out=None)


def ascend_mhc_shifted_post_pre_norm_quantize_fp8(
    *args, store_y_bf16: bool, routed_out=None
):
    """Run Ascend shifted mHC join with FP8 quantization.

    Args:
        *args: Positional arguments matching ``try_mhc_shifted_post_pre_norm``.
        store_y_bf16: Must be True; Ascend always materializes BF16 ``y``.
        routed_out: Optional tuple of routed FP8 codes and scales views.

    Returns:
        7-tuple ``(new_residual, y, new_pre, new_post, new_comb, y_fp8,
        y_sf)``.
    """
    if not store_y_bf16:
        raise ValueError("Ascend shifted mHC join requires store_y_bf16=True")
    return _launch(*args, quantize_fp8=True, routed_out=routed_out)
