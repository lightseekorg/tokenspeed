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

"""Ascend 950 uses two packed UE8M0 exponents per int16 scale word."""

import deep_gemm
import torch
import torch_npu


def grouped_weight_scales(scales: torch.Tensor, groups: int) -> torch.Tensor:
    # Canonical per-row bytes are already K-major. Pair adjacent exponents
    # without conversion; doing so also preserves the live weight scale storage.
    return scales.view(groups, scales.shape[0] // groups, -1).view(torch.int16)


def weight_scales(scales: torch.Tensor) -> torch.Tensor:
    return scales.view(torch.int16)


def ascend_quantize_grouped_fp8_projection_input(x: torch.Tensor):
    tokens, groups, width = x.shape
    if not tokens:
        return (
            x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((0, groups, width // 64), dtype=torch.int16),
        )
    codes, scales = torch_npu.npu_dynamic_mx_quant(
        x,
        axis=-1,
        round_mode="rint",
        dst_type=torch_npu.float8_e4m3fn,
        block_size=32,
        scale_alg=1,
        max_low_bound=1e-4,
    )
    # CANN assigns exponent 0 to an all-zero block. DeepInfer floors amax at
    # 1e-4, giving a minimum exponent byte of 105 even for that block.
    packed = scales.view(torch.uint8).clamp_min_(105).view(torch.int16)
    return codes, packed.reshape(tokens, groups, width // 64)


def deepgemm_ascend_grouped_fp8_projection(x, x_scales, weight, scales, out):
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd", (x, x_scales), (weight, scales), out, recipe=(1, 1, 32)
    )
    return out


def deepgemm_ascend_grouped_fp8_projection_fp8(
    x, x_scales, weight, scales, out, out_scales
):
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd",
        (x, x_scales),
        (weight, scales),
        (out, out_scales),
        recipe=(1, 1, 32),
    )


def deepgemm_ascend_fp8_projection(x, x_scales, weight, scales, out):
    deep_gemm.fp8_fp4_gemm_nt((x, x_scales), (weight, scales), out, recipe=(1, 1, 32))
    return out


def ascend_deepgemm_bf16_linear_fp32(hidden_states, weight, *, enable_pdl):
    if enable_pdl:
        raise ValueError("Ascend BF16 GEMM does not support PDL")
    out = torch.empty(
        (hidden_states.shape[0], weight.shape[0]),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    if hidden_states.shape[0]:
        deep_gemm.bf16_gemm_nt(hidden_states.contiguous(), weight, out)
    return out


def deepgemm_ascend_grouped_fp8_output_projection(
    x, x_scales, a, a_scales, b, b_scales
):
    """Run both projections with a single launch on a full 32-core partition."""
    experimental = getattr(deep_gemm, "experimental", None)
    fused = getattr(experimental, "v41f_wv_o_proj", None)
    if fused is None:
        raise RuntimeError(
            "Fused V4.1 output projection requires DeepGEMM experimental.v41f_wv_o_proj"
        )
    if deep_gemm.get_num_sms() != 32:
        raise ValueError(
            "Ascend v41f_wv_o_proj requires a 32 AI-core execution partition"
        )
    out = torch.empty((x.shape[0], b.shape[0]), device=x.device, dtype=torch.bfloat16)
    if x.shape[0]:
        fused((x, x_scales), (a, a_scales), (b, b_scales), out)
    return out
