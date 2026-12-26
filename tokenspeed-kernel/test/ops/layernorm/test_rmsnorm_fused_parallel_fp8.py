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

"""The fused q/kv RMSNorm's grouped FP8 output of its first row set."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.layernorm.triton import rmsnorm_fused_parallel
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.ops.quantization.triton import _fp8_token_group_quantize_kernel
from utils import assert_no_triton_compile

if not torch.cuda.is_available():
    pytest.skip("requires a GPU", allow_module_level=True)

from tokenspeed_kernel.ops.layernorm.triton import _rmsnorm_fused_parallel_kernel


def quantize_reciprocal(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The standalone token-group quantizer in its reciprocal form."""
    m, k = x.shape
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m, k // 128), device=x.device, dtype=torch.float32)
    groups = m * (k // 128)
    _fp8_token_group_quantize_kernel[(groups,)](
        x,
        codes,
        scales,
        groups,
        128,
        1e-10,
        -448.0,
        448.0,
        BLOCK=128,
        GROUPS_PER_PROGRAM=1,
        USE_RECIPROCAL=True,
        num_warps=1,
    )
    return codes, scales


def operands(rows: int, seed: int = 0):
    # GLM's fused QKV-A output: q_a (2048) next to kv_a (512) and the rope part.
    torch.manual_seed(seed)
    qkv = torch.randn(rows, 2048 + 576, device="cuda") * torch.exp2(
        torch.randint(-4, 5, (rows, 1), device="cuda").float()
    )
    qkv = qkv.bfloat16()
    q_a, kv_a = qkv[:, :2048], qkv[:, 2048 : 2048 + 512]
    w1 = (torch.rand(2048, device="cuda") + 0.5).bfloat16()
    w2 = (torch.rand(512, device="cuda") + 0.5).bfloat16()
    return q_a, kv_a, w1, w2


@pytest.mark.parametrize("rows", [1, 4, 32, 129])
def test_fp8_rows_match_the_quantizer_and_bf16_rows_are_unchanged(rows):
    q_a, kv_a, w1, w2 = operands(rows)
    plain_q, plain_kv = torch.empty_like(q_a), kv_a.clone()
    rmsnorm_fused_parallel(q_a, w1, plain_q, kv_a, w2, plain_kv, 1e-6)
    out_q, out_kv = torch.empty_like(q_a), kv_a.clone()
    codes = torch.empty(q_a.shape, device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 16), device="cuda", dtype=torch.float32)
    rmsnorm_fused_parallel(
        q_a, w1, out_q, kv_a, w2, out_kv, 1e-6, group_fp8_out1=(codes, scales)
    )
    assert torch.equal(out_q, plain_q) and torch.equal(out_kv, plain_kv)
    want_codes, want_scales = quantize_reciprocal(out_q)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)


@pytest.mark.parametrize("rows", [1, 4, 5, 64, 128])
def test_group32_rows_match_the_quantizer_and_bf16_rows_are_unchanged(rows):
    q_a, kv_a, w1, w2 = operands(rows)
    q_a[0, :64] = 0  # Groups of zeros and below the 1e-4 amax floor.
    q_a[-1, 64:96] *= 1e-7
    plain_q, plain_kv = torch.empty_like(q_a), kv_a.clone()
    rmsnorm_fused_parallel(q_a, w1, plain_q, kv_a, w2, plain_kv, 1e-6)
    out_q, out_kv = torch.empty_like(q_a), kv_a.clone()
    codes = torch.empty(q_a.shape, device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 64), device="cuda", dtype=torch.uint8)
    rmsnorm_fused_parallel(
        q_a, w1, out_q, kv_a, w2, out_kv, 1e-6, group_fp8_out1=(codes, scales)
    )
    assert torch.equal(out_q, plain_q) and torch.equal(out_kv, plain_kv)
    want_codes, want_scales = quantize_fp8(
        out_q, granularity="token_group", group_size=32, scale_encoding="ue8m0"
    )
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)


def test_row_counts_reuse_one_binary():
    q_a, kv_a, w1, w2 = operands(64)

    def run(rows):
        codes = torch.empty((rows, 2048), device="cuda", dtype=torch.float8_e4m3fn)
        scales = torch.empty((rows, 16), device="cuda", dtype=torch.float32)
        rmsnorm_fused_parallel(
            q_a[:rows],
            w1,
            torch.empty_like(q_a[:rows]),
            kv_a[:rows],
            w2,
            kv_a[:rows].clone(),
            1e-6,
            group_fp8_out1=(codes, scales),
        )

    run(1)
    with assert_no_triton_compile(_rmsnorm_fused_parallel_kernel):
        for rows in (3, 17, 64):
            run(rows)


def test_rejects_widths_off_the_group_grid():
    x = torch.randn(4, 200, device="cuda").bfloat16()
    w = torch.ones(200, device="cuda").bfloat16()
    codes = torch.empty((4, 200), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty((4, 1), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="multiple of 128"):
        rmsnorm_fused_parallel(
            x,
            w,
            torch.empty_like(x),
            x.clone(),
            w,
            x.clone(),
            1e-6,
            group_fp8_out1=(codes, scales),
        )
