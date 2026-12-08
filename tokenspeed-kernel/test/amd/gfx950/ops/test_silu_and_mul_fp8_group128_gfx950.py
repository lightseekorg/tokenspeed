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

"""GFX950 SwiGLU with group-128 FP8 quantization is bit-exact with the
separate SwiGLU and token-group quantizer (reciprocal form) kernels."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.activation import silu_and_mul
from tokenspeed_kernel.ops.quantization import silu_and_mul_quantize_fp8_group128
from tokenspeed_kernel.ops.quantization.triton import _fp8_token_group_quantize_kernel
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950 import quantization  # noqa: E402


def _reference(
    x: torch.Tensor, limit: float | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``silu_and_mul``, then the Triton token-group quantizer's reciprocal form
    at 128 columns (the form ``GroupFp8Rows`` promises)."""
    activated = silu_and_mul(x, None, limit=limit)
    rows, inner = activated.shape
    codes = torch.empty_like(activated, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows, inner // 128, device=x.device, dtype=torch.float32)
    groups = rows * inner // 128
    if groups:
        _fp8_token_group_quantize_kernel[(groups,)](
            activated,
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


def _gate_up(rows: int, inner: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(rows * inner)
    x = torch.randn(rows, 2 * inner, device="cuda", generator=generator) * 4
    # Groups of zeros (the amax floor) and values past the clamp.
    x[0, :128] = 0
    x[-1, : 2 * inner : 7] = 40.0
    return x.to(torch.bfloat16)


# GLM-5.3-Flash's TP4 shared expert (512) and dense MLP (3072) widths, a ragged
# last block (640), with and without the SwiGLU clamp.
@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize(("rows", "inner"), [(8, 512), (96, 3072), (33, 640), (0, 512)])
def test_silu_and_mul_fp8_group128_matches_separate_kernels(
    rows: int, inner: int, limit: float | None
) -> None:
    x = _gate_up(max(rows, 1), inner)[:rows]

    codes, scales = silu_and_mul_quantize_fp8_group128(x, limit)

    expected_codes, expected_scales = _reference(x, limit)
    assert codes.shape == (rows, inner) and scales.shape == (rows, inner // 128)
    assert torch.equal(scales, expected_scales)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))


def test_silu_and_mul_fp8_group128_reads_strided_rows() -> None:
    padded = _gate_up(16, 640)
    x = padded[:, : 2 * 512]

    codes, scales = silu_and_mul_quantize_fp8_group128(x, 10.0)

    expected_codes, expected_scales = _reference(x.contiguous(), 10.0)
    assert torch.equal(scales, expected_scales)
    assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))


def test_silu_and_mul_fp8_group128_row_count_does_not_recompile() -> None:
    x = _gate_up(64, 512)
    silu_and_mul_quantize_fp8_group128(x[:8], 10.0)
    with assert_no_triton_compile(quantization.gluon_silu_and_mul_fp8_group128_gfx950):
        for rows in (1, 9, 16, 33, 64):
            silu_and_mul_quantize_fp8_group128(x[:rows], 10.0)
