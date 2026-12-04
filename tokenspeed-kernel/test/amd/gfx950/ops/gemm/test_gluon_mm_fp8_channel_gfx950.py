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

"""The prefill per-token x per-channel FP8 GEMM (gluon_mm_fp8_channel_gfx950)."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("gfx950 required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _mm_selected_kernel_name,
    mm,
    prepare_fp8_channel_weight,
)
from tokenspeed_kernel.ops.quantization import quantize_fp8  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (  # noqa: E402
    FP8_CHANNEL_PREFERRED_MIN_M,
    gluon_mm_mxfp8_gfx950,
    gluon_mm_mxfp8_reduce_gfx950,
    launch_gluon_mm_fp8_channel_gfx950,
    supports_gluon_mm_fp8_channel_gfx950,
)

_NAME = "gluon_mm_fp8_channel_gfx950"


def _operands(m, n, k, seed):
    torch.manual_seed(seed)
    weight, weight_scales = prepare_fp8_channel_weight(
        (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    )
    codes, scales = quantize_fp8(
        torch.randn(m, k, device="cuda").bfloat16(), granularity="token"
    )
    return codes, scales.reshape(-1), weight, weight_scales.reshape(-1)


def _reference(codes, scales, weight, weight_scales):
    return (codes.double() * scales.double()[:, None]) @ (
        weight.double() * weight_scales.double()[:, None]
    ).T


# The four Qwen3.8-Flash-Next projections at full and ragged row counts (the
# last row tile shifts back inside the matrix), ragged N (16480 is not a
# multiple of the 256-column tile), a narrow N below one tile (SMALL_N), and a
# few-tile shape whose long K takes split-K partials and the reduce launch.
@pytest.mark.parametrize(
    "m,n,k",
    [
        (512, 16480, 2560),
        (1000, 16480, 2560),
        (4096, 2560, 6144),
        (4097, 13312, 2560),
        (2048, 640, 2560),
        (300, 208, 2560),
        (256, 1024, 8192),
    ],
)
def test_matches_the_fp64_product_of_its_operands(m, n, k):
    """Errors are the FP8 MFMA's FP32 accumulation and the one BF16 output
    rounding: rtol is BF16's half step, atol 2^-12 of the largest output (the
    accumulation's partial-sum error near zero outputs, as for the skinny
    FP8 GEMM)."""
    codes, scales, weight, weight_scales = _operands(m, n, k, m + n + k)
    out = launch_gluon_mm_fp8_channel_gfx950(
        codes, scales, weight, weight_scales, torch.bfloat16, out=None
    )
    reference = _reference(codes, scales, weight, weight_scales)
    atol = 2**-12 * reference.abs().max().item()
    torch.testing.assert_close(out.double(), reference, atol=atol, rtol=2**-8)


@pytest.mark.parametrize("m,n,k", [(512, 16480, 2560), (256, 1024, 8192)])
def test_small_integer_codes_are_bit_exact(m, n, k):
    """Codes in -2..2 with power-of-two scales make every product, partial
    sum and scaling exact, so the output is the FP64 product rounded once:
    the tiling, the shifted edge tiles and the split-K reduce are exact."""
    torch.manual_seed(m * 7 + n)
    codes = torch.randint(-2, 3, (m, k), device="cuda").float().to(torch.float8_e4m3fn)
    weight = torch.randint(-2, 3, (n, k), device="cuda").float().to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.randint(-3, 3, (m,), device="cuda").float())
    weight_scales = torch.exp2(torch.randint(-3, 3, (n,), device="cuda").float())
    out = launch_gluon_mm_fp8_channel_gfx950(
        codes, scales, weight, weight_scales, torch.bfloat16, out=None
    )
    expected = _reference(codes, scales, weight, weight_scales).to(torch.bfloat16)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_row_counts_compile_nothing_new():
    """M is a runtime argument: one binary per (shape, edge class) serves
    every row count past one tile."""
    n, k = 16480, 2560
    codes, scales, weight, weight_scales = _operands(1100, n, k, 1)
    launch_gluon_mm_fp8_channel_gfx950(
        codes[:512], scales[:512], weight, weight_scales, torch.bfloat16, out=None
    )
    with assert_no_triton_compile(gluon_mm_mxfp8_gfx950, gluon_mm_mxfp8_reduce_gfx950):
        for m in (513, 700, 1024, 1100):
            launch_gluon_mm_fp8_channel_gfx950(
                codes[:m].contiguous(),
                scales[:m].contiguous(),
                weight,
                weight_scales,
                torch.bfloat16,
                out=None,
            )


def test_refuses_problems_outside_its_contract():
    assert supports_gluon_mm_fp8_channel_gfx950(256, 16480, 2560)
    assert not supports_gluon_mm_fp8_channel_gfx950(255, 16480, 2560)
    assert not supports_gluon_mm_fp8_channel_gfx950(512, 16488, 2560)
    codes, scales, weight, weight_scales = _operands(128, 640, 2560, 2)
    with pytest.raises(ValueError, match="does not cover"):
        launch_gluon_mm_fp8_channel_gfx950(
            codes, scales, weight, weight_scales, torch.bfloat16, out=None
        )


@pytest.mark.parametrize("n,k", sorted(FP8_CHANNEL_PREFERRED_MIN_M))
def test_mm_selects_it_from_its_measured_rows(n, k):
    """An online-quantized per-channel FP8 call (16-bit rows, mm quantizes
    them per token) and a prequantized one select it from the measured row
    count of the shape on, and the Triton row-wise GEMM below it."""
    first = FP8_CHANNEL_PREFERRED_MIN_M[(n, k)]
    weight, weight_scales = prepare_fp8_channel_weight(
        (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    )
    for m, expected in ((first, _NAME), (first // 2, "triton_mm_fp8_scaled")):
        x = torch.randn(m, k, device="cuda").bfloat16()
        name = _mm_selected_kernel_name(
            x,
            weight.t(),
            A_scales=None,
            B_scales=weight_scales,
            out_dtype=torch.bfloat16,
            quant="fp8",
            features=None,
        )
        assert name == expected, (m, name)


@pytest.mark.parametrize(
    "n,k,rows,expected",
    [
        # Qwen4-35B-A3B TP1 (selection audit): the input projection from 2048
        # rows and the output projection from 4097 take the per-channel GEMM;
        # QKV stays on the Triton row-wise GEMM at every row count.
        (12352, 2048, (2047, 2048, 8192), (False, True, True)),
        (
            2048,
            4096,
            (4096, 4097, 8192, 8193, 10240),
            (False, True, True, False, False),
        ),
        (9216, 2048, (4096, 8192, 16384), (False, False, False)),
    ],
)
def test_qwen4_fp8_projections_take_it_only_where_the_audit_measured_it_faster(
    n, k, rows, expected
):
    weight, weight_scales = prepare_fp8_channel_weight(
        (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    )
    for m, takes_it in zip(rows, expected):
        x = torch.randn(m, k, device="cuda").bfloat16()
        name = _mm_selected_kernel_name(
            x,
            weight.t(),
            A_scales=None,
            B_scales=weight_scales,
            out_dtype=torch.bfloat16,
            quant="fp8",
            features=None,
        )
        assert (name == _NAME) == takes_it, (m, name)


def test_mm_online_quantized_call_matches_the_direct_launch():
    n, k, m = 16480, 2560, 512
    torch.manual_seed(3)
    weight, weight_scales = prepare_fp8_channel_weight(
        (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
    )
    x = torch.randn(m, k, device="cuda").bfloat16()
    out = mm(
        x, weight.t(), B_scales=weight_scales, out_dtype=torch.bfloat16, quant="fp8"
    )
    codes, scales = quantize_fp8(x, granularity="token")
    direct = launch_gluon_mm_fp8_channel_gfx950(
        codes,
        scales.reshape(-1),
        weight,
        weight_scales.reshape(-1),
        torch.bfloat16,
        out=None,
    )
    assert torch.equal(out.view(torch.int16), direct.view(torch.int16))
