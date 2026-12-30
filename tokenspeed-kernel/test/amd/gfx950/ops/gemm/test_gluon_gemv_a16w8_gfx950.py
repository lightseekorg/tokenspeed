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

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 FP8-weight GEMV tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    MV_FP8_WEIGHT_MAX_M,
    mm,
    mv_fp8_weight,
    mv_fp8_weight_supported,
)
from tokenspeed_kernel.ops.gemm.native import torch_mv_fp8_weight  # noqa: E402
from tokenspeed_kernel.ops.quantization import quantize_fp8  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (  # noqa: E402
    gluon_gemv_a16w8_gfx950,
    launch_gluon_gemv_a16w8_gfx950,
    prefers_gluon_gemv_a16w8_gfx950,
)

# FP32 sums of exact products, one scale multiply and one rounding: within one
# output ULP of the FP64 reference; atol covers summation-order noise on
# near-zero outputs.
_RTOL = {torch.bfloat16: 2**-7, torch.float16: 2**-10}
_ATOL = 1e-3

# (N, K): a draft MLP's gate/up and down at TP8, an LM-head shard (several
# programs a CU), a ragged whole-vocabulary-wide output (64-column programs
# from 256 columns a CU on 256 CUs), ragged N, a K tail inside the last
# iteration, and a tiny N.
_SHAPES = [
    (7168, 8192),
    (8192, 3584),
    (25256, 8192),
    (65601, 512),
    (1000, 1040),
    (300, 8208),
    (8, 64),
]


def _quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = w.float().abs().amax(dim=1) / 448.0
    return (w.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def _reference(x, q, scale):
    exact = x.double() @ (q.double() * scale.double()[:, None]).T
    return exact.to(x.dtype)


# BF16 on every row tile (BLOCK_M 16 at one and seven rows, 32, 64, 128) of
# every shape; FP16 changes only the MFMA operand type, so it takes the single
# row and one multi-row tile.
@pytest.mark.parametrize(
    "m,dtype",
    [
        *(pytest.param(m, torch.bfloat16, id=f"{m}-bf16") for m in (1, 7, 24, 64, 128)),
        *(pytest.param(m, torch.float16, id=f"{m}-fp16") for m in (1, 24)),
    ],
)
@pytest.mark.parametrize("n,k", _SHAPES)
def test_gemv_matches_reference(m, n, k, dtype):
    torch.manual_seed(n + k + m)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    out = torch.full((m, n), float("nan"), device="cuda", dtype=dtype)
    launch_gluon_gemv_a16w8_gfx950(x, q, scale, out)
    torch.testing.assert_close(
        out, _reference(x, q, scale), rtol=_RTOL[dtype], atol=_ATOL
    )


def test_gemv_ignores_memory_past_k_and_n():
    # NaN right after each activation row and after the weights: a masked K
    # tail or ragged-N lane that reads them instead of zeros turns outputs
    # NaN. (1000, 2576) has both.
    m, n, k = 8, 1000, 2576
    torch.manual_seed(m)
    x_rows = torch.full((m, k + 512), float("nan"), device="cuda", dtype=torch.bfloat16)
    x = x_rows[:, :k]
    x.copy_(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
    q_src, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    q_flat = torch.full(((n + 1) * k,), float("nan"), device="cuda").to(
        torch.float8_e4m3fn
    )
    q = q_flat[: n * k].view(n, k)
    q.copy_(q_src)
    out = x.new_empty(m, n)
    launch_gluon_gemv_a16w8_gfx950(x, q, scale, out)
    torch.testing.assert_close(
        out, _reference(x, q, scale), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


def test_gemv_honors_activation_and_output_row_strides():
    m, n, k = 8, 7168, 8192
    x_rows = torch.randn(m, k + 64, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    out_rows = torch.zeros(m, n + 32, device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w8_gfx950(x_rows[:, :k], q, scale, out_rows[:, :n])
    expected = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w8_gfx950(x_rows[:, :k].contiguous(), q, scale, expected)
    assert torch.equal(out_rows[:, :n], expected)
    assert torch.count_nonzero(out_rows[:, n:]) == 0


def test_gemv_rows_are_independent_within_a_row_bucket():
    # The summation order depends only on the row bucket's constexprs, so a
    # row's bits do not depend on how many other rows share the launch.
    n, k = 7168, 8192
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
    full = x.new_empty(16, n)
    launch_gluon_gemv_a16w8_gfx950(x, q, scale, full)
    part = x.new_empty(9, n)
    launch_gluon_gemv_a16w8_gfx950(x[:9], q, scale, part)
    assert torch.equal(full[:9], part)


def test_gemv_rejects_unsupported_inputs():
    q = torch.zeros(64, 128, device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(64, device="cuda")
    x = torch.empty(129, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not support"):
        launch_gluon_gemv_a16w8_gfx950(x, q, scale, x.new_empty(129, 64))
    x = torch.empty(4, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        launch_gluon_gemv_a16w8_gfx950(
            x, q.view(torch.uint8), scale, x.new_empty(4, 64)
        )
    with pytest.raises(ValueError, match="weight_scale"):
        launch_gluon_gemv_a16w8_gfx950(x, q, scale[:32], x.new_empty(4, 64))


def test_gemv_compiles_once_per_row_bucket():
    n, k = 8192, 3584
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)

    def run(m):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        launch_gluon_gemv_a16w8_gfx950(x, q, scale, x.new_empty(m, n))

    for m in (16, 32):
        run(m)
    with assert_no_triton_compile(gluon_gemv_a16w8_gfx950):
        for m in range(1, 33):
            run(m)


@pytest.mark.parametrize("m", [8, 129])
def test_mv_fp8_weight_matches_the_reference_at_any_row_count(m):
    # Decode rows take the GEMV; rows past it take the chunked Torch path.
    n, k = 2560, 1024
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    out = mv_fp8_weight(x, q, scale)
    expected = torch_mv_fp8_weight(x, q, scale, x.new_empty(m, n))
    torch.testing.assert_close(out, expected, rtol=_RTOL[torch.bfloat16], atol=_ATOL)
    torch.testing.assert_close(
        out, _reference(x, q, scale), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


# Qwen3.8-Flash-Next TP1 FP8 projections with measured tiles (GDN in_proj and
# out_proj, attention QKV, QSA indexer).
_MEASURED_SHAPES = [(16480, 2560), (2560, 6144), (13312, 2560), (640, 2560)]


@pytest.mark.parametrize(
    "m,k,expected",
    [
        (1, 2560, True),
        (MV_FP8_WEIGHT_MAX_M, 2560, True),
        (MV_FP8_WEIGHT_MAX_M + 1, 2560, False),
        (8, 48, False),
    ],
    ids=["one_row", "one_launch", "row_chunks", "portable_only"],
)
def test_mv_fp8_weight_supported_holds_for_one_gemv_launch(m, k, expected):
    """One launch of the shape-tuned GEMV serves the rows; chunked calls and
    a K the GEMV does not take (the Torch reference serves it) do not."""
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(16480, k, device="cuda").to(torch.float8_e4m3fn)
    assert mv_fp8_weight_supported(x, weight) is expected


def test_mv_fp8_weight_supported_fails_under_an_override_and_off_the_gpu():
    """A kernel override, even one naming the dedicated GEMV, and CPU tensors
    leave the 16-bit projection in place."""
    from tokenspeed_kernel.selection import kernel_override

    x = torch.randn(8, 2560, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(16480, 2560, device="cuda").to(torch.float8_e4m3fn)
    assert mv_fp8_weight_supported(x, weight)
    with kernel_override("gemm", "mv_fp8_weight", "gluon_gemv_a16w8_gfx950"):
        assert not mv_fp8_weight_supported(x, weight)
    assert not mv_fp8_weight_supported(x.cpu(), weight.cpu())


def test_mv_fp8_weight_supported_stops_at_the_buffer_range():
    """The GEMV addresses its weight with 32-bit byte offsets: a 2 GiB weight
    keeps the 16-bit projection, and the largest one below that still reads
    its last rows."""
    k = 8192
    n = 2**31 // k - 1
    x = torch.randn(7, k, device="cuda", dtype=torch.bfloat16)
    row = torch.zeros((1, k), dtype=torch.float8_e4m3fn, device="cuda")
    assert mv_fp8_weight_supported(x, row.expand(n, k))
    assert not mv_fp8_weight_supported(x, row.expand(n + 1, k))

    tail, tail_scale = _quantize(torch.randn(2, k, device="cuda") / k**0.5)
    weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device="cuda")
    weight[-2:] = tail
    scale = torch.ones(n, device="cuda")
    scale[-2:] = tail_scale
    out = mv_fp8_weight(x, weight, scale)
    torch.testing.assert_close(
        out[:, -2:],
        _reference(x, tail, tail_scale),
        rtol=_RTOL[torch.bfloat16],
        atol=_ATOL,
    )


@pytest.mark.parametrize("m", [1, 3, 4, 8, 13, 16, 24, 32])
@pytest.mark.parametrize("n,k", _MEASURED_SHAPES)
def test_measured_tiles_match_reference(m, n, k):
    torch.manual_seed(n + k + m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w8_gfx950(x, q, scale, out)
    torch.testing.assert_close(
        out, _reference(x, q, scale), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


def _mm_kernel_name(x, q, scale) -> str:
    from tokenspeed_kernel.ops.gemm import _gemm_format_signature, _mm_traits
    from tokenspeed_kernel.selection import select_kernel

    m, k = x.shape
    n = q.shape[0]
    b = q.t()
    traits = _mm_traits(
        x,
        b,
        None,
        scale[:, None],
        M=m,
        N=n,
        K=k,
        b_layout="KN",
        out=None,
        out_dtype=torch.bfloat16,
        alpha=None,
        quant="fp8",
        block_size=None,
        enable_pdl=False,
    )
    signature = _gemm_format_signature(
        x, b, None, scale[:, None], torch.bfloat16, "fp8", None
    )
    return select_kernel("gemm", "mm", signature, traits=traits).name


@pytest.mark.parametrize("n,k", _MEASURED_SHAPES)
def test_online_fp8_mm_takes_the_gemv_only_where_it_measured_faster(n, k):
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    for m in (1, 4, 16, 17, 32, 33, 64):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        name = _mm_kernel_name(x, q, scale)
        expected = prefers_gluon_gemv_a16w8_gfx950(m, n, k)
        assert (name == "gluon_mm_fp8_channel_gemv_gfx950") == expected, (m, name)


@pytest.mark.parametrize("m", [4, 64])
def test_online_fp8_mm_matches_its_numerics_on_both_sides_of_the_gemv(m):
    # Within the GEMV's rows mm keeps the activations 16-bit (weight-only FP8
    # product, one output rounding); past them it quantizes them per token
    # first, which adds the activation codes' rounding.
    n, k = 13312, 2560
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    out = mm(x, q.t(), B_scales=scale[:, None], out_dtype=torch.bfloat16, quant="fp8")
    if prefers_gluon_gemv_a16w8_gfx950(m, n, k):
        torch.testing.assert_close(
            out, _reference(x, q, scale), rtol=_RTOL[torch.bfloat16], atol=_ATOL
        )
    else:
        codes, x_scale = quantize_fp8(x, granularity="token")
        expected = (
            (codes.double() * x_scale.double())
            @ (q.double() * scale.double()[:, None]).T
        ).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=_RTOL[torch.bfloat16], atol=1e-2)


def test_prequantized_fp8_rows_never_take_the_gemv():
    n, k, m = 13312, 2560, 4
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    codes, x_scale = quantize_fp8(x, granularity="token")
    out = mm(
        codes,
        q.t(),
        A_scales=x_scale,
        B_scales=scale[:, None],
        out_dtype=torch.bfloat16,
        quant="fp8",
    )
    expected = (
        (codes.double() * x_scale.double()) @ (q.double() * scale.double()[:, None]).T
    ).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, rtol=_RTOL[torch.bfloat16], atol=1e-2)


def test_warmup_compiles_every_row_bucket_of_the_online_fp8_gemv():
    n, k = 2560, 6144
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    with kernel_warmup(enabled=True):
        mm(
            torch.randn(4, k, device="cuda", dtype=torch.bfloat16),
            q.t(),
            B_scales=scale[:, None],
            out_dtype=torch.bfloat16,
            quant="fp8",
        )
    with assert_no_triton_compile(gluon_gemv_a16w8_gfx950):
        for m in range(1, 33):
            mm(
                torch.randn(m, k, device="cuda", dtype=torch.bfloat16),
                q.t(),
                B_scales=scale[:, None],
                out_dtype=torch.bfloat16,
                quant="fp8",
            )
