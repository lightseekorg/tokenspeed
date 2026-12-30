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
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 FP8-weight GEMV tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import mm, mv_fp8_weight  # noqa: E402
from tokenspeed_kernel.ops.gemm.native import torch_mv_fp8_weight  # noqa: E402
from tokenspeed_kernel.ops.quantization import quantize_fp8  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.selection import kernel_override  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import gemv  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (  # noqa: E402
    gluon_gemv_a16w8_gfx950,
    launch_gluon_gemv_a16w8_gfx950,
    prefers_gluon_gemv_a16w8_gfx950,
)
from torch.profiler import ProfilerActivity, profile  # noqa: E402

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


# One tile over every row; 32-row tiles of the same columns, the last with one
# row; one 128-row tile.
@pytest.mark.parametrize(
    "m,n,k", [(8, 7168, 8192), (97, 5120, 8192), (128, 16384, 5120)]
)
def test_gemv_honors_activation_and_output_row_strides(m, n, k):
    x_rows = torch.randn(m, k + 64, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    out_rows = torch.zeros(m, n + 32, device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w8_gfx950(x_rows[:, :k], q, scale, out_rows[:, :n])
    expected = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w8_gfx950(x_rows[:, :k].contiguous(), q, scale, expected)
    assert torch.equal(out_rows[:, :n], expected)
    assert torch.count_nonzero(out_rows[:, n:]) == 0


@pytest.mark.parametrize(
    "m,n,stride,launches",
    [
        (65, 16384, 2**25, 3),  # Row 64 is 4 GiB from row zero.
        (65, 5120, 2**25, 1),  # Each 32-row tile fits from its own base.
        (17, 16384, 2**27, 3),  # Even a 32-row chunk would wrap.
        (2, 16384, 2**30 - 16384, 2),  # The last column reaches the 2 GiB bound.
        (2, 16384, 2**31, 2),  # The stride itself does not fit in int32.
    ],
)
def test_fp8_weight_gemv_rebases_far_rows(m, n, stride, launches):
    # Only the live columns of these large views are touched.
    k = 5120
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = torch.arange(1, m + 1, device="cuda")
    q = torch.ones(n, k, device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.ones(n, device="cuda", dtype=torch.float32)
    expected = x[:, :1].expand(m, n)
    far = torch.empty_strided((m, n), (stride, 1), device=x.device, dtype=x.dtype)
    far.fill_(float("nan"))
    assert _gemv_launches(lambda: mv_fp8_weight(x, q, scale, out=far)) == launches
    assert torch.equal(far, expected)

    # The direct launcher also accepts strided activations.
    far[:, :k].copy_(x)
    out = x.new_empty(m, n)
    launch_gluon_gemv_a16w8_gfx950(far[:, :k], q, scale, out)
    assert torch.equal(out, expected)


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


def test_kernel_launched_without_the_row_tile_flag_matches_the_launcher():
    # The kernel is exported: a caller that launches it on the one-dimensional
    # grid does not pass TILED_M.
    m, n, k = 8, 2560, 1024
    torch.manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows, block_m, block_n, block_k, num_warps = gemv._a16w8_config(m, n, k, cus)
    out = x.new_empty(m, n)
    gluon_gemv_a16w8_gfx950[(-(-n // rows),)](
        x,
        q,
        scale,
        out,
        m,
        n,
        rows,
        x.stride(0),
        out.stride(0),
        K=k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    expected = launch_gluon_gemv_a16w8_gfx950(x, q, scale, x.new_empty(m, n))
    assert torch.equal(out, expected)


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
    # Unmeasured shapes above 32 rows run in chunks of the same GEMV.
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


# Qwen3.8-27B DFlash2 TP1 draft MLP gate/up and down, and attention output.
_DRAFT_SHAPES = [(16384, 5120), (5120, 8192), (5120, 5120)]


def _gemv_launches(fn) -> int:
    """FP8-weight GEMV launches of one ``fn()`` call, traced after a first
    call compiled them."""
    fn()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(
        "gluon_gemv_a16w8_gfx950" in event.name
        for event in prof.events()
        if event.device_type.name == "CUDA"
    )


@pytest.mark.parametrize("n,k", _DRAFT_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_draft_projections_match_reference_across_row_tiles(n, k, dtype):
    torch.manual_seed(n + k)
    x = torch.randn(129, k, device="cuda", dtype=dtype)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    expected = _reference(x, q, scale)
    out = x.new_empty((130, n + 16))
    for m in (5, 8, 9, 16, 17, 32, 33, 64, 65, 96, 97, 128, 129):
        out.fill_(float("nan"))
        y = mv_fp8_weight(x[:m], q, scale, out=out[:m, :n])
        torch.testing.assert_close(y, expected[:m], rtol=_RTOL[dtype], atol=_ATOL)
        assert out[:, n:].isnan().all() and out[m:].isnan().all()


@pytest.mark.parametrize("n,k", _DRAFT_SHAPES)
def test_draft_projection_rows_are_independent_within_wide_row_buckets(n, k):
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    x = torch.randn(128, k, device="cuda", dtype=torch.bfloat16)
    for full, part in ((64, 33), (128, 65)):
        expected = mv_fp8_weight(x[:full], q, scale)[:part]
        assert torch.equal(mv_fp8_weight(x[:part], q, scale), expected), part


@pytest.mark.parametrize("n,k", [*_DRAFT_SHAPES, (7168, 8192)])
def test_mv_fp8_weight_launches_per_row_count(n, k):
    x = torch.randn(129, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)
    wide = (n, k) in _DRAFT_SHAPES
    for m in (32, 33, 96, 128, 129):
        expected = 1 if m <= 32 or (wide and m <= 128) else -(-m // 32)
        launches = _gemv_launches(lambda: mv_fp8_weight(x[:m], q, scale))
        assert launches == expected, m
    # A forced kernel skips the registry's shape checks, so its calls keep
    # the 32-row chunks, results included.
    with kernel_override("gemm", "mv_fp8_weight", "gluon_gemv_a16w8_gfx950"):
        for m in (96, 129):
            rows = x[:m]
            assert _gemv_launches(lambda: mv_fp8_weight(rows, q, scale)) == -(-m // 32)
            expected = torch.cat(
                [mv_fp8_weight(part, q, scale) for part in rows.split(32)]
            )
            assert torch.equal(mv_fp8_weight(rows, q, scale), expected)


@pytest.mark.parametrize("n,k", _DRAFT_SHAPES)
def test_draft_projection_warmup_covers_row_tiles(n, k):
    x = torch.randn(129, k, device="cuda", dtype=torch.bfloat16)
    q, scale = _quantize(torch.randn(n, k, device="cuda") / k**0.5)

    def run(m):
        mv_fp8_weight(x[:m], q, scale)

    def warm():
        # A shape warmed earlier in this process would compile nothing here.
        gemv._a16w8_warmed.clear()
        with kernel_warmup(enabled=True):
            run(8)

    assert_warmup_covers([gluon_gemv_a16w8_gfx950], warm, run, range(1, 130))


# Qwen3.8-Flash-Next TP1 FP8 projections with measured tiles (GDN in_proj and
# out_proj, attention QKV, QSA indexer).
_MEASURED_SHAPES = [(16480, 2560), (2560, 6144), (13312, 2560), (640, 2560)]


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
