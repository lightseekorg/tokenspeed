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

"""Hopper SM90 small-M block-FP8 GEMM and TMA-aligned MN-major scale tests."""

import pytest
import torch
from tokenspeed_kernel.ops.gemm import mm, mm_activation_scale_layout
from tokenspeed_kernel.ops.gemm.hopper_small_m_fp8 import (
    _hopper_small_m_fp8_kernel,
    hopper_small_m_fp8_mm,
)
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import Platform
from tokenspeed_kernel.workspace import capture_session
from utils import assert_no_triton_compile, is_nvidia, recorded_triton_launches

pytestmark = pytest.mark.skipif(
    not is_nvidia(), reason="Hopper FP8 tests require an NVIDIA GPU"
)


@pytest.mark.parametrize("rows", [1, 6, 16, 24])
def test_trtllm_quantize_fp8_mn_major_tma_matches_dense(rows: int) -> None:
    """TMA-aligned MN-major FP8 quantizer matches dense quantizer via scale_layout trait."""
    torch.manual_seed(67 + rows)
    device = torch.device("cuda")
    x = torch.randn(rows, 3072, dtype=torch.bfloat16, device=device)
    q_tma, s_tma = quantize_fp8(
        x,
        granularity="token_group",
        group_size=128,
        scale_encoding="float32",
        scale_layout="mn_major_tma",
    )
    q_ref, s_ref = quantize_fp8(
        x,
        granularity="token_group",
        group_size=128,
        scale_encoding="float32",
        scale_layout="mn_major",
    )
    aligned = ((rows + 3) // 4) * 4
    assert s_tma.stride() == (1, aligned)
    assert torch.equal(q_tma.view(torch.uint8), q_ref.view(torch.uint8))
    torch.testing.assert_close(s_tma, s_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("m", "n", "k", "mn_major"),
    [
        (1, 512, 1024, True),
        (6, 3072, 3072, True),
        (16, 2048, 3072, False),
        (24, 3072, 3072, True),
    ],
)
def test_hopper_small_m_fp8_mm_and_cuda_graph_capture_session(
    m: int, n: int, k: int, mn_major: bool
) -> None:
    """Verify accuracy and counter reset across replays inside production capture_session."""
    if not Platform.get().is_hopper:
        pytest.skip("Hopper SM90 only")

    torch.manual_seed(101 + m + n)
    device = torch.device("cuda")
    a0 = (torch.randn(m, k, device=device) * 0.5).to(torch.float8_e4m3fn)
    a1 = (torch.randn(m, k, device=device) * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device=device) * 0.5).to(torch.float8_e4m3fn)
    k_blks = k // 128
    if mn_major:
        aligned_m = max(((m + 3) // 4) * 4, 4)
        sa0 = (torch.rand(k_blks, aligned_m, device=device) * 0.03 + 0.01).t()[:m]
        sa1 = (torch.rand(k_blks, aligned_m, device=device) * 0.03 + 0.01).t()[:m]
    else:
        sa0 = torch.rand(m, k_blks, device=device) * 0.03 + 0.01
        sa1 = torch.rand(m, k_blks, device=device) * 0.03 + 0.01
    sb = torch.rand((n + 127) // 128, k_blks, device=device) * 0.03 + 0.01
    out0 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out1 = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    def _ref(a: torch.Tensor, sa: torch.Tensor) -> torch.Tensor:
        return (a.float() * sa.repeat_interleave(128, dim=1)) @ (
            b.float()
            * sb.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:n]
        ).T

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        hopper_small_m_fp8_mm(a0, b, sa0, sb, out=out0, enable_pdl=False)
        torch.testing.assert_close(out0.float(), _ref(a0, sa0), atol=2e-4, rtol=5e-3)

        # Warm the PDL specialization outside graph capture before capturing.
        hopper_small_m_fp8_mm(a0, b, sa0, sb, out=out0, enable_pdl=True)
        graph = torch.cuda.CUDAGraph()
        with capture_session(graph), torch.cuda.graph(graph):
            hopper_small_m_fp8_mm(a0, b, sa0, sb, out=out0, enable_pdl=True)
            hopper_small_m_fp8_mm(a1, b, sa1, sb, out=out1, enable_pdl=True)

        for factor0, factor1 in ((0.0, 0.75), (0.5, -1.25), (1.5, 0.25), (-0.75, 1.0)):
            a0.copy_(
                (torch.randn(m, k, device=device) * factor0).to(torch.float8_e4m3fn)
            )
            a1.copy_(
                (torch.randn(m, k, device=device) * factor1).to(torch.float8_e4m3fn)
            )
            graph.replay()
            torch.testing.assert_close(
                out0.float(), _ref(a0, sa0), atol=2e-4, rtol=5e-3
            )
            torch.testing.assert_close(
                out1.float(), _ref(a1, sa1), atol=2e-4, rtol=5e-3
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_hopper_small_m_fp8_row_counts_do_not_recompile() -> None:
    """Varying M within the same BM bucket must not trigger Triton recompilation."""
    if not Platform.get().is_hopper:
        pytest.skip("Hopper SM90 only")

    device = torch.device("cuda")
    n, k = 3072, 3072
    b = (torch.randn(n, k, device=device) * 0.5).to(torch.float8_e4m3fn)
    sb = torch.rand(n // 128, k // 128, device=device) * 0.03 + 0.01
    for m in (1, 17):
        a = (torch.randn(m, k, device=device) * 0.5).to(torch.float8_e4m3fn)
        sa = torch.rand(k // 128, m, device=device).T
        hopper_small_m_fp8_mm(a, b, sa, sb, enable_pdl=False)
    with assert_no_triton_compile(_hopper_small_m_fp8_kernel):
        for m in (2, 6, 16, 20, 32):
            a = (torch.randn(m, k, device=device) * 0.5).to(torch.float8_e4m3fn)
            sa = torch.rand(k // 128, m, device=device).T
            contig_out = hopper_small_m_fp8_mm(a, b, sa, sb, enable_pdl=False)
            strided_out = torch.empty((m, n + 1), dtype=torch.bfloat16, device=device)[
                :, :n
            ]
            assert strided_out.stride(0) == n + 1
            hopper_small_m_fp8_mm(a, b, sa, sb, out=strided_out, enable_pdl=False)
            assert torch.equal(strided_out, contig_out)


def test_hopper_small_m_fp8_validates_operands_and_overlapping_outputs() -> None:
    """Direct launcher rejects unsupported shapes and overlapping output views."""
    if not Platform.get().is_hopper:
        pytest.skip("Hopper SM90 only")

    device = torch.device("cuda")
    b_valid = torch.zeros((128, 128), dtype=torch.float8_e4m3fn, device=device)
    sb_valid = torch.ones((1, 1), dtype=torch.float32, device=device)
    empty_a = torch.zeros((0, 128), dtype=torch.float8_e4m3fn, device=device)
    empty_sa = torch.ones((0, 1), dtype=torch.float32, device=device)
    empty_out = hopper_small_m_fp8_mm(empty_a, b_valid, empty_sa, sb_valid)
    assert empty_out.shape == (0, 128)

    b_bad_n = torch.zeros((65, 128), dtype=torch.float8_e4m3fn, device=device)
    with pytest.raises(ValueError, match="Unsupported operands"):
        hopper_small_m_fp8_mm(empty_a, b_bad_n, empty_sa, sb_valid)

    a = torch.zeros((2, 128), dtype=torch.float8_e4m3fn, device=device)
    sa = torch.ones((2, 1), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="Unsupported operands"):
        hopper_small_m_fp8_mm(a, b_bad_n, sa, sb_valid)

    a_bad_k = torch.zeros((1, 192), dtype=torch.float8_e4m3fn, device=device)
    b_bad_k = torch.zeros((128, 192), dtype=torch.float8_e4m3fn, device=device)
    with pytest.raises(ValueError, match="Unsupported operands"):
        hopper_small_m_fp8_mm(a_bad_k, b_bad_k, sa[:1], sb_valid)

    expanded_out = torch.empty((1, 128), dtype=torch.bfloat16, device=device).expand(
        2, 128
    )
    with pytest.raises(ValueError, match="non-overlapping"):
        hopper_small_m_fp8_mm(a, b_valid, sa, sb_valid, out=expanded_out)

    overlap_storage = torch.empty((256,), dtype=torch.bfloat16, device=device)
    overlapping_out = torch.as_strided(overlap_storage, (2, 128), (127, 1))
    with pytest.raises(ValueError, match="non-overlapping"):
        hopper_small_m_fp8_mm(a, b_valid, sa, sb_valid, out=overlapping_out)


def test_mm_dispatches_hopper_small_m_and_keeps_explicit_deepgemm_honest() -> None:
    """Public mm() dispatches Hopper small-M Triton on eligible auto shapes only."""
    if not Platform.get().is_hopper:
        pytest.skip("Hopper SM90 only")

    device = torch.device("cuda")
    n, k = 3200, 3072
    b = (torch.randn(n, k, device=device) * 0.5).to(torch.float8_e4m3fn)
    sb = torch.rand((n + 127) // 128, k // 128, device=device) * 0.03 + 0.01

    x_small = torch.randn((6, k), dtype=torch.bfloat16, device=device)
    assert (
        mm_activation_scale_layout(
            x_small,
            b,
            B_scales=sb,
            block_size=[128, 128],
            out_dtype=torch.bfloat16,
            solution="deepgemm",
        )
        == "mn_major_tma"
    )

    with recorded_triton_launches() as launches:
        for m in (1, 16, 17, 32):
            a = (torch.randn(m, k, device=device) * 0.5).to(torch.float8_e4m3fn)
            sa = torch.rand(m, k // 128, device=device) * 0.03 + 0.01
            mm(
                a,
                b,
                A_scales=sa,
                B_scales=sb,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
            )
    assert launches.count("_hopper_small_m_fp8_kernel") == 4

    # Explicit solution="deepgemm" and M > 32 must never launch the Triton small-M kernel.
    with recorded_triton_launches() as non_small_m_launches:
        a_small = (torch.randn(6, k, device=device) * 0.5).to(torch.float8_e4m3fn)
        sa_small = torch.rand(6, k // 128, device=device) * 0.03 + 0.01
        mm(
            a_small,
            b,
            A_scales=sa_small,
            B_scales=sb,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[128, 128],
            solution="deepgemm",
        )
        a_large = (torch.randn(64, k, device=device) * 0.5).to(torch.float8_e4m3fn)
        sa_large = torch.rand(64, k // 128, device=device) * 0.03 + 0.01
        mm(
            a_large,
            b,
            A_scales=sa_large,
            B_scales=sb,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[128, 128],
        )
    assert non_small_m_launches.count("_hopper_small_m_fp8_kernel") == 0

    # Sub-9M weights (< 3072*3072) use small-M Triton through M=16 and fall back at M=17.
    n_small, k_small = 1152, 1024
    b_small = (torch.randn(n_small, k_small, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    sb_small = (
        torch.rand((n_small + 127) // 128, k_small // 128, device=device) * 0.03 + 0.01
    )
    with recorded_triton_launches() as small_weight_launches:
        for m in (1, 16, 17):
            a = (torch.randn(m, k_small, device=device) * 0.5).to(torch.float8_e4m3fn)
            sa = torch.rand(m, k_small // 128, device=device) * 0.03 + 0.01
            mm(
                a,
                b_small,
                A_scales=sa,
                B_scales=sb_small,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
            )
    assert small_weight_launches.count("_hopper_small_m_fp8_kernel") == 2

    # Unaligned weight base pointers must fall back instead of crashing inside small-M.
    unaligned_b = torch.empty(n * k + 1, dtype=torch.float8_e4m3fn, device=device)[
        1:
    ].view(n, k)
    unaligned_b.copy_(b)
    assert unaligned_b.is_contiguous() and unaligned_b.data_ptr() % 16 != 0
    a_unaligned = (torch.randn(4, k, device=device) * 0.5).to(torch.float8_e4m3fn)
    sa_unaligned = torch.rand(4, k // 128, device=device) * 0.03 + 0.01
    with recorded_triton_launches() as unaligned_launches:
        out_unaligned = mm(
            a_unaligned,
            unaligned_b,
            A_scales=sa_unaligned,
            B_scales=sb,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[128, 128],
        )
    assert unaligned_launches.count("_hopper_small_m_fp8_kernel") == 0
    assert out_unaligned.shape == (4, n)


def test_quantize_fp8_positional_signature_and_layout_validation() -> None:
    """Adding keyword-only scale_layout preserves positional callers and rejects bad combos."""
    device = torch.device("cuda")
    x = torch.randn(4, 256, dtype=torch.bfloat16, device=device)
    # 7th positional argument remains dequantize=True.
    recon, scale = quantize_fp8(x, None, "token_group", 128, None, "ue8m0", True)
    assert scale is None and recon.shape == x.shape

    with pytest.raises(ValueError, match="scale_layout"):
        quantize_fp8(
            x,
            granularity="token_group",
            group_size=128,
            scale_encoding="ue8m0",
            scale_layout="mn_major",
        )
    with pytest.raises(ValueError, match="scale_layout"):
        quantize_fp8(
            x,
            granularity="token_group",
            group_size=128,
            scale_encoding="ue8m0",
            scale_layout="mn_major_tma",
        )
    with pytest.raises(ValueError, match="scale_layout"):
        quantize_fp8(x, scale_layout="mn_major_tma")


def test_hopper_small_m_fp8_sequential_scaling_avoids_scale_product_overflow() -> None:
    """Large ws and xs with small dot product must not overflow intermediate ws * xs."""
    if not Platform.get().is_hopper:
        pytest.skip("Hopper SM90 only")

    device = torch.device("cuda")
    m, n, k = 1, 128, 128
    a = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device=device)
    b = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device=device)
    # Finite extreme scales whose product (2**130) overflows FP32 (> 2**128), while
    # dot_val == 0 should stay finite 0 instead of 0 * inf = NaN.
    sa = torch.full((m, 1), 2.0**65, dtype=torch.float32, device=device)
    sb = torch.full((1, 1), 2.0**65, dtype=torch.float32, device=device)
    out = hopper_small_m_fp8_mm(a, b, sa, sb)
    assert torch.isfinite(out).all() and (out == 0).all()
