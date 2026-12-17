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
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 MXFP8 decode GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import mm_mxfp8_swiglu_quantize_fp8  # noqa: E402
from tokenspeed_kernel.ops.quantization import (  # noqa: E402
    silu_and_mul_quantize_fp8_group32,
)
from tokenspeed_kernel.workspace import capture_session, zeroed_state  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode, mm  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (  # noqa: E402
    gluon_mm_mxfp8_decode_gfx950,
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
    launch_gluon_mm_mxfp8_decode_swiglu_gfx950,
)

# Inputs dequantize exactly and both sides accumulate in FP32 before one BF16
# rounding, so outputs differ by at most one BF16 ULP (2**-8 relative) plus
# FP32 accumulation-order noise on near-zero outputs.
_ATOL = 1e-3
_RTOL = 2**-8


def _operands(m: int, n: int, k: int):
    a = (torch.randn((m, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    a_scales = torch.randint(120, 130, (m, k // 32), device="cuda", dtype=torch.uint8)
    b_scales = torch.randint(118, 128, (n, k // 32), device="cuda", dtype=torch.uint8)
    return a, b, a_scales, b_scales


def _reference(a, b, a_scales, b_scales) -> torch.Tensor:
    return torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, torch.float32, block_size=[1, 32]
    )


def _run(a, b, a_scales, b_scales, out=None) -> torch.Tensor:
    counters = zeroed_state(
        gluon_mm_mxfp8_decode_num_counters_gfx950(
            a.shape[0], b.shape[0], a.shape[1], fp32_scales=False, preshuffled=False
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=out,
        B_preshuffled=None,
    )


@pytest.mark.parametrize(
    "m,n,k",
    [
        # DeepSeek V4.1 TP4 decode projections across the M buckets.
        (1, 8192, 1280),
        (6, 5120, 2048),
        (24, 1152, 5120),
        (48, 1792, 5120),
        (96, 5120, 576),
        (192, 8192, 1280),
        (256, 1536, 5120),
        # The 512-row bucket, inside and at its top.
        (384, 1152, 5120),
        (512, 4096, 1280),
        # Ragged N and a K that is not a multiple of the K tile.
        (37, 1000, 800),
    ],
)
def test_matches_dequantized_reference(m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    actual = _run(a, b, a_scales, b_scales)
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


def test_rows_past_256_need_a_512_bucket() -> None:
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(384, 1152, 5120)
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(512, 4096, 1280)
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(513, 4096, 1280)
    # (1000, 800) has no tuned configs, so no 512 bucket.
    assert decode.supports_gluon_mm_mxfp8_decode_gfx950(256, 1000, 800)
    assert not decode.supports_gluon_mm_mxfp8_decode_gfx950(257, 1000, 800)
    # FP32 block scales keep the decode kernel at 256 rows or fewer.
    assert mm.is_fp32_blockscale_decode_problem(256, 4096, 1280)
    assert not mm.is_fp32_blockscale_decode_problem(257, 4096, 1280)


def test_k_tail_ignores_scale_bytes_past_k() -> None:
    # K = 800 ends inside a 128-value K tile. The scale rows are views into
    # rows padded with NaN codes (0xFF); the padded groups must not read them.
    torch.manual_seed(0)
    m, n, k = 37, 1000, 800
    a, b, a_scales, b_scales = _operands(m, n, k)
    padded = []
    for scales in (a_scales, b_scales):
        backing = torch.full(
            (scales.shape[0], scales.shape[1] + 7),
            0xFF,
            dtype=torch.uint8,
            device="cuda",
        )
        backing[:, : scales.shape[1]] = scales
        padded.append(backing[:, : scales.shape[1]])
    actual = _run(a, b, padded[0], padded[1])
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


def test_writes_strided_out_deterministically() -> None:
    torch.manual_seed(0)
    m, n, k = 6, 1152, 5120  # split-K route
    a, b, a_scales, b_scales = _operands(m, n, k)
    backing = torch.empty((m, n + 24), device="cuda", dtype=torch.bfloat16)
    out = backing[:, :n]
    actual = _run(a, b, a_scales, b_scales, out=out)
    assert actual is out
    torch.testing.assert_close(
        out.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )
    # The split-K reduction sums partials in split order.
    for _ in range(3):
        assert torch.equal(_run(a, b, a_scales, b_scales), actual)


def test_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    n, k = 1792, 5120
    a, b, a_scales, b_scales = _operands(256, n, k)
    expected = _reference(a, b, a_scales, b_scales)

    def run(rows: int) -> torch.Tensor:
        return _run(a[:rows], b, a_scales[:rows], b_scales)

    # One row count per M bucket compiles each tile configuration.
    for rows in (1, 32, 33, 128, 129):
        run(rows)
    with assert_no_triton_compile(gluon_mm_mxfp8_decode_gfx950):
        for rows in (2, 5, 6, 10, 12, 20, 24, 40, 48, 80, 96, 120, 144, 186, 192):
            # Rows are independent: a shorter batch is a prefix.
            torch.testing.assert_close(
                run(rows).float(), expected[:rows], atol=_ATOL, rtol=_RTOL
            )


def test_hip_graph_replay_keeps_counters_zeroed() -> None:
    # A captured split-K launch gets counters zeroed outside the graph; every
    # replay leaves them zeroed for the next.
    torch.manual_seed(0)
    m, n, k = 12, 1152, 5120  # split-K route
    a, b, a_scales, b_scales = _operands(m, n, k)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _run(a, b, a_scales, b_scales, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _run(a, b, a_scales, b_scales, out=out)
    stream.synchronize()

    for _ in range(3):
        new_a, _, new_scales, _ = _operands(m, n, k)
        a.copy_(new_a)
        a_scales.copy_(new_scales)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.float(),
            _reference(a, b, a_scales, b_scales),
            atol=_ATOL,
            rtol=_RTOL,
        )


def _run_swiglu(a, b, a_scales, b_scales, limit):
    counters = zeroed_state(
        max(
            1,
            gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950(
                a.shape[0], b.shape[0], a.shape[1]
            ),
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_mxfp8_decode_swiglu_gfx950(
        a, b, a_scales, b_scales, limit, counters
    )


@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize("m", [1, 12, 24, 48, 96, 192, 384, 512])
def test_swiglu_epilogue_is_the_tile_gemm_then_silu_and_mul_quantize(
    m: int, limit: float | None
) -> None:
    # The V4.1 shared expert gate/up at TP4, in every M bucket.
    torch.manual_seed(m)
    n, k = 1152, 5120
    a, b, a_scales, b_scales = _operands(m, n, k)

    codes, scales = _run_swiglu(a, b, a_scales, b_scales, limit)

    # The same tile's BF16 GEMM in weight row order: each output sums its K
    # products in the same order.
    config = decode._choose_swiglu_config(m, n, k)
    counters = zeroed_state(
        max(1, decode.gluon_mm_mxfp8_decode_swiglu_num_counters_gfx950(m, n, k)),
        dtype=torch.int32,
        device=a.device,
    )
    gate_up = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    decode._launch(a, b, a_scales, b_scales, gate_up, config, counters, None, None)
    want_codes, want_scales = silu_and_mul_quantize_fp8_group32(gate_up, limit)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)


def test_swiglu_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    n, k = 1152, 5120
    a, b, a_scales, b_scales = _operands(512, n, k)

    def run(rows: int) -> None:
        _run_swiglu(a[:rows], b, a_scales[:rows], b_scales, 10.0)

    # One row count per M bucket compiles each tile configuration.
    for rows in (1, 17, 33, 65, 129, 257):
        run(rows)
    with assert_no_triton_compile(gluon_mm_mxfp8_decode_gfx950):
        for rows in (2, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 500):
            run(rows)


def test_swiglu_op_runs_only_where_a_tile_is_tuned() -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(12, 1152, 5120)
    codes, scales = mm_mxfp8_swiglu_quantize_fp8(a, a_scales, b, b_scales, 10.0)
    want_codes, want_scales = _run_swiglu(a, b, a_scales, b_scales, 10.0)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)
    # Past the largest M bucket, and a shape without tuned tiles.
    a, b, a_scales, b_scales = _operands(513, 1152, 5120)
    assert mm_mxfp8_swiglu_quantize_fp8(a, a_scales, b, b_scales, 10.0) is None
    a, b, a_scales, b_scales = _operands(12, 2048, 5120)
    assert mm_mxfp8_swiglu_quantize_fp8(a, a_scales, b, b_scales, 10.0) is None
