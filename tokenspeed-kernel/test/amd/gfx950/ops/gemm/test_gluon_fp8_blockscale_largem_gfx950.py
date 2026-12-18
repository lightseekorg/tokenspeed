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

"""Large-M FP32 block-scale GEMM: numerics, whole-wave row bands and dispatch."""

from __future__ import annotations

import importlib

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.workspace import capture_session
from torch.profiler import ProfilerActivity, profile

amd_mm = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm")
midm = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_midm"
)


def operands(m: int, n: int, k: int, seed: int = 3):
    torch.manual_seed(seed)
    # Rows of very different magnitude give every group its own scale.
    x = torch.randn((m, k), device="cuda") * torch.exp2(
        torch.randint(-6, 7, (m, 1), device="cuda").float()
    )
    codes, scales = quantize_fp8(
        x.to(torch.bfloat16),
        granularity="token_group",
        group_size=128,
        scale_encoding="float32",
    )
    w = (torch.randn((n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sw = torch.rand(((n + 127) // 128, k // 128), device="cuda") * 0.02 + 0.001
    return codes, scales, w, sw


def reference(codes, scales, w, sw) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact product and the sum of its terms' magnitudes."""
    a = codes.double() * scales.double().repeat_interleave(128, 1)
    block_scales = sw.double().repeat_interleave(128, 0)[: w.shape[0]]
    b = w.double() * block_scales.repeat_interleave(128, 1)
    return a @ b.T, a.abs() @ b.abs().T


def assert_matches(actual: torch.Tensor, expected) -> None:
    # BF16 rounds the output (2^-8 relative); FP32 accumulation, partly inside
    # the FP8 MFMA, rounds relative to the terms' magnitudes.
    exact, magnitude = expected
    error = (actual.double() - exact).abs()
    bound = 2.0**-8 * exact.abs() + 2.0**-16 * magnitude
    assert bool((error <= bound).all()), (error - bound).max().item()


def run(a, w, sa, sw, out=None, alpha=None):
    return kernel_mm(
        a,
        w,
        A_scales=sa,
        B_scales=sw,
        out_dtype=torch.bfloat16,
        alpha=alpha,
        block_size=[128, 128],
        quant="mxfp8",
        out=out,
    )


# GLM-5.3 attention projections (N, K): fused q_a/kv_a 2688 x 6144, o_proj
# 6144 x 4096 (TP4) and 6144 x 2048 (TP8), q_b/wq_b 4096 x 2048 (TP4) and
# 2048 x 2048 (TP8), at row counts covering each large-M policy.
@pytest.mark.parametrize(
    "m,n,k",
    [
        # One wave of 256x256 tiles, then 2304 rows split two ways in K.
        pytest.param(8192, 2688, 6144, id="band-split-remainder"),
        # Whole waves, then a moderate-M remainder.
        pytest.param(6001, 2688, 6144, id="band-small-remainder"),
        pytest.param(3000, 6144, 4096, id="band-moderate-remainder"),
        pytest.param(5000, 4096, 2048, id="band-q_b"),
        # 256x256 tiles split three ways in K.
        pytest.param(1700, 2688, 6144, id="large-tile-split"),
        # 128x128 tiles whose column halves share one weight scale.
        pytest.param(3000, 2688, 6144, id="shared-scale-128"),
        pytest.param(2000, 2048, 2048, id="shared-scale-128-q_b"),
        # A remainder too large for a band, and exactly three waves.
        pytest.param(4096, 6144, 4096, id="single-launch"),
        pytest.param(8192, 6144, 2048, id="whole-waves"),
    ],
)
def test_matches_reference(m, n, k):
    codes, scales, w, sw = operands(m, n, k)
    assert_matches(run(codes, w, scales, sw), reference(codes, scales, w, sw))


def unaligned_rows(value: torch.Tensor) -> torch.Tensor:
    """A copy whose rows start off 16-byte boundaries."""
    rows, k = value.shape
    backing = torch.empty(rows * (k + 3) + 1, device="cuda", dtype=value.dtype)
    view = backing[1:].as_strided(value.shape, (k + 3, 1))
    view.copy_(value)
    return view


# The 256x256 tile's warp-pipelined K loop on the paths GLM-5.3's shapes skip.
@pytest.mark.parametrize(
    "m,n,k,unaligned",
    [
        # Column halves span two weight-scale blocks: per-column scales.
        pytest.param(4096, 4000, 4096, False, id="column-scales"),
        # K beyond the staged weight-scale table, split two ways in K.
        pytest.param(4096, 2048, 10240, False, id="long-k-split"),
        # Rows off 16-byte boundaries copy values through registers.
        pytest.param(4096, 4096, 4096, True, id="unaligned-values"),
    ],
)
def test_large_tile_matches_reference(m, n, k, unaligned):
    # Each shape must select the 256x256 tile to cover its loop.
    assert amd_mm._fp32_launch_config(m, n, k).block_m == 256
    codes, scales, w, sw = operands(m, n, k)
    expected = reference(codes, scales, w, sw)
    if unaligned:
        codes, w = unaligned_rows(codes), unaligned_rows(w)
    assert_matches(run(codes, w, scales, sw), expected)


@pytest.mark.parametrize(
    "m,n,k,rows",
    [(8192, 2688, 6144, 5888), (3000, 6144, 4096, 2560), (5000, 4096, 2048, 4096)],
)
def test_band_rows_match_launching_each_part_alone(m, n, k, rows):
    codes, scales, w, sw = operands(m, n, k)
    whole = run(codes, w, scales, sw)
    # The whole-wave rows and the remainder each run what a launch of just
    # those rows runs.
    torch.testing.assert_close(
        whole[:rows], run(codes[:rows], w, scales[:rows], sw), atol=0, rtol=0
    )
    torch.testing.assert_close(
        whole[rows:], run(codes[rows:], w, scales[rows:], sw), atol=0, rtol=0
    )


def launched(fn) -> list[str]:
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    # HIP reports kernel descriptor symbols (``<kernel>.kd``).
    return [name.removesuffix(".kd") for name in names if name.startswith("gluon_mm_")]


GENERAL = "gluon_mm_mxfp8_gfx950"
REDUCE = "gluon_mm_mxfp8_reduce_gfx950"
MIDM = "gluon_mm_fp8_blockscale_midm_gfx950"


@pytest.mark.parametrize(
    "m,n,k,kernels",
    [
        (8192, 2688, 6144, [GENERAL, GENERAL, REDUCE]),
        (3000, 6144, 4096, [GENERAL, MIDM]),
        (1700, 2688, 6144, [GENERAL, REDUCE]),
        (1500, 2688, 6144, [MIDM]),
        (2000, 4096, 2048, [MIDM]),
        (8192, 6144, 4096, [GENERAL]),
    ],
)
def test_mm_selects_the_tuned_large_m_launches(m, n, k, kernels):
    codes, scales, w, sw = operands(m, n, k)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    assert launched(lambda: run(codes, w, scales, sw, out=out)) == kernels


@pytest.mark.parametrize(
    "rows,n,k",
    [
        # Plain 256x256 launches.
        ((3100, 3500), 2688, 6144),
        ((4200, 4600), 6144, 4096),
        # One band of 5888 rows, then remainders in one moderate-M bucket.
        ((7000, 7300), 2688, 6144),
    ],
)
def test_row_counts_within_a_policy_reuse_compiled_kernels(rows, n, k):
    codes, scales, w, sw = operands(rows[-1], n, k)
    run(codes[: rows[0]], w, scales[: rows[0]], sw)
    with assert_no_triton_compile(
        amd_mm.gluon_mm_mxfp8_gfx950,
        amd_mm.gluon_mm_mxfp8_reduce_gfx950,
        midm.gluon_mm_fp8_blockscale_midm_gfx950,
    ):
        for m in rows[1:]:
            run(codes[:m], w, scales[:m], sw)


def test_band_output_stride_multiplier_and_canaries():
    m, n, k = 3000, 6144, 4096
    codes, scales, w, sw = operands(m, n, k)
    alpha = torch.tensor(0.5, device="cuda")
    backing = torch.full((m + 2, n + 32), -7, device="cuda", dtype=torch.bfloat16)
    out = backing[1 : m + 1, 16 : n + 16]
    assert run(codes, w, scales, sw, out=out, alpha=alpha) is out
    expected = (run(codes, w, scales, sw).float() * 0.5).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert torch.all(backing[[0, -1], :] == -7)
    assert torch.all(backing[1 : m + 1, :16] == -7)
    assert torch.all(backing[1 : m + 1, n + 16 :] == -7)


@pytest.mark.parametrize("m,n,k", [(8192, 2688, 6144), (3000, 6144, 4096)])
def test_band_launches_replay_in_a_graph(m, n, k):
    codes, scales, w, sw = operands(m, n, k)
    staged_codes, staged_scales = codes.clone(), scales.clone()
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    run(staged_codes, w, staged_scales, sw, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with capture_session(graph), torch.cuda.graph(graph):
        run(staged_codes, w, staged_scales, sw, out=out)
    fresh_codes, fresh_scales, _, _ = operands(m, n, k, seed=9)
    staged_codes.copy_(fresh_codes)
    staged_scales.copy_(fresh_scales)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(fresh_codes, w, fresh_scales, sw))
