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

"""Moderate-M FP8 block-scale GEMM: numerics, split-K, bounds and dispatch."""

from __future__ import annotations

import importlib

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.workspace import capture_session, zeroed_state
from torch.profiler import ProfilerActivity, profile

midm = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_midm"
)

# GLM-5.3 attention projections: fused q_a/kv_a, q_b and wq_b, o_proj at TP8
# and TP4, plus untuned shapes with a ragged N and the shortest K.
SHAPES = [(2688, 6144), (2048, 2048), (4096, 2048), (6144, 4096), (130, 256)]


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


def counters_for(m, n, k):
    return zeroed_state(
        midm.gluon_mm_fp8_blockscale_midm_num_counters_gfx950(m, n, k),
        dtype=torch.int32,
        device="cuda",
    )


def launch(a, w, sa, sw, out=None, alpha=None, counters=None):
    m, k = a.shape
    if counters is None:
        counters = counters_for(m, w.shape[0], k)
    return midm.launch_gluon_mm_fp8_blockscale_midm_gfx950(
        a, w, sa, sw, torch.bfloat16, alpha=alpha, counters=counters, out=out
    )


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 31, 64, 100, 128, 200, 256, 384, 512, 1000, 1500])
def test_matches_reference(m, n, k):
    codes, scales, w, sw = operands(m, n, k)
    assert_matches(launch(codes, w, scales, sw), reference(codes, scales, w, sw))


@pytest.mark.parametrize("n,k,m,rows", [(2688, 6144, 128, 100), (4096, 2048, 512, 300)])
def test_rows_do_not_depend_on_the_rest_of_the_batch(n, k, m, rows):
    codes, scales, w, sw = operands(m, n, k)
    batch = launch(codes, w, scales, sw)
    # One bucket runs one configuration; masked rows past M change nothing.
    torch.testing.assert_close(
        launch(codes[:rows], w, scales[:rows], sw), batch[:rows], atol=0, rtol=0
    )


@pytest.mark.parametrize("m,n,k", [(128, 2688, 6144), (64, 6144, 4096)])
def test_split_k_is_deterministic_graph_safe_and_resets_counters(m, n, k):
    assert midm._choose_config(m, n, k).split_k > 1
    codes, scales, w, sw = operands(m, n, k)
    counters = torch.zeros(
        midm.gluon_mm_fp8_blockscale_midm_num_counters_gfx950(m, n, k),
        dtype=torch.int32,
        device="cuda",
    )

    def run(a, out):
        return launch(a, w, scales, sw, out=out, counters=counters)

    first = run(codes, None)
    # Partials are summed in split order, not arrival order.
    for _ in range(3):
        assert torch.equal(run(codes, None), first)
    assert int(counters.abs().sum()) == 0
    assert_matches(first, reference(codes, scales, w, sw))
    out = torch.empty_like(first)
    staged = codes.clone()
    run(staged, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with capture_session(graph), torch.cuda.graph(graph):
        run(staged, out)
    fresh_codes, fresh_scales, _, _ = operands(m, n, k, seed=9)
    staged.copy_(fresh_codes)
    scales.copy_(fresh_scales)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(fresh_codes, None))
    assert int(counters.abs().sum()) == 0


def test_output_stride_multiplier_and_canaries():
    m, n, k = 70, 130, 256
    codes, scales, w, sw = operands(m, n, k)
    alpha = torch.tensor(0.5, device="cuda")
    backing = torch.full((m + 2, n + 32), -7, device="cuda", dtype=torch.bfloat16)
    out = backing[1 : m + 1, 16 : n + 16]
    assert launch(codes, w, scales, sw, out=out, alpha=alpha) is out
    expected = (launch(codes, w, scales, sw).float() * 0.5).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert torch.all(backing[[0, -1], :] == -7)
    assert torch.all(backing[1 : m + 1, :16] == -7)
    assert torch.all(backing[1 : m + 1, n + 16 :] == -7)


def test_strided_activation_scales():
    m, n, k = 100, 2048, 2048
    codes, scales, w, sw = operands(m, n, k)
    strided = torch.empty((m, 2 * (k // 128)), device="cuda")[:, ::2]
    strided.copy_(scales)
    torch.testing.assert_close(
        launch(codes, w, strided, sw), launch(codes, w, scales, sw), atol=0, rtol=0
    )


def test_weight_rows_up_to_the_32_bit_offset_bound():
    # Load offsets are 32-bit from the weight's base pointer. Rows 1 MiB apart
    # put the last weight rows just below 2 GiB (only the rows used are
    # written); one more row is rejected on the host.
    m, k, row_stride = 64, 256, 1 << 20
    n = (1 << 31) // row_stride
    codes, scales, compact, sw = operands(m, n, k)
    storage = torch.empty(n * row_stride, device="cuda", dtype=torch.uint8)
    rows = storage.as_strided((n, k), (row_stride, 1))
    rows.copy_(compact.view(torch.uint8))
    w = rows.view(torch.float8_e4m3fn)
    torch.testing.assert_close(
        launch(codes, w, scales, sw), launch(codes, compact, scales, sw), atol=0, rtol=0
    )
    del storage, rows, w
    larger = torch.empty((n + 1) * row_stride, device="cuda", dtype=torch.uint8)
    w = larger.as_strided((n + 1, k), (row_stride, 1)).view(torch.float8_e4m3fn)
    sw = torch.ones(((n + 128) // 128, k // 128), device="cuda")
    with pytest.raises(ValueError, match="less than 2 GiB"):
        launch(codes, w, scales, sw)


@pytest.mark.parametrize(
    "bucket_rows,n,k",
    [
        ((65, 100, 128), 2688, 6144),
        ((257, 300, 512), 4096, 2048),
        ((1025, 1500, 2048), 4096, 2048),
    ],
)
def test_rows_within_a_bucket_reuse_compiled_kernels(bucket_rows, n, k):
    codes, scales, w, sw = operands(bucket_rows[-1], n, k)
    launch(codes[: bucket_rows[0]], w, scales[: bucket_rows[0]], sw)
    with assert_no_triton_compile(midm.gluon_mm_fp8_blockscale_midm_gfx950):
        for m in bucket_rows[1:]:
            launch(codes[:m], w, scales[:m], sw)


@pytest.mark.parametrize("bf16_activations", [False, True])
@pytest.mark.parametrize("m,n,k", [(128, 4096, 2048), (200, 2688, 6144)])
def test_mm_selects_the_kernel_for_tuned_shapes(m, n, k, bf16_activations):
    codes, scales, w, sw = operands(m, n, k)
    x = codes.to(torch.bfloat16) * scales.to(torch.bfloat16).repeat_interleave(128, 1)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    def run():
        return kernel_mm(
            x if bf16_activations else codes,
            w,
            A_scales=None if bf16_activations else scales,
            B_scales=sw,
            out_dtype=torch.bfloat16,
            block_size=[128, 128],
            quant="mxfp8",
            out=out,
        )

    run()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        actual = run()
        torch.cuda.synchronize()
    launched = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    assert actual is out
    assert any("gluon_mm_fp8_blockscale_midm_gfx950" in name for name in launched)
    if bf16_activations:
        # Quantized first by the token-group quantizer.
        codes, scales = quantize_fp8(
            x, granularity="token_group", group_size=128, scale_encoding="float32"
        )
    assert_matches(actual, reference(codes, scales, w, sw))


def test_contract_is_explicit():
    m, n, k = 64, 256, 256
    codes, scales, w, sw = operands(m, n, k)
    with pytest.raises(TypeError, match="E4M3 A and B"):
        launch(codes.to(torch.bfloat16), w, scales, sw)
    with pytest.raises(ValueError, match="does not cover"):
        launch(torch.cat([codes] * 33), w, torch.cat([scales] * 33), sw)
    backing = torch.empty((m, k + 3), device="cuda", dtype=torch.float8_e4m3fn)
    view = backing[:, :k]
    view.copy_(codes)
    with pytest.raises(ValueError, match="16-byte aligned rows"):
        launch(view, w, scales, sw)
