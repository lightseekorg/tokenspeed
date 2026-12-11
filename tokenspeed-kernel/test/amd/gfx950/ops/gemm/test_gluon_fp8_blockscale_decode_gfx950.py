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

"""Block-scale FP8 decode GEMM: in-kernel activation quantization and dispatch."""

from __future__ import annotations

import importlib

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.ops.quantization.triton import _fp8_token_group_quantize_kernel
from tokenspeed_kernel.workspace import capture_session, zeroed_state
from torch.profiler import ProfilerActivity, profile

decode = importlib.import_module(
    "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.blockscale_decode"
)

# GLM-5.3 attention projections: fused q_a/kv_a, q_b and wq_b, o_proj at TP8
# and TP4, plus a ragged N and the shortest K.
SHAPES = [(2688, 6144), (2048, 2048), (6144, 2048), (6144, 4096), (130, 256)]


def quantize_reciprocal(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The standalone token-group quantizer in its reciprocal form, the form
    the kernel's prologue promises to match bit for bit."""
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


def operands(m: int, n: int, k: int, seed: int = 3):
    torch.manual_seed(seed)
    # Rows of very different magnitude give every group its own scale.
    x = torch.randn((m, k), device="cuda") * torch.exp2(
        torch.randint(-6, 7, (m, 1), device="cuda").float()
    )
    w = (torch.randn((n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sw = torch.rand(((n + 127) // 128, k // 128), device="cuda") * 0.02 + 0.001
    return x.to(torch.bfloat16), w, sw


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


def launch(a, w, sa, sw, out=None, alpha=None):
    m, k = a.shape
    counters = zeroed_state(
        decode.gluon_mm_fp8_blockscale_decode_num_counters_gfx950(
            m, w.shape[0], k, quantize=sa is None
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return decode.launch_gluon_mm_fp8_blockscale_decode_gfx950(
        a, w, sa, sw, torch.bfloat16, alpha=alpha, counters=counters, out=out
    )


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 3, 4, 7, 16, 29, 64, 100, 128, 256, 512])
def test_matches_reference_and_quantizes_like_the_standalone_kernel(m, n, k):
    if not decode.supports_gluon_mm_fp8_blockscale_decode_gfx950(m, n, k):
        pytest.skip("shape staged rows exceed LDS")
    x, w, sw = operands(m, n, k)
    codes, scales = quantize_reciprocal(x)
    prequantized = launch(codes, w, scales, sw)
    assert_matches(prequantized, reference(codes, scales, w, sw))
    if decode._choose_config(m, n, k, True) is None:
        return
    fused = launch(x, w, None, sw)
    # The prologue reproduces the standalone codes and scales exactly, so the
    # two activation forms of one launch configuration agree bit for bit.
    if decode._choose_config(m, n, k, True) == decode._choose_config(m, n, k, False):
        assert torch.equal(fused, prequantized)
    else:
        torch.testing.assert_close(fused, prequantized, atol=0, rtol=8e-3)


@pytest.mark.parametrize("n,k", [(2048, 2048), (130, 256)])
def test_output_stride_multiplier_and_canaries(n, k):
    m = 5
    x, w, sw = operands(m, n, k)
    codes, scales = quantize_reciprocal(x)
    alpha = torch.tensor(0.5, device="cuda")
    backing = torch.full((m + 2, n + 32), -7, device="cuda", dtype=torch.bfloat16)
    out = backing[1 : m + 1, 16 : n + 16]
    assert launch(x, w, None, sw, out=out, alpha=alpha) is out
    expected = (launch(codes, w, scales, sw).float() * 0.5).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    assert torch.all(backing[[0, -1], :] == -7)
    assert torch.all(backing[1 : m + 1, :16] == -7)
    assert torch.all(backing[1 : m + 1, n + 16 :] == -7)


def test_strided_activation_scales():
    m, n, k = 9, 2048, 2048
    x, w, sw = operands(m, n, k)
    codes, scales = quantize_reciprocal(x)
    strided = torch.empty((m, 2 * (k // 128)), device="cuda")[:, ::2]
    strided.copy_(scales)
    torch.testing.assert_close(
        launch(codes, w, strided, sw), launch(codes, w, scales, sw), atol=0, rtol=0
    )


def test_rows_quantize_independently_of_the_batch():
    n, k = 6144, 2048
    x, w, sw = operands(16, n, k)
    batch = launch(x, w, None, sw)
    # One row bucket runs one launch configuration: a row's result does not
    # depend on the other rows.
    for m in (9, 11, 13):
        torch.testing.assert_close(
            launch(x[:m], w, None, sw), batch[:m], atol=0, rtol=0
        )


def test_graph_replay_reads_fresh_activations():
    m, n, k = 4, 2688, 6144
    x, w, sw = operands(m, n, k)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    launch(x, w, None, sw, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with capture_session(graph), torch.cuda.graph(graph):
        launch(x, w, None, sw, out=out)
    for seed in (5, 6):
        fresh, _, _ = operands(m, n, k, seed=seed)
        x.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, launch(fresh, w, None, sw), atol=0, rtol=0)


@pytest.mark.parametrize("m,n,k", [(32, 2688, 6144), (20, 2688, 6144)])
def test_split_k_is_deterministic_graph_safe_and_resets_counters(m, n, k):
    config = decode._choose_config(m, n, k, False)
    assert config is not None and config.split_k > 1
    x, w, sw = operands(m, n, k)
    codes, scales = quantize_reciprocal(x)
    counters = torch.zeros(
        decode.gluon_mm_fp8_blockscale_decode_num_counters_gfx950(
            m, n, k, quantize=False
        ),
        dtype=torch.int32,
        device="cuda",
    )

    def run(a, out):
        return decode.launch_gluon_mm_fp8_blockscale_decode_gfx950(
            a, w, scales, sw, torch.bfloat16, alpha=None, counters=counters, out=out
        )

    first = run(codes, None)
    # Partials are summed in split order, not arrival order.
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
    fresh, _, _ = operands(m, n, k, seed=9)
    fresh_codes, fresh_scales = quantize_reciprocal(fresh)
    staged.copy_(fresh_codes)
    scales.copy_(fresh_scales)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(fresh_codes, None))
    assert int(counters.abs().sum()) == 0


@pytest.mark.parametrize(
    "bucket_rows,n,k",
    [
        ((1, 3, 4), 2048, 2048),
        ((5, 8), 2048, 2048),
        ((9, 13, 16), 2048, 2048),
        ((17, 32), 2048, 2048),
        # A split-K bucket.
        ((17, 20, 32), 2688, 6144),
    ],
)
def test_rows_within_a_bucket_reuse_compiled_kernels(bucket_rows, n, k):
    x, w, sw = operands(bucket_rows[-1], n, k)
    codes, scales = quantize_reciprocal(x)
    if bucket_rows[0] <= 16:
        launch(x[: bucket_rows[0]], w, None, sw)
    launch(codes[: bucket_rows[0]], w, scales[: bucket_rows[0]], sw)
    with assert_no_triton_compile(decode.gluon_mm_fp8_blockscale_decode_gfx950):
        for m in bucket_rows[1:]:
            if m <= 16:
                launch(x[:m], w, None, sw)
            launch(codes[:m], w, scales[:m], sw)


@pytest.mark.parametrize(
    "m,n,k,quantizes_in_kernel",
    [(4, 2688, 6144, True), (4, 6144, 2048, True), (32, 2048, 2048, False)],
)
def test_mm_passes_bf16_activations_to_the_decode_kernel(m, n, k, quantizes_in_kernel):
    x, w, sw = operands(m, n, k)
    codes, scales = quantize_reciprocal(x)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    def run():
        return kernel_mm(
            x,
            w,
            A_scales=None,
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
    assert any("gluon_mm_fp8_blockscale_decode_gfx950" in name for name in launched)
    # Shapes the kernel quantizes itself launch no standalone quantizer.
    assert any("quantize" in name for name in launched) != quantizes_in_kernel
    if quantizes_in_kernel:
        torch.testing.assert_close(actual, launch(x, w, None, sw), atol=0, rtol=0)
    else:
        # Quantized first by the default token-group quantizer, which divides
        # by the scale instead of multiplying by its reciprocal.
        codes, scales = quantize_fp8(
            x, granularity="token_group", group_size=128, scale_encoding="float32"
        )
        assert_matches(actual, reference(codes, scales, w, sw))


@pytest.mark.parametrize(
    "a_dtype,scaled,error",
    [
        (torch.float16, False, TypeError),
        (torch.float8_e4m3fn, False, TypeError),
        (torch.bfloat16, True, TypeError),
    ],
)
def test_activation_contract_is_explicit(a_dtype, scaled, error):
    n, k = 256, 256
    x, w, sw = operands(4, n, k)
    scales = torch.ones((4, 2), device="cuda") if scaled else None
    with pytest.raises(error, match="E4M3 A with FP32 scales or BF16 A"):
        launch(x.to(a_dtype), w, scales, sw)


def test_unaligned_rows_are_rejected():
    n, k = 256, 256
    x, w, sw = operands(4, n, k)
    backing = torch.empty((4, k + 3), device="cuda", dtype=torch.bfloat16)
    view = backing[:, :k]
    view.copy_(x)
    with pytest.raises(ValueError, match="16-byte aligned rows"):
        launch(view, w, None, sw)


# The block-scale dispatch takes these weights' chunk-sized launches too.
@pytest.mark.parametrize("n,k", SHAPES[:4])
def test_warmup_prepares_every_row_bucket(n, k):
    """The startup's forwards run each projection over a whole chunk, which
    the block-scale dispatch sends to a large-M kernel. Under warmup that
    launch compiles the decode GEMM of every row bucket, with the
    activations quantized first or in the kernel as the dispatch takes
    them, so a mixed batch, a short extend or a draft step compiles
    nothing."""
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    x, w, sw = operands(1024, n, k)

    def run(m: int) -> None:
        kernel_mm(
            x[:m],
            w,
            A_scales=None,
            B_scales=sw,
            out_dtype=torch.bfloat16,
            block_size=[128, 128],
            quant="mxfp8",
        )

    def warm() -> None:
        with kernel_warmup(enabled=True):
            run(1024)

    assert_warmup_covers(
        (decode.gluon_mm_fp8_blockscale_decode_gfx950,),
        warm,
        run,
        (1, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 200, 256, 300, 512),
    )
