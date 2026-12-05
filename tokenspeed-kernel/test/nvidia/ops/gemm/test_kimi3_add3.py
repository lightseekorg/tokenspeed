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


"""K3 fused projection-add3 correctness and capture-safety contracts."""

import pytest
import tokenspeed_kernel.ops.gemm as kimi3
import torch
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cute_dsl import skinny_gemm
from utils import assert_no_cute_compile


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="requires Blackwell",
)
@pytest.mark.parametrize(
    "config_args",
    [
        (64, 32, 1, 32, True, "vector"),
        (128, 256, 2, 64, True, "tma"),
        (256, 96, 2, 96, False, "vector"),
        (256, 192, 2, 32, False, "tma"),
    ],
)
def test_cutlass_add3_rounding_and_strided_residuals(config_args):
    from tokenspeed_kernel.ops.activation.triton import add3
    from tokenspeed_kernel.thirdparty.cute_dsl.linear_add3 import (
        GemmConfig,
        _linear_add3,
        gemm,
    )

    torch.manual_seed(9611)
    config = GemmConfig(*config_args)
    m, n, k = 33, 128, 256
    x = torch.randint(-8, 9, (m, k), device="cuda").to(torch.bfloat16).div_(8)
    weight = torch.randint(-8, 9, (n, k), device="cuda").to(torch.bfloat16).div_(8)
    prefix = torch.randn(m, n + 128, device="cuda", dtype=torch.bfloat16)[:, :n]
    shared = torch.randn(m, n + 256, device="cuda", dtype=torch.bfloat16)[:, :n]
    projected = gemm(x, weight, config=config)
    actual = _linear_add3(x, weight, prefix, shared, config=config)
    torch.testing.assert_close(
        projected, torch.nn.functional.linear(x, weight), atol=0, rtol=0
    )
    torch.testing.assert_close(actual, add3(prefix, projected, shared), atol=0, rtol=0)
    empty = _linear_add3(x[:0], weight, prefix[:0], shared[:0], config=config)
    torch.testing.assert_close(empty, actual[:0], atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="requires Blackwell",
)
@pytest.mark.parametrize("n,k", [(128, 256), (256, 128)])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_cutlass_add3_auto_warms_configs_and_replays_changed_rows(n, k, enable_pdl):
    from tokenspeed_kernel.ops.activation.triton import add3
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.platform import pdl_enabled

    torch.manual_seed(9612)
    x = torch.randint(-8, 9, (4097, k), device="cuda").to(torch.bfloat16).div_(8)
    weight = torch.randint(-8, 9, (n, k), device="cuda").to(torch.bfloat16).div_(8)
    prefix = torch.randn(4097, n + 128, device="cuda", dtype=torch.bfloat16)[:, :n]
    shared = torch.randn(4097, n + 256, device="cuda", dtype=torch.bfloat16)[:, :n]

    def run(rows, solution):
        return kimi3.kimi3_latent_projection_add3(
            x[:rows], weight, prefix[:rows], shared[:rows], solution=solution
        )

    previous_pdl = pdl_enabled()
    pdl_enabled(enable_pdl)
    try:
        with kernel_warmup(enabled=True):
            run(33, "auto")
        with assert_no_cute_compile():
            for rows in (0, 1, 2, 4, 65, 257, 513, 1025, 2049, 4097):
                actual = run(rows, "auto")
                forced = run(rows, "cute_dsl")
                projected = torch.nn.functional.linear(x[:rows], weight)
                reference = add3(prefix[:rows], projected, shared[:rows])
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                torch.testing.assert_close(forced, reference, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run(65, "auto")
        x.mul_(0.5)
        prefix.add_(0.125)
        graph.replay()
        projected = torch.nn.functional.linear(x[:65], weight)
        reference = add3(prefix[:65], projected, shared[:65])
        torch.testing.assert_close(captured, reference, atol=0, rtol=0)
    finally:
        pdl_enabled(previous_pdl)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="requires Blackwell",
)
@pytest.mark.parametrize("weight_first", [False, True])
def test_cutlass_add3_addresses_rows_beyond_int32(weight_first):
    from tokenspeed_kernel.thirdparty.cute_dsl.linear_add3 import (
        GemmConfig,
        _linear_add3,
    )

    if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("requires 4 GiB for distant rows")
    x = torch.empty_strided((3, 256), (1 << 30, 1), device="cuda", dtype=torch.bfloat16)
    for row in x:
        row.fill_(0.125)
    weight = torch.full((128, 256), 1 / 32, device="cuda", dtype=torch.bfloat16)
    config = (
        GemmConfig(64, 32, 1, 32, True, "vector")
        if weight_first
        else GemmConfig(256, 96, 2, 96, False, "vector")
    )
    actual = _linear_add3(x, weight, x[:, 32:160], x[:, 128:], config=config)
    expected = torch.full((3, 128), 1.25, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _is_add3_arch() -> bool:
    # _SKINNY_ADD3_CONFIGS stores sm103-tuned TILE CONFIGS, not just a backend choice, so
    # it stays gated where it was swept -- mirrors _skinny_add3_arch_supported. Widening
    # it would run another architecture's tuning parameters unmeasured.
    return (
        current_platform().vendor == "nvidia"
        and torch.cuda.get_device_capability() == (10, 3)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_add3_arch(),
    reason="add3 route is measured for sm103 only",
)
@pytest.mark.parametrize("m", [1, 2])
def test_skinny_add3_matches_reference(m):
    torch.manual_seed(0)
    n, k = 7168, 3584
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 8
    a = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    # Column slice of a wider tensor, as the serving call site passes it.
    c_wide = torch.randn(m, 2 * n, device="cuda", dtype=torch.bfloat16)
    c = c_wide[:, n:]
    got = kimi3._skinny_gemv_add3(x, w, a, c, None).float()
    ref = a.float() + x.float() @ w.float().t() + c.float()
    # |out| ~ 8 (bf16 ulp 3e-2); atol spans the composed fallback's three
    # roundings when the GEMM term cancels against the addends.
    assert torch.allclose(got, ref, atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_add3_arch(),
    reason="_SKINNY_ADD3_CONFIGS holds sm103-tuned tile configs; unswept below that",
)
def test_kimi3_add3_forced_skinny_matches_composed():
    torch.manual_seed(1)
    m, n, k = 1, 7168, 3584
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 8
    a = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    c = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    forced = kimi3.kimi3_latent_projection_add3(
        x, w, a, c, solution="skinny_add3"
    ).float()
    composed = kimi3.kimi3_latent_projection_add3(
        x, w, a, c, solution="composed"
    ).float()
    assert torch.allclose(forced, composed, atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_add3_arch(),
    reason="add3 route is measured for sm103 only",
)
def test_skinny_add3_unwarmed_capture_falls_back(monkeypatch):
    torch.manual_seed(2)
    m, n, k = 1, 7168, 3584
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / 8
    a = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    c = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    dev = x.device.index or 0
    with kimi3._skinny_add3_warmed_lock:
        kimi3._skinny_add3_warmed.discard((dev, m, n, k))

    def _no_jit(*args, **kwargs):
        raise AssertionError("JIT compile attempted inside capture")

    monkeypatch.setattr(skinny_gemm.shape_dynamic_skinny_gemm, "_compile", _no_jit)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ref = a.float() + x.float() @ w.float().t() + c.float()
        with torch.cuda.graph(g):
            out = kimi3._skinny_gemv_add3(x, w, a, c, None)
        g.replay()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    assert torch.allclose(out.float(), ref, atol=5e-2, rtol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_add3_arch(),
    reason="fused add3 requires its measured architecture",
)
@pytest.mark.parametrize("m", [1, 2])
def test_skinny_add3_changed_input_replay_and_out(m):
    torch.manual_seed(31 + m)
    n, k = 7168, 3584
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / 8
    prefix = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    shared = torch.randn(m, n * 2, dtype=torch.bfloat16, device="cuda")[:, n:]
    storage = torch.full((m * n + 32,), 42, dtype=torch.bfloat16, device="cuda")
    out = storage[: m * n].view(m, n)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert kimi3._skinny_gemv_add3(x, weight, prefix, shared, out) is out
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        kimi3._skinny_gemv_add3(x, weight, prefix, shared, out)
    x.mul_(0.75)
    prefix.add_(0.25)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    expected = prefix.float() + x.float() @ weight.float().T + shared.float()
    torch.testing.assert_close(out.float(), expected, atol=5e-2, rtol=2e-2)
    assert torch.all(storage[m * n :] == 42)
