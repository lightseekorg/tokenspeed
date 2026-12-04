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

"""gfx950 narrow split-K GEMM (``gluon_mm_a16w16_narrow_gfx950``)."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the narrow split-K GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import _mm_selected_kernel_name, mm  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.workspace import capture_session  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.narrow import (  # noqa: E402
    gluon_mm_a16w16_narrow_gfx950,
    gluon_mm_a16w16_narrow_reduce_gfx950,
    launch_gluon_mm_a16w16_narrow_gfx950,
    prefers_gluon_mm_a16w16_narrow_gfx950,
)

# Qwen4-35B-A3B hyper-connection down|inject projection (256 + 4 rows padded
# to 264) and its final mixer (256 rows).
_HC_DOWN = (264, 8192)
_HC_FINAL = (256, 8192)
# A power-of-two part of 32 plus a tail, and the shortest K (two chunks).
_SMALL = (40, 4096)


def _problem(n: int, k: int, rows: int, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _narrow(a, weight, out=None):
    return launch_gluon_mm_a16w16_narrow_gfx950(a, weight, out=out)


@pytest.mark.parametrize("m", [1, 129, 6144])
def test_narrow_rounds_the_exact_product_once(m: int):
    """With small integer inputs every FP32 partial and their sum are exact
    (at most 8192 * 64 < 2**24), so the result is the BF16-rounded exact
    product."""
    n, k = _HC_DOWN
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    actual = _narrow(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", [1, 127, 128, 129, 6144, 8192])
@pytest.mark.parametrize("n,k", [_HC_DOWN, _HC_FINAL, _SMALL])
def test_narrow_matches_fp64_reference(n: int, k: int, m: int):
    a, weight = _problem(n, k, m)
    expected = a.double() @ weight.double().T
    torch.testing.assert_close(
        _narrow(a, weight).double(), expected, atol=1e-5, rtol=2**-8
    )


def test_narrow_rows_do_not_depend_on_the_batch():
    """The K split and the order inside a chunk are fixed per weight shape:
    a row's bits depend only on that row and the weight."""
    a, weight = _problem(*_HC_DOWN, 8192)
    full = _narrow(a, weight).view(torch.int16)
    for m in (1, 300, 6144, 7001):
        got = _narrow(a[:m].contiguous(), weight).view(torch.int16)
        assert torch.equal(got, full[:m]), f"rows differ at M={m}"
    shifted = torch.cat((a[5000:5007], a[:6137]))
    got = _narrow(shifted.contiguous(), weight).view(torch.int16)
    assert torch.equal(got[7:], full[:6137])


def test_narrow_writes_only_its_rows():
    m = 6200
    a, weight = _problem(*_HC_DOWN, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full((m + 40, _HC_DOWN[0]), guard, dtype=torch.int16, device="cuda")
    buffer = buffer.view(torch.bfloat16)
    result = _narrow(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(
        buffer[:m].view(torch.int16), _narrow(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_narrow_refuses_unsupported_operands():
    a, weight = _problem(*_HC_DOWN, 256)
    with pytest.raises(ValueError, match="contiguous"):
        _narrow(a[::2], weight)
    unaligned = torch.empty(256 * 8192 + 1, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned activation"):
        _narrow(unaligned[1:].view(256, 8192).copy_(a), weight)
    with pytest.raises(ValueError, match="does not take"):
        _narrow(a, torch.cat((weight, weight[:40])))
    with pytest.raises(ValueError, match="does not take"):
        _narrow(a[:, :2048].contiguous(), weight[:, :2048].contiguous())


def test_narrow_row_count_does_not_recompile():
    """M is a runtime argument of both launches."""
    a, weight = _problem(*_HC_DOWN, 8192)
    _narrow(a[:6144].contiguous(), weight)
    with assert_no_triton_compile(
        gluon_mm_a16w16_narrow_gfx950, gluon_mm_a16w16_narrow_reduce_gfx950
    ):
        for m in (1, 257, 3000, 6144, 7777, 8192):
            _narrow(a[:m].contiguous(), weight)


def test_narrow_offsets_past_int32_in_large_storages():
    """Row-tile bases advance in int64: an activation and FP32 partials past
    2**31 bytes give the right last rows."""
    n, k = _HC_DOWN
    rows = 131200  # activation bytes 2**31 + 2 MB
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.zeros((rows, k), dtype=torch.bfloat16, device="cuda")
    a[-300:] = torch.randn((300, k), device="cuda", generator=generator).to(
        torch.bfloat16
    )
    weight = (0.02 * torch.randn((n, k), device="cuda", generator=generator)).to(
        torch.bfloat16
    )
    out = _narrow(a, weight)
    expected = a[-300:].double() @ weight.double().T
    torch.testing.assert_close(out[-300:].double(), expected, atol=1e-5, rtol=2**-8)
    assert not bool(out[:-300].any())


def test_narrow_replays_in_a_captured_graph():
    a, weight = _problem(*_HC_DOWN, 6144)
    out = torch.empty((6144, _HC_DOWN[0]), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _narrow(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _narrow(a, weight, out=out)
    stream.synchronize()
    for _ in range(2):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.double(), a.double() @ weight.double().T, atol=1e-5, rtol=2**-8
        )


def test_mm_selects_narrow_on_its_measured_rows():
    """mm takes the narrow GEMM exactly on the projection's measured rows and
    returns its bits."""
    n, k = _HC_DOWN
    weight = _problem(n, k, 1)[1]
    for m in (256, 6143, 6144, 7000, 8192, 8193, 16384):
        x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
        name = _mm_selected_kernel_name(
            x,
            weight,
            A_scales=None,
            B_scales=None,
            out_dtype=torch.bfloat16,
            quant=None,
            features=None,
        )
        assert (name == "gluon_mm_a16w16_narrow_gfx950") is (
            prefers_gluon_mm_a16w16_narrow_gfx950(m, n, k)
        ), (m, name)
        assert prefers_gluon_mm_a16w16_narrow_gfx950(m, n, k) is (6144 <= m <= 8192)
    a, _ = _problem(n, k, 8192)
    assert torch.equal(
        mm(a, weight).view(torch.int16), _narrow(a, weight).view(torch.int16)
    )


def test_narrow_warmup_compiles_both_launches():
    """A GEMM on the weight inside kernel_warmup, at any row count, compiles
    both binaries; no measured row count compiles afterwards."""
    a, weight = _problem(*_HC_DOWN, 8192)
    below = a[:300].contiguous()

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(below, weight)

    def run(m: int) -> None:
        mm(a[:m].contiguous(), weight)

    assert_warmup_covers(
        (gluon_mm_a16w16_narrow_gfx950, gluon_mm_a16w16_narrow_reduce_gfx950),
        warm,
        run,
        (6144, 7000, 8192),
    )
