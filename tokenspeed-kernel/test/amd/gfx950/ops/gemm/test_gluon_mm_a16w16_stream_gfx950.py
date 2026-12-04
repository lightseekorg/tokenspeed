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

"""gfx950 weight-streaming dense16 GEMM (``gluon_mm_a16w16_stream_gfx950``)."""

from __future__ import annotations

import pytest
import torch
from utils import (
    assert_no_triton_compile,
    assert_warmup_covers,
    compiled_kernels,
    is_cdna4,
)

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the weight-streaming GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import _select_mv, mm  # noqa: E402
from tokenspeed_kernel.ops.gemm.gluon import warm_gluon_mm_a16w16_stream  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.workspace import capture_session  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.stream import (  # noqa: E402
    gluon_mm_a16w16_stream_gfx950,
    launch_gluon_mm_a16w16_stream_gfx950,
    prefers_gluon_mm_a16w16_stream_gfx950,
    supports_gluon_mm_a16w16_stream_gfx950,
)

# Qwen4-35B-A3B LM head (a weight too big for the last-level cache: 4 waves a
# program, row tiles of 16 to 64 rows), GDN out_proj / attention o_proj and MTP
# fc (cached weights: 8 waves, 16-row tiles that share the CUs).
_LM_HEAD = (248320, 2048)
_O_PROJ = (2048, 4096)
_MTP_FC = (2048, 2048)
# QSA indexer projection (a 2.6 MB weight).
_INDEXER = (640, 2048)
# MTP draft layer's shared expert (BF16 checkpoint): gate|up and down.
_SHARED_GATE_UP = (1024, 2048)
_SHARED_DOWN = (2048, 512)
# Edges of the 16-row tile and of the row-tile counts (1, 2, 4, 8) a cached
# weight's binaries serve, and a second row tile.
_EDGE_ROWS = [1, 2, 15, 16, 17, 32, 33, 63, 64, 65, 100]


def _problem(n: int, k: int, rows: int, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _stream(a, weight, out=None):
    return launch_gluon_mm_a16w16_stream_gfx950(a, weight, out=out)


@pytest.mark.parametrize("m", [1, 16, 33, 64])
def test_stream_rounds_the_exact_product_once(m: int):
    """Small integer inputs keep every FP32 partial sum exact, so the result is
    the BF16-rounded exact product."""
    n, k = 4096, 2048
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    actual = _stream(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", _EDGE_ROWS)
@pytest.mark.parametrize(
    "n,k",
    # A width of whole slabs, one ending in half a slab, few slabs per CU,
    # K = 1024 (one K iteration of 8 waves) and K = 512 (64-wide K slices); and
    # a weight past the cache size with K = 768 (4 waves of 64-wide slices).
    [
        (4096, 2048),
        (4104, 2048),
        (1000, 2048),
        _INDEXER,
        _SHARED_GATE_UP,
        _SHARED_DOWN,
        (2048, 1024),
        (1000, 512),
        (49152, 768),
    ],
)
def test_stream_matches_fp64_reference(n: int, k: int, m: int):
    a, weight = _problem(n, k, m)
    expected = a.double() @ weight.double().T
    # One rounding to BF16: at most half a step, 2**-8 relative; atol covers
    # FP32 accumulation-order noise on near-zero outputs.
    torch.testing.assert_close(
        _stream(a, weight).double(), expected, atol=1e-5, rtol=2**-8
    )


@pytest.mark.parametrize("m", [5, 8, 27, 32, 64])
def test_stream_matches_fp64_reference_on_the_lm_head(m: int):
    a, weight = _problem(*_LM_HEAD, m)
    actual = _stream(a, weight)
    # Spot-check column blocks across the slab ranges of different programs.
    for start in (0, 61 * 16 - 8, 124160, _LM_HEAD[0] - 1000):
        cols = slice(start, start + 1000)
        expected = a.double() @ weight[cols].double().T
        torch.testing.assert_close(
            actual[:, cols].double(), expected, atol=1e-5, rtol=2**-8
        )


def test_stream_rows_do_not_depend_on_the_batch():
    """Every row tile runs the same per-output MFMA chain: a row's bits depend
    only on the row and the weight, at any M and in any row tile."""
    a, weight = _problem(4096, 2048, 100)

    def run(rows: torch.Tensor) -> torch.Tensor:
        return _stream(rows.contiguous(), weight).view(torch.int16)

    full = run(a)
    for m in (1, 7, 16, 17, 40, 64, 65):
        assert torch.equal(run(a[:m]), full[:m]), f"rows differ at M={m}"
    shifted = run(torch.cat((a[90:97], a[:20])))
    assert torch.equal(shifted[7:], full[:20])


@pytest.mark.parametrize("m", [5, 40])
def test_stream_writes_only_its_rows(m: int):
    a, weight = _problem(4104, 2048, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full((m + 20, 4104), guard, dtype=torch.int16, device="cuda")
    buffer = buffer.view(torch.bfloat16)
    result = _stream(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(
        buffer[:m].view(torch.int16), _stream(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_stream_refuses_strided_unaligned_and_unsupported_tensors():
    a, weight = _problem(4096, 2048, 8)
    with pytest.raises(ValueError, match="contiguous"):
        _stream(a[::2], weight)
    unaligned = torch.empty(8 * 2048 + 1, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned activation"):
        _stream(unaligned[1:].view(8, 2048).copy_(a), weight)
    with pytest.raises(ValueError, match="does not take"):
        _stream(a[:, :1000].contiguous(), weight[:, :1000].contiguous())
    assert not supports_gluon_mm_a16w16_stream_gfx950(8, 4100, 2048)


def test_stream_row_count_does_not_recompile():
    """M is a runtime argument: one binary per row-tile count (1, 2, 4 and 8
    of 16 rows) of a cached weight."""
    a, weight = _problem(4096, 2048, 100)
    for m in (16, 32, 64, 100):
        _stream(a[:m].contiguous(), weight)
    with assert_no_triton_compile(gluon_mm_a16w16_stream_gfx950):
        for m in (1, 2, 9, 15, 17, 24, 31, 33, 50, 63, 65, 77, 99):
            _stream(a[:m].contiguous(), weight)


def test_stream_row_count_does_not_recompile_on_the_lm_head():
    """One binary per row tile (16, 32, 64 rows) of a weight too big for the
    cache."""
    a, weight = _problem(*_LM_HEAD, 64)
    for m in (16, 32, 64):
        _stream(a[:m].contiguous(), weight)
    with assert_no_triton_compile(gluon_mm_a16w16_stream_gfx950):
        for m in (1, 2, 9, 15, 17, 24, 31, 33, 50, 63):
            _stream(a[:m].contiguous(), weight)


def test_stream_offsets_past_int32_in_a_large_weight():
    """Slab bases advance in int64: in a weight past 2**31 bytes the last
    slabs, owned by the last programs, start past an int32 byte offset."""
    n, k = 524416, 2048  # 2**31 + 512 KB of weight
    tail = 2048
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    weight[:-tail].zero_()
    weight[-tail:] = (
        0.02 * torch.randn((tail, k), device="cuda", generator=generator)
    ).to(torch.bfloat16)
    a = torch.randn((8, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    out = _stream(a, weight)
    expected = a.double() @ weight[-tail:].double().T
    torch.testing.assert_close(out[:, -tail:].double(), expected, atol=1e-5, rtol=2**-8)
    assert not bool(out[:, :-tail].any())


def test_stream_replays_in_a_captured_graph():
    a, weight = _problem(4096, 2048, 32)
    out = torch.empty((32, 4096), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _stream(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _stream(a, weight, out=out)
    stream.synchronize()
    for _ in range(2):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.double(), a.double() @ weight.double().T, atol=1e-5, rtol=2**-8
        )


@pytest.mark.parametrize(
    "n,k", [_LM_HEAD, _O_PROJ, _MTP_FC, _INDEXER, _SHARED_GATE_UP, _SHARED_DOWN]
)
def test_mm_selects_stream_on_its_measured_rows(n: int, k: int):
    """Selection takes the weight-streaming GEMM exactly on a weight's
    measured rows, and mm returns its bits."""
    measured = [
        m for m in range(1, 257) if prefers_gluon_mm_a16w16_stream_gfx950(m, n, k)
    ]
    assert measured
    for m in range(1, 257):
        name = _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        ).__name__
        assert (name == "gluon_mm_a16w16_stream_gfx950") is (m in measured), (m, name)
    a, weight = _problem(n, k, measured[-1])
    for m in (measured[0], measured[-1]):
        x = a[:m].contiguous()
        assert torch.equal(
            mm(x, weight).view(torch.int16), _stream(x, weight).view(torch.int16)
        )


@pytest.mark.parametrize(
    "n,k", [_LM_HEAD, _O_PROJ, _INDEXER, _SHARED_GATE_UP, _SHARED_DOWN]
)
def test_stream_warmup_compiles_every_measured_binary(n: int, k: int):
    """A GEMM on a measured weight inside kernel_warmup compiles the binaries
    its measured rows use, from any row count; nothing compiles outside
    warmup or while capturing, and no measured row count compiles after."""
    measured = [
        m for m in range(1, 257) if prefers_gluon_mm_a16w16_stream_gfx950(m, n, k)
    ]
    a, weight = _problem(n, k, max(measured))
    other = a[:1].contiguous()
    gluon_mm_a16w16_stream_gfx950.device_caches.clear()
    warm_gluon_mm_a16w16_stream(other, weight)
    assert not compiled_kernels(gluon_mm_a16w16_stream_gfx950)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), kernel_warmup(enabled=True):
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            warm_gluon_mm_a16w16_stream(other, weight)
    stream.synchronize()
    assert not compiled_kernels(gluon_mm_a16w16_stream_gfx950)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(other, weight)

    def run(m: int) -> None:
        mm(a[:m].contiguous(), weight)

    assert_warmup_covers((gluon_mm_a16w16_stream_gfx950,), warm, run, measured)
