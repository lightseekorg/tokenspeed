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

"""gfx950 direct-to-LDS dense16 GEMM (``gluon_mm_a16w16_direct_gfx950``)."""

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
        "AMD CDNA4 is required for the direct-to-LDS GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import _select_mv, mm  # noqa: E402
from tokenspeed_kernel.ops.gemm.gluon import warm_gluon_mm_a16w16_direct  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.workspace import capture_session  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.direct import (  # noqa: E402
    _row_range,
    gluon_mm_a16w16_direct_gfx950,
    launch_gluon_mm_a16w16_direct_gfx950,
    measured_rows_gluon_mm_a16w16_direct_gfx950,
    supports_gluon_mm_a16w16_direct_gfx950,
)

# Qwen4-35B-A3B TP1 GDN in_proj, attention QKV, PLE KV, GDN out_proj and
# attention o_proj, MTP fc, QSA indexer projection, MoE router and LM head.
_IN_PROJ = (12352, 2048)
_QKV = (9216, 2048)
_PLE_KV = (10240, 2048)
_O_PROJ = (2048, 4096)
_MTP_FC = (2048, 2048)
_INDEXER = (640, 2048)
_ROUTER = (256, 2048)
_LM_HEAD = (248320, 2048)
_MEASURED_WEIGHTS = [
    _IN_PROJ,
    _QKV,
    _PLE_KV,
    _O_PROJ,
    _MTP_FC,
    _INDEXER,
    _ROUTER,
]
# The measured ranges reach 1665 rows (the indexer's); a count past them
# selects hipBLASLt.
_MAX_MEASURED_ROWS = 2048
# Edges of the measured ranges and of the tiles the row count selects (32,
# 64, 128 and 256 rows of tile; one, two and more row tiles).
_EDGE_ROWS = [
    1,
    16,
    17,
    32,
    33,
    64,
    65,
    96,
    97,
    128,
    129,
    192,
    193,
    256,
    257,
    441,
    1024,
]


def _problem(n: int, k: int, rows: int, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _direct(a, weight, out=None):
    return launch_gluon_mm_a16w16_direct_gfx950(a, weight, out=out)


@pytest.mark.parametrize("m", [17, 64, 129, 256])
@pytest.mark.parametrize("n,k", [_IN_PROJ, _O_PROJ])
def test_direct_rounds_the_exact_product_once(n: int, k: int, m: int):
    """With small integer inputs every FP32 partial sum is exact (at most
    4096 * 64 < 2**24), so the result is the BF16-rounded exact product."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    actual = _direct(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", _EDGE_ROWS)
@pytest.mark.parametrize(
    "n,k",
    [
        _IN_PROJ,
        _QKV,
        _PLE_KV,
        _O_PROJ,
        _MTP_FC,
        _INDEXER,
        _ROUTER,
        (1000, 256),
        _LM_HEAD,
    ],
)
def test_direct_matches_fp64_reference(n: int, k: int, m: int):
    """Every tile config's edges, the Qwen4 weights (the LM head's 256-wide
    tiles included), and a width that is no whole number of column tiles with
    the shortest K (four K tiles of 64 for two or three stages)."""
    a, weight = _problem(n, k, m)
    actual = _direct(a, weight)
    # The LM head's FP64 product would be 2 GB at 1024 rows: check the first
    # and the last 4096 columns, whose tiles are the program range's two ends.
    blocks = [slice(0, n)] if n < 65536 else [slice(0, 4096), slice(n - 4096, n)]
    for cols in blocks:
        expected = a.double() @ weight[cols].double().T
        # One rounding to BF16: at most half a step, 2**-8 relative; atol
        # covers FP32 accumulation-order noise on near-zero outputs.
        torch.testing.assert_close(
            actual[:, cols].double(), expected, atol=1e-5, rtol=2**-8
        )


def _measured_ranges(n: int, k: int) -> list[tuple[int, int]]:
    """The weight's measured row ranges, as (first, last) rows."""
    ranges = {}
    for m in range(1, _MAX_MEASURED_ROWS + 1):
        row_range = _row_range(m, n, k)
        if row_range is not None:
            first, last = ranges.get(row_range, (m, m))
            ranges[row_range] = (first, m)
    return sorted(ranges.values())


@pytest.mark.parametrize(
    "n,k", [_IN_PROJ, _QKV, _PLE_KV, _O_PROJ, _MTP_FC, _INDEXER, _ROUTER]
)
def test_direct_rows_do_not_depend_on_the_batch(n: int, k: int):
    """Inside one measured row range every output accumulates its 32-deep K
    steps in one order (fixed by its column and the range's K rotation)
    whatever the tile config, so a row's bits depend only on the row and the
    weight: not on the other rows, on the row tile it lands in, or on the row
    count that picks the tiles."""
    for first, last in _measured_ranges(n, k):
        a, weight = _problem(n, k, last)
        full = _direct(a, weight).view(torch.int16)
        counts = {first, last, (first + last) // 2}
        counts |= {
            m
            for m in (17, 33, 50, 64, 65, 97, 128, 129, 160, 193, 200, 257, 441, 700)
            if first <= m <= last
        }
        for m in sorted(counts):
            # The first rows of a batch of m, and the same rows shifted down
            # behind m - 7 other rows.
            got = _direct(a[:m].contiguous(), weight).view(torch.int16)
            assert torch.equal(got, full[:m]), f"rows differ at M={m}"
            if m > 7:
                shifted = torch.cat((a[100 % last : 100 % last + 7], a[: m - 7]))
                got = _direct(shifted.contiguous(), weight).view(torch.int16)
                assert torch.equal(got[7:], full[: m - 7]), f"shifted rows at M={m}"


@pytest.mark.parametrize("n,k", [_IN_PROJ, _QKV, _PLE_KV])
def test_direct_rotated_k_order_matches_the_reference(n: int, k: int):
    """The rotated ranges start each column group's K loop elsewhere: the
    product is the same to one BF16 rounding, and the bits differ from the
    plain order only through FP32 summation order."""
    first, last = _measured_ranges(n, k)[-1]
    a, weight = _problem(n, k, last)
    rotated = _direct(a, weight)
    expected = a.double() @ weight.double().T
    torch.testing.assert_close(rotated.double(), expected, atol=1e-5, rtol=2**-8)
    # The rows of a smaller batch outside the range take the plain order.
    plain = launch_gluon_mm_a16w16_direct_gfx950(
        a[: first - 1].contiguous(), weight, out=None
    )
    torch.testing.assert_close(
        plain.double(), expected[: first - 1], atol=1e-5, rtol=2**-8
    )
    assert not torch.equal(
        rotated[: first - 1].view(torch.int16), plain.view(torch.int16)
    )


@pytest.mark.parametrize("m", [33, 200])
def test_direct_writes_only_its_rows(m: int):
    a, weight = _problem(*_QKV, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full((m + 40, _QKV[0]), guard, dtype=torch.int16, device="cuda")
    buffer = buffer.view(torch.bfloat16)
    result = _direct(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(
        buffer[:m].view(torch.int16), _direct(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_direct_refuses_strided_unaligned_and_ragged_tensors():
    a, weight = _problem(*_IN_PROJ, 64)
    with pytest.raises(ValueError, match="contiguous"):
        _direct(a[::2], weight)
    unaligned = torch.empty(64 * 2048 + 1, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned activation"):
        _direct(unaligned[1:].view(64, 2048).copy_(a), weight)
    with pytest.raises(ValueError, match="N % 8"):
        _direct(a, weight[:1001].contiguous())
    with pytest.raises(ValueError, match="K >= 256"):
        _direct(a[:, :128].contiguous(), weight[:, :128].contiguous())


@pytest.mark.parametrize("n,k", [_IN_PROJ, _QKV, _O_PROJ, _INDEXER, _MTP_FC, _ROUTER])
def test_direct_row_count_does_not_recompile(n: int, k: int):
    """M is a runtime argument: one binary per tile config, so no row count
    compiles once the weight's measured configs have."""
    a, weight = _problem(n, k, _MAX_MEASURED_ROWS)
    for m in measured_rows_gluon_mm_a16w16_direct_gfx950(n, k, 0):
        _direct(a[:m].contiguous(), weight)
    with assert_no_triton_compile(gluon_mm_a16w16_direct_gfx950):
        for m in range(1, _MAX_MEASURED_ROWS + 1, 7):
            if supports_gluon_mm_a16w16_direct_gfx950(m, n, k):
                _direct(a[:m].contiguous(), weight)


def test_direct_offsets_past_int32_in_large_storages():
    """Bases advance in int64: a weight whose last column tiles start past
    2**31 bytes (twice the LM head's 1 GB) gives the right outputs."""
    n, k = 524416, 2048  # weight bytes 2**31 + 512 KB
    rows = 64
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    tail = 2048
    weight[:-tail].zero_()
    weight[-tail:] = (
        0.02 * torch.randn((tail, k), device="cuda", generator=generator)
    ).to(torch.bfloat16)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    out = _direct(a, weight)
    expected = a.double() @ weight[-tail:].double().T
    torch.testing.assert_close(out[:, -tail:].double(), expected, atol=1e-5, rtol=2**-8)
    assert not bool(out[:, :-tail].any())


def test_direct_replays_in_a_captured_graph():
    a, weight = _problem(*_IN_PROJ, 128)
    out = torch.empty((128, _IN_PROJ[0]), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _direct(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _direct(a, weight, out=out)
    stream.synchronize()
    for _ in range(2):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.double(), a.double() @ weight.double().T, atol=1e-5, rtol=2**-8
        )


@pytest.mark.parametrize("n,k", _MEASURED_WEIGHTS)
def test_mm_selects_direct_on_its_measured_rows(n: int, k: int):
    """Selection takes the direct-to-LDS GEMM exactly on its measured rows,
    and mm returns its bits."""
    measured = [
        m
        for m in range(1, _MAX_MEASURED_ROWS + 1)
        if supports_gluon_mm_a16w16_direct_gfx950(m, n, k)
    ]
    assert measured
    for m in range(1, _MAX_MEASURED_ROWS + 1):
        name = _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        ).__name__
        assert (name == "gluon_mm_a16w16_direct_gfx950") is (m in measured), (m, name)
    a, weight = _problem(n, k, measured[-1])
    # Both ends of every measured range.
    edges = {m for m in measured if m - 1 not in measured or m + 1 not in measured}
    for m in sorted(edges):
        x = a[:m].contiguous()
        assert torch.equal(
            mm(x, weight).view(torch.int16), _direct(x, weight).view(torch.int16)
        )


def test_direct_warmup_compiles_every_measured_tile_config():
    """A GEMM on the weight inside kernel_warmup compiles the binaries the
    measured rows use, from any row count; nothing compiles outside warmup
    or while capturing, and no measured row count compiles afterwards."""
    a, weight = _problem(*_QKV, 441)
    below = a[:4].contiguous()
    gluon_mm_a16w16_direct_gfx950.device_caches.clear()
    warm_gluon_mm_a16w16_direct(below, weight)
    assert not compiled_kernels(gluon_mm_a16w16_direct_gfx950)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), kernel_warmup(enabled=True):
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            warm_gluon_mm_a16w16_direct(below, weight)
    stream.synchronize()
    assert not compiled_kernels(gluon_mm_a16w16_direct_gfx950)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(below, weight)

    measured = [
        m
        for m in range(1, _MAX_MEASURED_ROWS + 1)
        if supports_gluon_mm_a16w16_direct_gfx950(m, *_QKV)
    ]

    def run(m: int) -> None:
        mm(a[:m].contiguous(), weight)

    assert_warmup_covers((gluon_mm_a16w16_direct_gfx950,), warm, run, measured)
