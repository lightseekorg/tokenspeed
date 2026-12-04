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

"""gfx950 4-wave quadrant GEMM (``gluon_mm_a16w16_quad_gfx950``)."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the quadrant GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.workspace import capture_session  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.quad import (  # noqa: E402
    gluon_mm_a16w16_quad_gfx950,
    launch_gluon_mm_a16w16_quad_gfx950,
    measured_rows_gluon_mm_a16w16_quad_gfx950,
    prefers_gluon_mm_a16w16_quad_gfx950,
)

# Qwen4-35B-A3B LM head (248320-entry vocabulary).
_LM_HEAD = (248320, 2048)
# A width with a partial last column tile and a partial right half.
_RAGGED = (4008, 2048)
# The shortest K: two unrolled pairs of 64-deep K steps.
_SHORT_K = (1000, 256)


def _problem(n: int, k: int, rows: int, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _quad(a, weight, out=None):
    return launch_gluon_mm_a16w16_quad_gfx950(a, weight, out=out)


@pytest.mark.parametrize("m", [1, 97, 128, 129, 256])
def test_quad_rounds_the_exact_product_once(m: int):
    """With small integer inputs every FP32 partial sum is exact (at most
    2048 * 64 < 2**24), so the result is the BF16-rounded exact product."""
    n, k = _RAGGED
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    actual = _quad(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", [1, 17, 73, 128, 129, 145, 200, 256])
@pytest.mark.parametrize("n,k", [_LM_HEAD, _RAGGED, _SHORT_K])
def test_quad_matches_fp64_reference(n: int, k: int, m: int):
    """Both row tiles (128 and 256 rows), partial row tiles, the LM head, a
    width with partial column tiles, and the shortest K."""
    a, weight = _problem(n, k, m)
    expected = a.double() @ weight.double().T
    torch.testing.assert_close(
        _quad(a, weight).double(), expected, atol=1e-5, rtol=2**-8
    )


@pytest.mark.parametrize("n,k", [_LM_HEAD, _RAGGED])
def test_quad_rows_do_not_depend_on_the_batch(n: int, k: int):
    """Every output accumulates the same K order in the same MFMA chain in
    both row tiles, and rows past M are zeros that never mix into a valid
    row: a row's bits depend only on the row and the weight."""
    a, weight = _problem(n, k, 256)
    full = _quad(a, weight).view(torch.int16)
    for m in (1, 7, 73, 128, 129, 145, 255):
        got = _quad(a[:m].contiguous(), weight).view(torch.int16)
        assert torch.equal(got, full[:m]), f"rows differ at M={m}"
        shifted = torch.cat((a[200:207], a[: m - 7 if m > 7 else 0]))
        got = _quad(shifted.contiguous(), weight).view(torch.int16)
        assert torch.equal(got[7:], full[: max(m - 7, 0)]), f"shifted rows at M={m}"


@pytest.mark.parametrize("m", [70, 200])
def test_quad_writes_only_its_rows(m: int):
    a, weight = _problem(*_RAGGED, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full((m + 40, _RAGGED[0]), guard, dtype=torch.int16, device="cuda")
    buffer = buffer.view(torch.bfloat16)
    result = _quad(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(buffer[:m].view(torch.int16), _quad(a, weight).view(torch.int16))
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_quad_refuses_unsupported_operands():
    a, weight = _problem(*_RAGGED, 64)
    with pytest.raises(ValueError, match="contiguous"):
        _quad(a[::2], weight)
    unaligned = torch.empty(64 * 2048 + 1, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned activation"):
        _quad(unaligned[1:].view(64, 2048).copy_(a), weight)
    with pytest.raises(ValueError, match="does not take"):
        _quad(a, weight[:1001].contiguous())
    with pytest.raises(ValueError, match="does not take"):
        _quad(a[:, :192].contiguous(), weight[:, :192].contiguous())


def test_quad_row_count_does_not_recompile():
    """M is a runtime argument: one binary per row tile (128 and 256 rows)."""
    a, weight = _problem(*_LM_HEAD, 256)
    for m in (128, 256):
        _quad(a[:m].contiguous(), weight)
    with assert_no_triton_compile(gluon_mm_a16w16_quad_gfx950):
        for m in range(1, 257, 3):
            _quad(a[:m].contiguous(), weight)


def test_quad_offsets_past_int32_in_large_weights():
    """The weight tile base advances in int64: tiles starting past 2**31
    bytes of the weight give the right outputs."""
    n, k = 524416, 2048  # weight bytes 2**31 + 512 KB
    rows = 145
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    tail = 4096
    weight[:-tail].zero_()
    weight[-tail:] = (
        0.02 * torch.randn((tail, k), device="cuda", generator=generator)
    ).to(torch.bfloat16)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    out = _quad(a, weight)
    expected = a.double() @ weight[-tail:].double().T
    torch.testing.assert_close(out[:, -tail:].double(), expected, atol=1e-5, rtol=2**-8)
    assert not bool(out[:, :-tail].any())


def test_quad_offsets_past_int32_in_large_outputs():
    """The output row base is int64: rows starting past 2**31 bytes of the
    output land in place."""
    n, k, rows = 4194560, 256, 256  # output bytes 2**31 + 128 KB
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.zeros((n, k), dtype=torch.bfloat16, device="cuda")
    weight[-512:] = (
        0.02 * torch.randn((512, k), device="cuda", generator=generator)
    ).to(torch.bfloat16)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    out = _quad(a, weight)
    expected = a[-8:].double() @ weight[-512:].double().T
    torch.testing.assert_close(
        out[-8:, -512:].double(), expected, atol=1e-5, rtol=2**-8
    )
    assert not bool(out[-8:, :-512].any())


def test_quad_replays_in_a_captured_graph():
    a, weight = _problem(*_RAGGED, 160)
    out = torch.empty((160, _RAGGED[0]), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _quad(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _quad(a, weight, out=out)
    stream.synchronize()
    for _ in range(2):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.double(), a.double() @ weight.double().T, atol=1e-5, rtol=2**-8
        )


def test_quad_preferred_rows_follow_the_rule():
    """The LM head in one row tile more than 9/16 full; the measured
    projections where 128 x 256 or 256 x 128 tiles keep at least 3/4 of 256
    CUs busy in one round with every row tile more than 2/3 full."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the expected rows assume 256 CUs")

    def preferred(n, k, top=2048):
        return [
            m for m in range(1, top + 1) if prefers_gluon_mm_a16w16_quad_gfx950(m, n, k)
        ]

    assert preferred(*_LM_HEAD, 256) == list(range(73, 129)) + list(range(145, 257))
    assert preferred(12352, 2048) == list(range(342, 641))
    assert preferred(9216, 2048) == list(range(513, 897))
    assert preferred(10240, 2048) == list(range(513, 769))
    for other in ((248320, 2560), (2048, 4096), (2048, 2048), (640, 2048)):
        assert not preferred(*other, 1024)
    assert measured_rows_gluon_mm_a16w16_quad_gfx950(*_LM_HEAD, 0) == (73, 145)
    assert len(measured_rows_gluon_mm_a16w16_quad_gfx950(9216, 2048, 0)) == 2


@pytest.mark.parametrize("m", [342, 400, 513, 640, 700, 896])
@pytest.mark.parametrize("n,k", [(12352, 2048), (9216, 2048)])
def test_quad_round_tiles_match_fp64_reference(n: int, k: int, m: int):
    """The one-round regime's 256 x 128 and 128 x 256 tiles, several row
    tiles, partial last row tiles."""
    a, weight = _problem(n, k, m)
    expected = a.double() @ weight.double().T
    torch.testing.assert_close(
        _quad(a, weight).double(), expected, atol=1e-5, rtol=2**-8
    )


def test_quad_round_rows_do_not_depend_on_the_batch():
    """The same K order and MFMA chain in every tile: rows keep their bits
    across the 256 x 128 (342-384 rows of in_proj) and 128 x 256 tiles and
    the LM-head-style tile a direct call takes."""
    a, weight = _problem(12352, 2048, 640)
    full = _quad(a, weight).view(torch.int16)
    for m in (1, 200, 342, 384, 385, 600):
        got = _quad(a[:m].contiguous(), weight).view(torch.int16)
        assert torch.equal(got, full[:m]), f"rows differ at M={m}"
