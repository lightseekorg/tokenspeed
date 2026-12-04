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

"""gfx950 persistent wide-weight GEMM (``gluon_mm_a16w16_persistent_gfx950``)."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the persistent GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.workspace import capture_session  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.persistent import (  # noqa: E402
    gluon_mm_a16w16_persistent_gfx950,
    launch_gluon_mm_a16w16_persistent_gfx950,
)

# Qwen4-35B-A3B LM head (248320-entry vocabulary).
_LM_HEAD = (248320, 2048)
# A width that splits into uneven 16-column units and a partial column tile.
_RAGGED = (4008, 2048)
# The shortest K: four 64-deep K tiles behind three LDS stages.
_SHORT_K = (1000, 256)


def _problem(n: int, k: int, rows: int, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _persistent(a, weight, out=None):
    return launch_gluon_mm_a16w16_persistent_gfx950(a, weight, out=out)


@pytest.mark.parametrize("m", [1, 65, 128])
def test_persistent_rounds_the_exact_product_once(m: int):
    """With small integer inputs every FP32 partial sum is exact (at most
    2048 * 64 < 2**24), so the result is the BF16-rounded exact product."""
    n, k = _RAGGED
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    actual = _persistent(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", [1, 17, 64, 65, 100, 128])
@pytest.mark.parametrize("n,k", [_LM_HEAD, _RAGGED, _SHORT_K])
def test_persistent_matches_fp64_reference(n: int, k: int, m: int):
    """Both row tiles (64 and 128 rows), the LM head, a width with partial
    units and column tiles, and the shortest K."""
    a, weight = _problem(n, k, m)
    expected = a.double() @ weight.double().T
    torch.testing.assert_close(
        _persistent(a, weight).double(), expected, atol=1e-5, rtol=2**-8
    )


@pytest.mark.parametrize("n,k", [_LM_HEAD, _RAGGED])
def test_persistent_rows_do_not_depend_on_the_batch(n: int, k: int):
    """A program's K order depends only on the program (the weight shape and
    the CU count fix it), so a row's bits depend only on the row and the
    weight: not on the other rows or the row tile the count selects."""
    a, weight = _problem(n, k, 128)
    full = _persistent(a, weight).view(torch.int16)
    for m in (1, 7, 33, 64, 65, 97, 127):
        got = _persistent(a[:m].contiguous(), weight).view(torch.int16)
        assert torch.equal(got, full[:m]), f"rows differ at M={m}"
        shifted = torch.cat((a[100:107], a[: m - 7 if m > 7 else 0]))
        got = _persistent(shifted.contiguous(), weight).view(torch.int16)
        assert torch.equal(got[7:], full[: max(m - 7, 0)]), f"shifted rows at M={m}"


@pytest.mark.parametrize("m", [70, 128])
def test_persistent_writes_only_its_rows(m: int):
    a, weight = _problem(*_RAGGED, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full((m + 40, _RAGGED[0]), guard, dtype=torch.int16, device="cuda")
    buffer = buffer.view(torch.bfloat16)
    result = _persistent(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(
        buffer[:m].view(torch.int16), _persistent(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_persistent_refuses_unsupported_operands():
    a, weight = _problem(*_RAGGED, 64)
    with pytest.raises(ValueError, match="contiguous"):
        _persistent(a[::2], weight)
    unaligned = torch.empty(64 * 2048 + 1, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned activation"):
        _persistent(unaligned[1:].view(64, 2048).copy_(a), weight)
    big, _ = _problem(*_RAGGED, 129)
    with pytest.raises(ValueError, match="does not take"):
        _persistent(big, weight)
    with pytest.raises(ValueError, match="does not take"):
        _persistent(a, weight[:1001].contiguous())
    with pytest.raises(ValueError, match="does not take"):
        _persistent(a[:, :96].contiguous(), weight[:, :96].contiguous())


def test_persistent_row_count_does_not_recompile():
    """M is a runtime argument: one binary per row tile (64 and 128 rows)."""
    a, weight = _problem(*_LM_HEAD, 128)
    for m in (64, 128):
        _persistent(a[:m].contiguous(), weight)
    with assert_no_triton_compile(gluon_mm_a16w16_persistent_gfx950):
        for m in range(1, 129):
            _persistent(a[:m].contiguous(), weight)


def test_persistent_offsets_past_int32_in_large_storages():
    """The weight base advances in int64: a weight whose last programs start
    past 2**31 bytes gives the right outputs."""
    n, k = 524416, 2048  # weight bytes 2**31 + 512 KB
    rows = 65
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    tail = 4096
    weight[:-tail].zero_()
    weight[-tail:] = (
        0.02 * torch.randn((tail, k), device="cuda", generator=generator)
    ).to(torch.bfloat16)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    out = _persistent(a, weight)
    expected = a.double() @ weight[-tail:].double().T
    torch.testing.assert_close(out[:, -tail:].double(), expected, atol=1e-5, rtol=2**-8)
    assert not bool(out[:, :-tail].any())


def test_persistent_replays_in_a_captured_graph():
    a, weight = _problem(*_RAGGED, 96)
    out = torch.empty((96, _RAGGED[0]), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _persistent(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _persistent(a, weight, out=out)
    stream.synchronize()
    for _ in range(2):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.double(), a.double() @ weight.double().T, atol=1e-5, rtol=2**-8
        )
