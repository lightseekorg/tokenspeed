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

"""gfx950 register-staged dense16 GEMM (``gluon_mm_a16w16_regtile_gfx950``)."""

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
        "AMD CDNA4 is required for the register-staged GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import _select_mv, mm  # noqa: E402
from tokenspeed_kernel.ops.gemm.gluon import warm_gluon_mm_a16w16_regtile  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.workspace import capture_session  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.regtile import (  # noqa: E402
    gluon_mm_a16w16_regtile_gfx950,
    launch_gluon_mm_a16w16_regtile_gfx950,
    measured_rows_gluon_mm_a16w16_regtile_gfx950,
    supports_gluon_mm_a16w16_regtile_gfx950,
)

# Qwen4-35B-A3B TP1 GDN in_proj, attention QKV, PLE KV, GDN out_proj and
# attention o_proj, and MTP fc.
_IN_PROJ = (12352, 2048)
_QKV = (9216, 2048)
_PLE_KV = (10240, 2048)
_O_PROJ = (2048, 4096)
_MTP_FC = (2048, 2048)
_MEASURED_WEIGHTS = [_IN_PROJ, _QKV, _PLE_KV, _O_PROJ, _MTP_FC]
# Edges of the tile configs the row count selects (32, 64 and 128 rows of
# tile, and the row counts where the weight's tile changes).
_EDGE_ROWS = [1, 16, 17, 32, 33, 64, 65, 96, 97, 128, 129, 192, 193, 256]


def _problem(n: int, k: int, rows: int, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _regtile(a, weight, out=None):
    return launch_gluon_mm_a16w16_regtile_gfx950(a, weight, out=out)


@pytest.mark.parametrize("m", [17, 64, 129, 256])
@pytest.mark.parametrize("n,k", [_IN_PROJ, _O_PROJ])
def test_regtile_rounds_the_exact_product_once(n: int, k: int, m: int):
    """With small integer inputs every FP32 partial sum is exact (at most
    2048 * 64 < 2**24), so the result is the BF16-rounded exact product."""
    n, k = _IN_PROJ
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    actual = _regtile(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", _EDGE_ROWS)
@pytest.mark.parametrize(
    "n,k", [_IN_PROJ, _QKV, _PLE_KV, _O_PROJ, _MTP_FC, (1000, 512)]
)
def test_regtile_matches_fp64_reference(n: int, k: int, m: int):
    """Every tile config's edges, the Qwen4 weights and a width that is no
    whole number of column tiles."""
    a, weight = _problem(n, k, m)
    expected = a.double() @ weight.double().T
    # One rounding to BF16: at most half a step, 2**-8 relative; atol covers
    # FP32 accumulation-order noise on near-zero outputs.
    torch.testing.assert_close(
        _regtile(a, weight).double(), expected, atol=1e-5, rtol=2**-8
    )


@pytest.mark.parametrize("n,k", [_IN_PROJ, _O_PROJ])
def test_regtile_rows_do_not_depend_on_the_batch(n: int, k: int):
    """Every output accumulates its K tiles in order whatever the tile config,
    so a row's bits depend only on the row and the weight: not on the other
    rows, on the row tile it lands in, or on the row count that picks the
    tiles."""
    a, weight = _problem(n, k, 256)
    full = _regtile(a, weight).view(torch.int16)
    for m in (1, 17, 33, 50, 64, 65, 97, 129, 193, 200):
        got = _regtile(a[:m].contiguous(), weight).view(torch.int16)
        assert torch.equal(got, full[:m]), f"rows differ at M={m}"
    shifted = _regtile(torch.cat((a[100:107], a[:150])).contiguous(), weight)
    assert torch.equal(shifted.view(torch.int16)[7:], full[:150])


@pytest.mark.parametrize("m", [33, 200])
def test_regtile_writes_only_its_rows(m: int):
    a, weight = _problem(*_QKV, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full((m + 40, _QKV[0]), guard, dtype=torch.int16, device="cuda")
    buffer = buffer.view(torch.bfloat16)
    result = _regtile(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(
        buffer[:m].view(torch.int16), _regtile(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_regtile_refuses_strided_unaligned_and_ragged_tensors():
    a, weight = _problem(*_IN_PROJ, 64)
    with pytest.raises(ValueError, match="contiguous"):
        _regtile(a[::2], weight)
    unaligned = torch.empty(64 * 2048 + 1, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="aligned activation"):
        _regtile(unaligned[1:].view(64, 2048).copy_(a), weight)
    with pytest.raises(ValueError, match="N % 8"):
        _regtile(a, weight[:1001].contiguous())


@pytest.mark.parametrize("n,k", [_O_PROJ, _MTP_FC])
def test_regtile_row_count_does_not_recompile(n: int, k: int):
    """M is a runtime argument: one binary per tile config, so no row count
    compiles once the weight's measured configs have."""
    a, weight = _problem(n, k, 256)
    for m in measured_rows_gluon_mm_a16w16_regtile_gfx950(n, k, 0):
        _regtile(a[:m].contiguous(), weight)
    with assert_no_triton_compile(gluon_mm_a16w16_regtile_gfx950):
        for m in range(1, 257):
            if supports_gluon_mm_a16w16_regtile_gfx950(m, n, k):
                _regtile(a[:m].contiguous(), weight)


def test_regtile_offsets_past_int32_in_large_storages():
    """Bases advance in int64: an activation and output deep inside storages
    over 2 GB, and a weight whose last column tile starts past 2**31 bytes,
    give the right outputs."""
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
    out = _regtile(a, weight)
    expected = a.double() @ weight[-tail:].double().T
    torch.testing.assert_close(out[:, -tail:].double(), expected, atol=1e-5, rtol=2**-8)
    assert not bool(out[:, :-tail].any())


def test_regtile_replays_in_a_captured_graph():
    a, weight = _problem(*_IN_PROJ, 256)
    out = torch.empty((256, _IN_PROJ[0]), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _regtile(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _regtile(a, weight, out=out)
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
def test_mm_selects_regtile_on_its_measured_rows(n: int, k: int):
    """Selection takes the register-staged GEMM exactly on its measured rows,
    and mm returns its bits."""
    a, weight = _problem(n, k, 256)
    for m in range(1, 257):
        name = _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        ).__name__
        expected = supports_gluon_mm_a16w16_regtile_gfx950(m, n, k)
        assert (name == "gluon_mm_a16w16_regtile_gfx950") is expected, (m, name)
    for m in (17, 64, 256):
        if supports_gluon_mm_a16w16_regtile_gfx950(m, n, k):
            x = a[:m].contiguous()
            assert torch.equal(
                mm(x, weight).view(torch.int16), _regtile(x, weight).view(torch.int16)
            )


def test_regtile_warmup_compiles_every_measured_tile_config():
    """A GEMM on the weight inside kernel_warmup compiles the binaries the
    measured rows use, from any row count; nothing compiles outside warmup
    or while capturing, and no measured row count compiles afterwards."""
    a, weight = _problem(*_O_PROJ, 256)
    below = a[:4].contiguous()
    gluon_mm_a16w16_regtile_gfx950.device_caches.clear()
    warm_gluon_mm_a16w16_regtile(below, weight)
    assert not compiled_kernels(gluon_mm_a16w16_regtile_gfx950)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), kernel_warmup(enabled=True):
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            warm_gluon_mm_a16w16_regtile(below, weight)
    stream.synchronize()
    assert not compiled_kernels(gluon_mm_a16w16_regtile_gfx950)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(below, weight)

    measured = [
        m for m in range(1, 257) if supports_gluon_mm_a16w16_regtile_gfx950(m, *_O_PROJ)
    ]

    def run(m: int) -> None:
        mm(a[:m].contiguous(), weight)

    assert_warmup_covers((gluon_mm_a16w16_regtile_gfx950,), warm, run, measured)
