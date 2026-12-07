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

"""gfx950 dense16 GEMMs: direct, regtile, quad, narrow and stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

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
        "AMD CDNA4 is required for the dense16 GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _mm_selected_kernel_name,
    _select_mv,
    mm,
)
from tokenspeed_kernel.ops.gemm.gluon import (  # noqa: E402
    warm_gluon_mm_a16w16_direct,
    warm_gluon_mm_a16w16_regtile,
    warm_gluon_mm_a16w16_stream,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.workspace import capture_session  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import (  # noqa: E402
    direct,
    narrow,
    quad,
    regtile,
    stream,
)

# Qwen4-35B-A3B TP1 weights: GDN in_proj, attention QKV, PLE KV, GDN out_proj
# / attention o_proj, MTP fc, QSA indexer projection, MoE router, LM head.
_IN_PROJ = (12352, 2048)
_QKV = (9216, 2048)
_PLE_KV = (10240, 2048)
_O_PROJ = (2048, 4096)
_MTP_FC = (2048, 2048)
_INDEXER = (640, 2048)
_ROUTER = (256, 2048)
_LM_HEAD = (248320, 2048)
_SHARED_GATE_UP = (1024, 2048)
# Hyper-connection down|inject projection (256 + 4 rows padded to 264).
_HC_DOWN = (264, 8192)
_RAGGED = (4008, 2048)
_STREAM_W = (4096, 2048)
# The direct kernel's measured ranges reach 1665 rows; a count past them
# selects hipBLASLt.
_DIRECT_MAX_ROWS = 2048


def _launcher(launch):
    return lambda a, weight, out=None: launch(a, weight, out=out)


@dataclass(frozen=True)
class Gemm:
    """One kernel under test and the shapes that reach each of its paths."""

    launch: Callable
    jits: tuple
    # (n, k) and row counts of the exact-product test.
    exact: tuple[int, int]
    exact_rows: tuple[int, ...]
    # (n, k, rows) of the FP64 reference test.
    fp64: tuple[tuple[int, int, int], ...]
    # (n, k, rows of the full batch, row counts of the prefixes).
    batch: tuple[tuple[int, int, int, tuple[int, ...]], ...]
    # (n, k, rows) of the writes-only-its-rows and graph-replay tests.
    write: tuple[int, int, int]
    graph: tuple[int, int, int]
    # (n, k, rows past the first of which no compile happens, warm rows).
    recompile: tuple[tuple[int, int, Callable, Callable], ...]
    # Operand rejections: (error regex, transform of (a, weight)).
    refuse: tuple[tuple[str, Callable], ...]
    # Optional (rows, tail) of the beyond-int32 weight test.
    int32_tail: tuple[int, int] | None = None
    supports: Callable | None = None


def _supported_rows(spec_supports, top, step):
    return lambda n, k: [m for m in range(1, top + 1, step) if spec_supports(m, n, k)]


def _fixed(*rows):
    return lambda n, k: list(rows)


def _cat_rows(a, w):
    return a, torch.cat((w, w[:40]))


_COMMON_REFUSALS = (
    ("contiguous", lambda a, w: (a[::2], w)),
    (
        "aligned activation",
        lambda a, w: (
            torch.empty(a.numel() + 1, dtype=a.dtype, device="cuda")[1:]
            .view_as(a)
            .copy_(a),
            w,
        ),
    ),
)

_GEMMS = {
    "direct": Gemm(
        launch=_launcher(direct.launch_gluon_mm_a16w16_direct_gfx950),
        jits=(direct.gluon_mm_a16w16_direct_gfx950,),
        exact=_IN_PROJ,
        exact_rows=(17, 129, 256),
        # Row-tile edges (32, 64, 128, 256 rows), the Qwen4 weights (the LM
        # head's 256-wide tiles included) and a width that is no whole number
        # of column tiles with the shortest K.
        fp64=tuple(
            (n, k, m)
            for n, k in (_IN_PROJ, _O_PROJ, _INDEXER, (1000, 256), _LM_HEAD)
            for m in (1, 33, 129, 257, 441)
        ),
        batch=(),  # direct has its own per-range test below
        write=(*_QKV, 200),
        graph=(*_IN_PROJ, 128),
        recompile=tuple(
            (
                n,
                k,
                lambda n, k: direct.measured_rows_gluon_mm_a16w16_direct_gfx950(
                    n, k, 0
                ),
                _supported_rows(
                    direct.supports_gluon_mm_a16w16_direct_gfx950, _DIRECT_MAX_ROWS, 23
                ),
            )
            for n, k in (_IN_PROJ, _O_PROJ)
        ),
        refuse=(
            *_COMMON_REFUSALS,
            ("N % 8", lambda a, w: (a, w[:1001].contiguous())),
            (
                "K >= 256",
                lambda a, w: (a[:, :128].contiguous(), w[:, :128].contiguous()),
            ),
        ),
        int32_tail=(64, 2048),
    ),
    "regtile": Gemm(
        launch=_launcher(regtile.launch_gluon_mm_a16w16_regtile_gfx950),
        jits=(regtile.gluon_mm_a16w16_regtile_gfx950,),
        exact=_IN_PROJ,
        exact_rows=(17, 129, 256),
        fp64=tuple(
            (n, k, m)
            for n, k in (_IN_PROJ, _O_PROJ, _MTP_FC, (1000, 512))
            for m in (1, 33, 65, 129, 256)
        ),
        batch=((*_IN_PROJ, 256, (1, 17, 65, 129, 200)),),
        write=(*_QKV, 33),
        graph=(*_IN_PROJ, 256),
        recompile=(
            (
                *_O_PROJ,
                lambda n, k: regtile.measured_rows_gluon_mm_a16w16_regtile_gfx950(
                    n, k, 0
                ),
                _supported_rows(
                    regtile.supports_gluon_mm_a16w16_regtile_gfx950, 256, 3
                ),
            ),
        ),
        refuse=(*_COMMON_REFUSALS, ("N % 8", lambda a, w: (a, w[:1001].contiguous()))),
        int32_tail=(64, 2048),
    ),
    "quad": Gemm(
        launch=_launcher(quad.launch_gluon_mm_a16w16_quad_gfx950),
        jits=(quad.gluon_mm_a16w16_quad_gfx950,),
        exact=_RAGGED,
        exact_rows=(1, 129, 256),
        # Both row tiles (128 and 256 rows), partial row tiles, the LM head,
        # partial column tiles and the shortest K, then the one-round regime's
        # 256 x 128 and 128 x 256 tiles.
        fp64=(
            *(
                (n, k, m)
                for n, k in (_LM_HEAD, _RAGGED, (1000, 256))
                for m in (1, 73, 129, 200)
            ),
            *((n, k, m) for n, k in (_IN_PROJ, _QKV) for m in (342, 513, 700)),
        ),
        batch=(
            (*_LM_HEAD, 256, (1, 7, 73, 129, 255)),
            (*_RAGGED, 256, (1, 73, 145, 255)),
            (*_IN_PROJ, 640, (1, 200, 342, 385, 600)),
        ),
        write=(*_RAGGED, 200),
        graph=(*_RAGGED, 160),
        recompile=(
            (
                *_LM_HEAD,
                _fixed(128, 256),
                lambda n, k: list(range(1, 257, 3)),
            ),
        ),
        refuse=(
            *_COMMON_REFUSALS,
            ("does not take", lambda a, w: (a, w[:1001].contiguous())),
            (
                "does not take",
                lambda a, w: (a[:, :192].contiguous(), w[:, :192].contiguous()),
            ),
        ),
        int32_tail=(145, 4096),
    ),
    "narrow": Gemm(
        launch=_launcher(narrow.launch_gluon_mm_a16w16_narrow_gfx950),
        jits=(
            narrow.gluon_mm_a16w16_narrow_gfx950,
            narrow.gluon_mm_a16w16_narrow_reduce_gfx950,
        ),
        exact=_HC_DOWN,
        exact_rows=(1, 129, 6144),
        # The final mixer (256 rows), a 32 + tail width at the shortest K
        # (two chunks).
        fp64=tuple(
            (n, k, m)
            for n, k in (_HC_DOWN, (256, 8192), (40, 4096))
            for m in (1, 129, 6144, 8192)
        ),
        batch=((*_HC_DOWN, 8192, (1, 300, 6144, 7001)),),
        write=(*_HC_DOWN, 6200),
        graph=(*_HC_DOWN, 6144),
        recompile=((*_HC_DOWN, _fixed(6144), _fixed(1, 257, 3000, 6144, 8192)),),
        refuse=(
            *_COMMON_REFUSALS,
            ("does not take", _cat_rows),
            (
                "does not take",
                lambda a, w: (a[:, :2048].contiguous(), w[:, :2048].contiguous()),
            ),
        ),
    ),
    "stream": Gemm(
        launch=_launcher(stream.launch_gluon_mm_a16w16_stream_gfx950),
        jits=(stream.gluon_mm_a16w16_stream_gfx950,),
        exact=_STREAM_W,
        exact_rows=(1, 33, 64),
        # Whole slabs, half a slab, few slabs per CU, K = 1024 (one K
        # iteration of 8 waves), K = 512 (64-wide slices), and a weight past
        # the cache size with K = 768 (4 waves of 64-wide slices).
        fp64=tuple(
            (n, k, m)
            for n, k in (
                _STREAM_W,
                (4104, 2048),
                _INDEXER,
                (2048, 1024),
                (1000, 512),
                (49152, 768),
            )
            for m in (1, 16, 17, 65, 100)
        ),
        batch=((*_STREAM_W, 100, (1, 17, 40, 65)),),
        write=(4104, 2048, 40),
        graph=(*_STREAM_W, 32),
        # One binary per row-tile count (1, 2, 4, 8 of 16 rows) of a cached
        # weight, and per row tile (16, 32, 64) of a weight too big for the
        # cache.
        recompile=(
            (
                *_STREAM_W,
                _fixed(16, 32, 64, 100),
                _fixed(1, 2, 9, 15, 17, 24, 31, 33, 50, 63, 65, 77, 99),
            ),
            (
                *_LM_HEAD,
                _fixed(16, 32, 64),
                _fixed(1, 2, 9, 15, 17, 24, 31, 33, 50, 63),
            ),
        ),
        refuse=(
            *_COMMON_REFUSALS,
            (
                "does not take",
                lambda a, w: (a[:, :1000].contiguous(), w[:, :1000].contiguous()),
            ),
        ),
        int32_tail=(8, 2048),
    ),
}
_NAMES = list(_GEMMS)


def _problem(n: int, k: int, rows: int, seed: int = 0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.int16)


def _close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # One rounding to BF16: at most half a step, 2**-8 relative; atol covers
    # FP32 accumulation-order noise on near-zero outputs.
    torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=2**-8)


def _cases(field: str):
    cases = []
    for name, spec in _GEMMS.items():
        value = getattr(spec, field)
        if not value:
            continue
        for case in value if value and isinstance(value[0], tuple) else [value]:
            cases.append(
                pytest.param(name, *case, id=f"{name}-{'-'.join(map(str, case))}")
            )
    return cases


@pytest.mark.parametrize(
    "name,m",
    [(name, m) for name, spec in _GEMMS.items() for m in spec.exact_rows],
)
def test_rounds_the_exact_product_once(name: str, m: int):
    """With small integer inputs every FP32 partial sum is exact, so the
    result is the BF16-rounded exact product."""
    n, k = _GEMMS[name].exact
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    actual = _GEMMS[name].launch(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(_bits(actual), _bits(expected))


@pytest.mark.parametrize("name,n,k,m", _cases("fp64"))
def test_matches_fp64_reference(name: str, n: int, k: int, m: int):
    a, weight = _problem(n, k, m)
    actual = _GEMMS[name].launch(a, weight)
    # The LM head's FP64 product would be 2 GB: check the first and the last
    # 4096 columns, whose tiles are the program range's two ends.
    blocks = [slice(0, n)] if n < 65536 else [slice(0, 4096), slice(n - 4096, n)]
    for cols in blocks:
        _close(actual[:, cols], a.double() @ weight[cols].double().T)


@pytest.mark.parametrize("k", [128, 320, 576])
@pytest.mark.parametrize("n,m", [(2048, 33), (2048, 128), (12352, 256)])
def test_regtile_alternates_lds_buffers_at_any_k_tile_count(k: int, n: int, m: int):
    """K tile t is staged in LDS buffer t % 2 whatever the tile count and
    prefetch depth: two K tiles (K = 128), an odd count with a prefetch
    depth of 1 (K = 320: 5 tiles) and of 3 (K = 576: 9 tiles on the 32 x 32
    tile)."""
    launch = _GEMMS["regtile"].launch
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    exact = (a.double() @ weight.double().T).to(torch.bfloat16)
    actual = launch(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    assert torch.equal(_bits(actual), _bits(exact))
    a, weight = _problem(n, k, m)
    _close(launch(a, weight), a.double() @ weight.double().T)


@pytest.mark.parametrize("m", [5, 64])
def test_stream_matches_fp64_reference_on_the_lm_head(m: int):
    """Column blocks across the slab ranges of different programs."""
    a, weight = _problem(*_LM_HEAD, m)
    actual = _GEMMS["stream"].launch(a, weight)
    for start in (0, 61 * 16 - 8, 124160, _LM_HEAD[0] - 1000):
        cols = slice(start, start + 1000)
        _close(actual[:, cols], a.double() @ weight[cols].double().T)


# (N, K, M) -> whether the stream GEMM loads the activation in
# row-contiguous lanes: a cached weight from two K iterations (K >= 2048), a
# weight past the cache size from 32-row tiles.
_STREAM_A_ROW_LOADS = [
    (*_O_PROJ, 17, True),
    (*_O_PROJ, 32, True),
    (*_INDEXER, 64, True),
    (*_STREAM_W, 100, True),
    (2048, 1024, 32, False),
    (1000, 512, 17, False),
    (*_LM_HEAD, 5, False),
    (*_LM_HEAD, 16, False),
    (*_LM_HEAD, 17, True),
    (*_LM_HEAD, 64, True),
    (49152, 768, 16, False),
    (49152, 768, 40, True),
]


@pytest.mark.parametrize("n,k,m,row_loads", _STREAM_A_ROW_LOADS)
def test_stream_activation_load_order_follows_the_launch_shape(n, k, m, row_loads):
    options = stream._options(m, n, k, torch.cuda.current_device())
    assert options["A_ROW_LOADS"] is row_loads


@pytest.mark.parametrize(
    "n,k,m",
    [(*_O_PROJ, 32), (2048, 1024, 20), (49152, 768, 16), (49152, 768, 40)],
)
def test_stream_activation_load_orders_give_the_same_bits(n: int, k: int, m: int):
    """Both load orders put the same values in the same operand registers."""
    a, weight = _problem(n, k, m)
    options = stream._options(m, n, k, a.device.index)
    grid = (options["NUM_PROGRAMS"] * -(-m // options["BLOCK_M"]),)
    outs = []
    for row_loads in (False, True):
        out = torch.full((m, n), float("nan"), dtype=a.dtype, device=a.device)
        stream.gluon_mm_a16w16_stream_gfx950[grid](
            a, weight, out, m, **{**options, "A_ROW_LOADS": row_loads}
        )
        outs.append(_bits(out))
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(outs[0], _bits(_GEMMS["stream"].launch(a, weight)))


@pytest.mark.parametrize("name,n,k,full_rows,counts", _cases("batch"))
def test_rows_do_not_depend_on_the_batch(name, n, k, full_rows, counts):
    """Every output accumulates the same K order in the same chain whatever the
    tile config, so a row's bits depend only on the row and the weight."""
    launch = _GEMMS[name].launch
    a, weight = _problem(n, k, full_rows)
    full = _bits(launch(a, weight))
    for m in counts:
        got = _bits(launch(a[:m].contiguous(), weight))
        assert torch.equal(got, full[:m]), f"rows differ at M={m}"
    # The same rows shifted down behind seven other rows.
    m = counts[-1]
    shifted = torch.cat((a[-7:], a[: m - 7]))
    got = _bits(launch(shifted.contiguous(), weight))
    assert torch.equal(got[7:], full[: m - 7]), "shifted rows"


def _measured_ranges(n: int, k: int) -> list[tuple[int, int]]:
    """The weight's measured row ranges of the direct kernel, as (first,
    last) rows."""
    ranges = {}
    for m in range(1, _DIRECT_MAX_ROWS + 1):
        row_range = direct._row_range(m, n, k)
        if row_range is not None:
            first, _ = ranges.get(row_range, (m, m))
            ranges[row_range] = (first, m)
    return sorted(ranges.values())


@pytest.mark.parametrize("n,k", [_IN_PROJ, _QKV, _O_PROJ, _INDEXER])
def test_direct_rows_do_not_depend_on_the_batch(n: int, k: int):
    """Inside one measured row range every output accumulates its K steps in
    one order whatever the tile config."""
    launch = _GEMMS["direct"].launch
    for first, last in _measured_ranges(n, k):
        a, weight = _problem(n, k, last)
        full = _bits(launch(a, weight))
        counts = {first, last, (first + last) // 2}
        counts |= {m for m in (33, 129, 257, 441) if first <= m <= last}
        for m in sorted(counts):
            got = _bits(launch(a[:m].contiguous(), weight))
            assert torch.equal(got, full[:m]), f"rows differ at M={m}"
        if last > 7:
            shifted = torch.cat((a[-7:], a[: last - 7]))
            got = _bits(launch(shifted.contiguous(), weight))
            assert torch.equal(got[7:], full[: last - 7]), "shifted rows"


@pytest.mark.parametrize("n,k", [_IN_PROJ, _QKV, _PLE_KV])
def test_direct_rotated_k_order_matches_the_reference(n: int, k: int):
    """The rotated ranges start each column group's K loop elsewhere: the
    product is the same to one BF16 rounding, and the bits differ from the
    plain order only through FP32 summation order."""
    launch = _GEMMS["direct"].launch
    first, last = _measured_ranges(n, k)[-1]
    a, weight = _problem(n, k, last)
    rotated = launch(a, weight)
    expected = a.double() @ weight.double().T
    _close(rotated, expected)
    plain = launch(a[: first - 1].contiguous(), weight)
    _close(plain, expected[: first - 1])
    assert not torch.equal(_bits(rotated[: first - 1]), _bits(plain))


@pytest.mark.parametrize("name,n,k,m", _cases("write"))
def test_writes_only_its_rows(name: str, n: int, k: int, m: int):
    launch = _GEMMS[name].launch
    a, weight = _problem(n, k, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full((m + 40, n), guard, dtype=torch.int16, device="cuda")
    buffer = buffer.view(torch.bfloat16)
    result = launch(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(_bits(buffer[:m]), _bits(launch(a, weight)))
    assert bool((_bits(buffer[m:]) == guard).all())


@pytest.mark.parametrize("name", _NAMES)
def test_refuses_unsupported_operands(name: str):
    spec = _GEMMS[name]
    rows, (n, k) = 64, spec.exact
    a, weight = _problem(n, k, rows)
    for match, transform in spec.refuse:
        with pytest.raises(ValueError, match=match):
            spec.launch(*transform(a, weight))


@pytest.mark.parametrize(
    "name,n,k,warm,probe",
    [
        pytest.param(name, n, k, warm, probe, id=f"{name}-{n}x{k}")
        for name, spec in _GEMMS.items()
        for n, k, warm, probe in spec.recompile
    ],
)
def test_row_count_does_not_recompile(name, n, k, warm, probe):
    """M is a runtime argument: one binary per tile config, so no row count
    compiles once the weight's tile configs have."""
    spec = _GEMMS[name]
    probe_rows, warm_rows = list(probe(n, k)), list(warm(n, k))
    a, weight = _problem(n, k, max(probe_rows + warm_rows))
    for m in warm_rows:
        spec.launch(a[:m].contiguous(), weight)
    with assert_no_triton_compile(*spec.jits):
        for m in probe_rows:
            spec.launch(a[:m].contiguous(), weight)


def _weight_with_tail(n: int, k: int, tail: int, generator):
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    weight[:-tail].zero_()
    weight[-tail:] = (
        0.02 * torch.randn((tail, k), device="cuda", generator=generator)
    ).to(torch.bfloat16)
    return weight


@pytest.mark.parametrize(
    "name", [name for name, spec in _GEMMS.items() if spec.int32_tail]
)
def test_offsets_past_int32_in_large_weights(name: str):
    """Bases advance in int64: a weight whose last column tiles start past
    2**31 bytes gives the right outputs."""
    rows, tail = _GEMMS[name].int32_tail
    n, k = 524416, 2048  # weight bytes 2**31 + 512 KB
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = _weight_with_tail(n, k, tail, generator)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    out = _GEMMS[name].launch(a, weight)
    _close(out[:, -tail:], a.double() @ weight[-tail:].double().T)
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
    out = _GEMMS["quad"].launch(a, weight)
    _close(out[-8:, -512:], a[-8:].double() @ weight[-512:].double().T)
    assert not bool(out[-8:, :-512].any())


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
    out = _GEMMS["narrow"].launch(a, weight)
    _close(out[-300:], a[-300:].double() @ weight.double().T)
    assert not bool(out[:-300].any())


@pytest.mark.parametrize("name,n,k,m", _cases("graph"))
def test_replays_in_a_captured_graph(name: str, n: int, k: int, m: int):
    launch = _GEMMS[name].launch
    a, weight = _problem(n, k, m)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    stream_ = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream_):
        launch(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream_):
            launch(a, weight, out=out)
    stream_.synchronize()
    for _ in range(2):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _close(out, a.double() @ weight.double().T)


# Kernels the registry picks by row count: the predicate of their measured
# rows, the largest row count to scan, and the weights to check.
_SELECTED = {
    "direct": (
        direct.supports_gluon_mm_a16w16_direct_gfx950,
        _DIRECT_MAX_ROWS,
        [_IN_PROJ, _O_PROJ, _INDEXER, _ROUTER],
    ),
    "regtile": (
        regtile.supports_gluon_mm_a16w16_regtile_gfx950,
        256,
        [_O_PROJ, _MTP_FC],
    ),
    "stream": (
        stream.prefers_gluon_mm_a16w16_stream_gfx950,
        256,
        [_LM_HEAD, _MTP_FC, _INDEXER, _SHARED_GATE_UP],
    ),
}


@pytest.mark.parametrize(
    "name,n,k",
    [(name, n, k) for name, (_, _, ws) in _SELECTED.items() for n, k in ws],
)
def test_mm_selects_kernel_on_its_measured_rows(name: str, n: int, k: int):
    """Selection takes the GEMM exactly on its measured rows, and mm returns
    its bits at both ends of every measured range."""
    measured_fn, top, _ = _SELECTED[name]
    measured = [m for m in range(1, top + 1) if measured_fn(m, n, k)]
    assert measured
    for m in range(1, top + 1):
        picked = _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        ).__name__
        assert (picked == f"gluon_mm_a16w16_{name}_gfx950") is (m in measured), (
            m,
            picked,
        )
    a, weight = _problem(n, k, measured[-1])
    edges = {m for m in measured if m - 1 not in measured or m + 1 not in measured}
    for m in sorted(edges):
        x = a[:m].contiguous()
        assert torch.equal(_bits(mm(x, weight)), _bits(_GEMMS[name].launch(x, weight)))


def test_mm_selects_narrow_on_its_measured_rows():
    """mm takes the narrow GEMM exactly on the projection's measured rows and
    returns its bits."""
    n, k = _HC_DOWN
    weight = _problem(n, k, 1)[1]
    for m in (256, 6143, 6144, 7000, 8192, 8193, 16384):
        picked = _mm_selected_kernel_name(
            torch.empty((m, k), dtype=torch.bfloat16, device="cuda"),
            weight,
            A_scales=None,
            B_scales=None,
            out_dtype=torch.bfloat16,
            quant=None,
            features=None,
        )
        prefers = narrow.prefers_gluon_mm_a16w16_narrow_gfx950(m, n, k)
        assert (picked == "gluon_mm_a16w16_narrow_gfx950") is prefers, (m, picked)
        assert prefers is (6144 <= m <= 8192)
    a, _ = _problem(n, k, 8192)
    assert torch.equal(_bits(mm(a, weight)), _bits(_GEMMS["narrow"].launch(a, weight)))


def test_quad_preferred_rows_follow_the_rule():
    """The LM head in one row tile more than 9/16 full; the measured
    projections where 128 x 256 or 256 x 128 tiles keep at least 3/4 of 256
    CUs busy in one round with every row tile more than 2/3 full."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the expected rows assume 256 CUs")

    def preferred(n, k, top=2048):
        return [
            m
            for m in range(1, top + 1)
            if quad.prefers_gluon_mm_a16w16_quad_gfx950(m, n, k)
        ]

    assert preferred(*_LM_HEAD, 256) == list(range(73, 129)) + list(range(145, 257))
    assert preferred(*_IN_PROJ) == list(range(342, 641))
    assert preferred(*_QKV) == list(range(513, 897))
    assert preferred(*_PLE_KV) == list(range(513, 769))
    for other in ((248320, 2560), (2048, 4096), (2048, 2048), (640, 2048)):
        assert not preferred(*other, 1024)
    assert quad.measured_rows_gluon_mm_a16w16_quad_gfx950(*_LM_HEAD, 0) == (73, 145)
    assert len(quad.measured_rows_gluon_mm_a16w16_quad_gfx950(*_QKV, 0)) == 2


_WARMED = {
    "direct": (warm_gluon_mm_a16w16_direct, [_QKV]),
    "regtile": (warm_gluon_mm_a16w16_regtile, [_O_PROJ]),
    "stream": (warm_gluon_mm_a16w16_stream, [_LM_HEAD, _MTP_FC]),
}


@pytest.mark.parametrize(
    "name,n,k",
    [(name, n, k) for name, (_, ws) in _WARMED.items() for n, k in ws],
)
def test_warmup_compiles_every_measured_binary(name: str, n: int, k: int):
    """A GEMM on a measured weight inside kernel_warmup compiles the binaries
    its measured rows use, from any row count; nothing compiles outside warmup
    or while capturing, and no measured row count compiles afterwards."""
    warm_fn, _ = _WARMED[name]
    measured_fn, top, _ = _SELECTED[name]
    jit = _GEMMS[name].jits[0]
    measured = [m for m in range(1, top + 1) if measured_fn(m, n, k)]
    a, weight = _problem(n, k, max(measured))
    below = a[:4].contiguous()
    jit.device_caches.clear()
    warm_fn(below, weight)
    assert not compiled_kernels(jit)
    graph = torch.cuda.CUDAGraph()
    stream_ = torch.cuda.Stream()
    with torch.cuda.stream(stream_), kernel_warmup(enabled=True):
        with capture_session(graph), torch.cuda.graph(graph, stream=stream_):
            warm_fn(below, weight)
    stream_.synchronize()
    assert not compiled_kernels(jit)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(below, weight)

    def run(m: int) -> None:
        mm(a[:m].contiguous(), weight)

    assert_warmup_covers((jit,), warm, run, measured)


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

    assert_warmup_covers(_GEMMS["narrow"].jits, warm, run, (6144, 7000, 8192))
