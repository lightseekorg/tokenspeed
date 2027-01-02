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

from __future__ import annotations

import contextlib
import re

import pytest
import torch
from tokenspeed_kernel.numerics.torch.gemm import torch_mm
from utils import (
    assert_no_triton_compile,
    assert_warmup_covers,
    compiled_kernels,
    is_cdna4,
    recorded_triton_launches,
)

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for dense16 Gluon GEMM tests",
        allow_module_level=True,
    )


from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _select_mv,
    _use_mv,
    bmm,
    kimi3_router_projection,
    mm,
    mv,
)
from tokenspeed_kernel.ops.gemm.gluon import (  # noqa: E402
    warm_gluon_mm_a16w16_decode,
    warm_gluon_mm_a16w16_pipelined,
    warm_gluon_mm_a16w16_skinny,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.workspace import capture_session, zeroed_state  # noqa: E402
from tokenspeed_kernel_amd._extern import (  # noqa: E402
    extern_compile_options,
    realtime_clock,
    wait_vmem,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import (  # noqa: E402
    skinny as skinny_module,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.largem import (  # noqa: E402
    gluon_mm_a16w16_prefill_wait_rows_gfx950,
    launch_gluon_mm_a16w16_prefill_gfx950,
    launch_gluon_mm_a16w16_prefill_publish_rows_gfx950,
    launch_gluon_mm_a16w16_prefill_skip_rows_gfx950,
    launch_gluon_mm_a16w16_prefill_wait_rows_gfx950,
    supports_gluon_mm_a16w16_prefill_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (  # noqa: E402
    DECODE_M_BUCKETS,
    DECODE_MIN_M,
    SPLITK_COUNTER_STRIDE,
    _choose_decode_bucket,
    _choose_mfma_lds_mediumm_config,
    _decode_configs,
    _decode_tile_rows,
    _decode_weight_nt,
    _derived_decode_config,
    _get_partial_scratch,
    _launch_decode_config,
    _supports_mfma_lds_smallm,
    gluon_grouped_mm_a16w16_decode_num_counters_gfx950,
    gluon_mm_a16w16_decode_num_counters_gfx950,
    gluon_mm_a16w16_medium_gfx950,
    launch_gluon_bmm_a16w16_gfx950,
    launch_gluon_grouped_mm_a16w16_decode_gfx950,
    launch_gluon_mm_a16w16_column_shard_gfx950,
    launch_gluon_mm_a16w16_decode_add3_gfx950,
    launch_gluon_mm_a16w16_decode_gfx950,
    launch_gluon_mm_a16w16_medium_gfx950,
    launch_gluon_mm_a16w16_splitk_gfx950,
    supports_gluon_mm_a16w16_column_shard_gfx950,
    supports_gluon_mm_a16w16_decode_add3_gfx950,
    supports_gluon_mm_a16w16_decode_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.pipelined import (  # noqa: E402
    gluon_mm_a16w16_pipelined_gfx950,
    launch_gluon_mm_a16w16_pipelined_gfx950,
    supports_gluon_mm_a16w16_pipelined_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (  # noqa: E402
    gluon_mm_a16w16_skinny_gfx950,
    gluon_mm_a16w16_skinny_reduce_gfx950,
    launch_gluon_mm_a16w16_skinny_gfx950,
    supports_gluon_mm_a16w16_skinny_gfx950,
)

# Kernels and references accumulate in FP32 and round once to BF16, so outputs
# differ by at most one BF16 ULP (2**-7 relative). atol only covers FP32
# accumulation-order noise on near-zero outputs.
_ATOL = 1e-5
_RTOL = 2**-7

_CORRECTNESS_CASES = [
    pytest.param(
        launch_gluon_mm_a16w16_splitk_gfx950,
        (4, 256, 2048),
        id="splitk-smallm",
    ),
    pytest.param(
        launch_gluon_mm_a16w16_medium_gfx950,
        (8, 128, 64),
        id="mediumm",
    ),
    pytest.param(
        launch_gluon_mm_a16w16_prefill_gfx950,
        (256, 256, 256),
        id="largem",
    ),
]


@pytest.mark.parametrize("kernel,shape", _CORRECTNESS_CASES)
def test_dense16_kernel_variant_correctness(
    kernel, shape: tuple[int, int, int]
) -> None:
    torch.manual_seed(0)
    dtype = torch.bfloat16
    m, n, k = shape
    a = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=dtype) * 0.25

    out = kernel(a, b, dtype)
    assert out is not None

    torch.testing.assert_close(out, torch.mm(a, b.T), atol=_ATOL, rtol=_RTOL)


@pytest.mark.parametrize("kernel,shape", _CORRECTNESS_CASES)
def test_dense16_kernel_variant_writes_strided_out(
    kernel, shape: tuple[int, int, int]
) -> None:
    torch.manual_seed(0)
    dtype = torch.bfloat16
    m, n, k = shape
    a = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=dtype) * 0.25
    backing = torch.empty((m, n + 17), device="cuda", dtype=dtype)
    out = backing[:, :n]

    actual = kernel(a, b, dtype, out=out)

    assert actual is out
    torch.testing.assert_close(out, torch.mm(a, b.T), atol=_ATOL, rtol=_RTOL)


def test_dense16_bmm_writes_strided_out() -> None:
    torch.manual_seed(0)
    dtype = torch.bfloat16
    # The batch only sizes the grid.
    batch, m, n, k = 12, 1, 512, 128
    a_backing = torch.randn((m, batch, k), device="cuda", dtype=dtype) * 0.25
    a = a_backing.transpose(0, 1)
    weight = torch.randn((batch, k, n), device="cuda", dtype=dtype) * 0.25
    b = weight.transpose(1, 2)
    backing = torch.empty((m, batch, n + 17), device="cuda", dtype=dtype)
    out = backing[..., :n].transpose(0, 1)

    actual = launch_gluon_bmm_a16w16_gfx950(a, b, dtype, out=out)

    assert actual is out
    torch.testing.assert_close(out, torch.bmm(a, weight), atol=_ATOL, rtol=_RTOL)


def test_dense16_bmm_rejects_unsupported_shape() -> None:
    a = torch.empty((12, 2, 128), device="cuda", dtype=torch.bfloat16)
    b = torch.empty((12, 512, 128), device="cuda", dtype=torch.bfloat16)

    assert launch_gluon_bmm_a16w16_gfx950(a, b, torch.bfloat16) is None


def test_splitk_smallm_out_handles_padded_reducer_rows() -> None:
    torch.manual_seed(0)
    dtype = torch.bfloat16
    m, n, k = 2, 256, 2048
    a = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=dtype) * 0.25
    backing = torch.empty((m, n + 17), device="cuda", dtype=dtype)
    out = backing[:, :n]

    actual = launch_gluon_mm_a16w16_splitk_gfx950(a, b, dtype, out=out)

    assert actual is out
    torch.testing.assert_close(out, torch.mm(a, b.T), atol=_ATOL, rtol=_RTOL)


def test_supports_splitk_covers_smallm_high_k_shapes() -> None:
    assert _supports_mfma_lds_smallm(1, 4096, 4096)
    assert _supports_mfma_lds_smallm(2, 4096, 4096)
    assert _supports_mfma_lds_smallm(1, 1280, 2880)
    assert _supports_mfma_lds_smallm(4, 1280, 1024)
    assert _supports_mfma_lds_smallm(4, 2560, 2048)
    assert _supports_mfma_lds_smallm(4, 8192, 8192)


def test_supports_splitk_rejects_non_target_shapes() -> None:
    assert not _supports_mfma_lds_smallm(4, 3968, 4096)
    assert not _supports_mfma_lds_smallm(4, 1280, 960)
    assert not _supports_mfma_lds_smallm(4, 1280, 1216)
    assert not _supports_mfma_lds_smallm(4, 4224, 4096)
    assert not _supports_mfma_lds_smallm(3, 4096, 4096)
    assert not _supports_mfma_lds_smallm(8, 8192, 4096)


def test_splitk_partial_scratch_is_stream_local() -> None:
    device = torch.device("cuda")
    first = _get_partial_scratch(device, 2, 8, 256, 4)
    second = _get_partial_scratch(device, 2, 8, 256, 4)

    other_stream = torch.cuda.Stream()
    with torch.cuda.stream(other_stream):
        other_first = _get_partial_scratch(device, 2, 8, 256, 4)
        other_second = _get_partial_scratch(device, 2, 8, 256, 4)
    other_stream.synchronize()

    assert first.shape == second.shape == other_first.shape == other_second.shape
    assert first.data_ptr() == second.data_ptr()
    assert other_first.data_ptr() == other_second.data_ptr()
    assert first.data_ptr() != other_first.data_ptr()


def test_choose_mfma_lds_mediumm_config_falls_back_for_slow_shapes() -> None:
    assert _choose_mfma_lds_mediumm_config(16, 1280, 2880) is None
    assert _choose_mfma_lds_mediumm_config(16, 2560, 2048) is None
    assert _choose_mfma_lds_mediumm_config(32, 1280, 1024) is None
    assert _choose_mfma_lds_mediumm_config(16, 1280, 8192) is None
    assert _choose_mfma_lds_mediumm_config(32, 1280, 4096) is None
    assert _choose_mfma_lds_mediumm_config(128, 4096, 64) is None
    assert _choose_mfma_lds_mediumm_config(128, 4096, 512) is None
    assert _choose_mfma_lds_mediumm_config(64, 4096, 2048) is None
    assert _choose_mfma_lds_mediumm_config(256, 1280, 1024) is None
    assert _choose_mfma_lds_mediumm_config(512, 4096, 4096) is None
    assert _choose_mfma_lds_mediumm_config(1024, 8192, 8192) is None
    assert _choose_mfma_lds_mediumm_config(640, 3584, 7168) is None
    assert _choose_mfma_lds_mediumm_config(1152, 3584, 7168) is None
    assert _choose_mfma_lds_mediumm_config(320, 7168, 3584) is None
    assert _choose_mfma_lds_mediumm_config(576, 7168, 3584) is None


# Whole 256-row owner tiles, one tile per owner, and a 255-row partial last tile.
@pytest.mark.parametrize("m,k", [(8192, 1536), (2048, 768), (6136, 768)])
def test_largem_publish_rows_keeps_bits_and_counts_column_tiles(m, k) -> None:
    torch.manual_seed(m + k)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((7168, k), device="cuda", dtype=torch.bfloat16) / 40
    full = launch_gluon_mm_a16w16_prefill_gfx950(a, b, torch.bfloat16)
    out = torch.full_like(full, 7.0)
    counters = torch.full((5,), -3, device="cuda", dtype=torch.int32)
    # Every owner's heap is this one, so each owned tile counts all 8 owners.
    heaps = (counters.data_ptr(),) * 8
    for call in (1, 2):
        assert (
            launch_gluon_mm_a16w16_prefill_publish_rows_gfx950(
                a, b, out, counters, heaps, rank=3
            )
            is out
        )
        torch.testing.assert_close(out, full, atol=0, rtol=0)
        # Owner ranges tile from their own first row; the last tile may be partial.
        tiles = -(-(m // 8) // 256)
        expected = [-3 + call * 8 * 28] * tiles + [-3] * (5 - tiles)
        assert counters.tolist() == expected
    # Rows that split unevenly over the owners, or too few counters, launch nothing.
    for rows, width in ((m - 4, 7168), (m, 7168)):
        operand = a[:rows]
        short = counters[: tiles - 1] if rows == m else counters
        assert (
            launch_gluon_mm_a16w16_prefill_publish_rows_gfx950(
                operand, b, out[:rows, :width], short, heaps, rank=3
            )
            is None
        )
    assert counters.tolist() == expected


@pytest.mark.parametrize(
    "m,skip_start,skip_rows",
    [
        (8192, 0, 1024),
        (8192, 7168, 1024),
        (2048, 256, 256),
        (1800, 512, 768),
    ],
)
def test_largem_skip_rows_keeps_the_full_gemm_bits(m, skip_start, skip_rows) -> None:
    torch.manual_seed(m + skip_start)
    a = torch.randn((m, 7168), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((6288, 7168), device="cuda", dtype=torch.bfloat16) / 84
    full = launch_gluon_mm_a16w16_prefill_gfx950(a, b, torch.bfloat16)
    out = torch.full_like(full, 7.0)
    assert (
        launch_gluon_mm_a16w16_prefill_skip_rows_gfx950(
            a, b, out, skip_start=skip_start, skip_rows=skip_rows
        )
        is out
    )
    skipped = slice(skip_start, skip_start + skip_rows)
    assert torch.all(out[skipped] == 7.0)
    out[skipped] = full[skipped]
    torch.testing.assert_close(out, full, atol=0, rtol=0)
    # Row bounds off the 256-row tiles, or skipping every row, launch nothing.
    for start, rows in (
        (skip_start + 1, skip_rows),
        (skip_start, skip_rows + 8),
        (0, m),
    ):
        assert (
            launch_gluon_mm_a16w16_prefill_skip_rows_gfx950(
                a, b, out, skip_start=start, skip_rows=rows
            )
            is None
        )


@gluon.jit
def _row_tile_producer(
    src,
    dst,
    ready,
    ROWS_PER_SOURCE,
    FIRST_SOURCE,
    DELAY_TICKS,
    K: gl.constexpr,
    NUM_SOURCES: gl.constexpr,
    TILE_ROWS: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_PROGRAMS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Copy ``src`` rows into ``dst`` tile by tile, in the order the wait-rows
    GEMM takes them, holding each tile back ``DELAY_TICKS`` (100 MHz) before
    every program adds 1 to its ready counter."""
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    lanes = gl.arange(0, BLOCK, layout=layout)
    pid = gl.program_id(0)
    tiles_per_source = gl.cdiv(ROWS_PER_SOURCE, TILE_ROWS)
    for order_m in range(0, NUM_SOURCES * tiles_per_source):
        start = realtime_clock()
        source = (FIRST_SOURCE + order_m % NUM_SOURCES) % NUM_SOURCES
        tile = order_m // NUM_SOURCES
        row0 = source * ROWS_PER_SOURCE + tile * TILE_ROWS
        elements = gl.minimum(TILE_ROWS, (source + 1) * ROWS_PER_SOURCE - row0) * K
        base = row0.to(gl.int64) * K
        for block in range(pid, gl.cdiv(elements, BLOCK), NUM_PROGRAMS):
            offsets = block * BLOCK + lanes
            mask = offsets < elements
            value = gl.amd.cdna4.buffer_load(src + base, offsets, mask, 0)
            gl.amd.cdna4.buffer_store(value, dst + base, offsets, mask, cache=".wt")
        while realtime_clock() - start < DELAY_TICKS:
            pass
        wait_vmem()
        gl.barrier()
        gl.atomic_add(
            ready + source * tiles_per_source + tile, 1, sem="release", scope="sys"
        )


_PRODUCER_PROGRAMS = 16


def _produce_row_tiles(src, dst, ready, rows_per_source, first_source, delay_us):
    _row_tile_producer[(_PRODUCER_PROGRAMS,)](
        src,
        dst,
        ready,
        rows_per_source,
        first_source,
        int(delay_us * 100),
        K=src.shape[1],
        NUM_SOURCES=8,
        TILE_ROWS=256,
        BLOCK=2048,
        NUM_PROGRAMS=_PRODUCER_PROGRAMS,
        NUM_WARPS=4,
        num_warps=4,
        **extern_compile_options(),
    )


# Whole 256-row source tiles, and 300 rows a source (a 44-row partial last tile).
@pytest.mark.parametrize(
    "m,n,k,first_source", [(8192, 6288, 7168, 3), (2400, 7168, 1536, 6)]
)
def test_largem_wait_rows_takes_rows_as_they_land(m, n, k, first_source) -> None:
    torch.manual_seed(m + k)
    src = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / 84
    full = launch_gluon_mm_a16w16_prefill_gfx950(src, b, torch.bfloat16)
    rows_per_source = m // 8
    tiles = 8 * triton.cdiv(rows_per_source, 256)
    # Counters near the int32 limit: the second call's target wraps.
    ready = torch.full(
        (tiles,), 2**31 - 1 - _PRODUCER_PROGRAMS, device="cuda", dtype=torch.int32
    )
    target = 2**31 - 1
    side = torch.cuda.Stream(priority=-1)
    for call in range(2):
        # NaN rows the GEMM must not read before their tile is ready.
        a = torch.full_like(src, float("nan"))
        out = torch.full_like(full, 7.0)
        torch.cuda.synchronize()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _produce_row_tiles(src, a, ready, rows_per_source, first_source, 20)
        # The producer runs beside 192 of the persistent programs.
        assert (
            launch_gluon_mm_a16w16_prefill_wait_rows_gfx950(
                a,
                b,
                out,
                ready,
                num_sources=8,
                first_source=first_source,
                ready_target=target,
                num_programs=192,
            )
            is out
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(out, full, atol=0, rtol=0)
        target = (target + _PRODUCER_PROGRAMS + 2**31) % 2**32 - 2**31


def test_largem_wait_rows_rejects_invalid_launches() -> None:
    a = torch.zeros((2048, 1536), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((7168, 1536), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((2048, 7168), device="cuda", dtype=torch.bfloat16)
    ready = torch.zeros((8,), device="cuda", dtype=torch.int32)
    launch = dict(num_sources=8, first_source=0, ready_target=0, num_programs=64)
    for override in (
        {"num_programs": 60},
        {"num_sources": 3},
        {"first_source": 8},
        {"ready_target": 2**31},
    ):
        with pytest.raises(ValueError):
            launch_gluon_mm_a16w16_prefill_wait_rows_gfx950(
                a, b, out, ready, **{**launch, **override}
            )
    with pytest.raises(ValueError):
        launch_gluon_mm_a16w16_prefill_wait_rows_gfx950(a, b, out, ready[:7], **launch)


def test_largem_wait_rows_compiles_once_across_token_counts() -> None:
    b = torch.randn((7168, 1536), device="cuda", dtype=torch.bfloat16)
    target = 0
    for warm, rows in ((True, 2048), (False, 2400), (False, 4096), (False, 8200)):
        a = torch.randn((rows, 1536), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((rows, 7168), device="cuda", dtype=torch.bfloat16)
        ready = torch.ones(
            (8 * triton.cdiv(rows // 8, 256),), device="cuda", dtype=torch.int32
        )
        context = (
            contextlib.nullcontext()
            if warm
            else assert_no_triton_compile(gluon_mm_a16w16_prefill_wait_rows_gfx950)
        )
        with context:
            launch_gluon_mm_a16w16_prefill_wait_rows_gfx950(
                a,
                b,
                out,
                ready,
                num_sources=8,
                first_source=(rows // 8) % 8,
                ready_target=target,
                num_programs=128,
            )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out,
            launch_gluon_mm_a16w16_prefill_gfx950(a, b, torch.bfloat16),
            atol=0,
            rtol=0,
        )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((300, 6288, 7168), id="qkvfab-ragged-mn"),
        pytest.param((77, 100, 512), id="sub-tile"),
        pytest.param((3001, 7168, 4224), id="odd-k-pairs"),
    ],
)
def test_largem_masks_partial_tiles(shape: tuple[int, int, int]) -> None:
    torch.manual_seed(0)
    dtype = torch.bfloat16
    m, n, k = shape
    a = torch.randn((m, k), device="cuda", dtype=dtype) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=dtype) * 0.25
    # A sentinel-filled padded row stride catches stores past column N.
    backing = torch.full((m, n + 16), 7.0, device="cuda", dtype=dtype)
    out = backing[:, :n]

    launch_gluon_mm_a16w16_prefill_gfx950(a, b, dtype, out=out)

    torch.testing.assert_close(out, torch.mm(a, b.T), atol=_ATOL, rtol=_RTOL)
    assert torch.all(backing[:, n:] == 7.0)


def test_largem_rows_past_two_to_the_31_elements_land_in_place() -> None:
    # A and C rows interleave in one storage, 4M elements apart: the fourth
    # 256-row tile starts past 2**31 elements (6.1 GB in), while offsets within
    # a tile stay under 2**31 bytes. Only the rows the GEMM reads and writes
    # are touched.
    m, n, k, stride = 800, 512, 512, 4_000_000
    assert 768 * stride >= 2**31 and 255 * stride * 2 < 2**31
    torch.manual_seed(0)
    near_a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    storage = torch.empty(
        ((m - 1) * stride + k + n,), device="cuda", dtype=torch.bfloat16
    )
    far_a = storage.as_strided((m, k), (stride, 1))
    far_c = storage.as_strided((m, n), (stride, 1), k)
    far_a.copy_(near_a)

    launch_gluon_mm_a16w16_prefill_gfx950(far_a, b, torch.bfloat16, out=far_c)

    near_c = launch_gluon_mm_a16w16_prefill_gfx950(near_a, b, torch.bfloat16)
    assert torch.equal(far_c, near_c)
    del storage


def test_largem_weight_rows_past_two_to_the_31_elements_load_in_place() -> None:
    # Weight rows 4M elements apart, as in a padded weight: the fourth
    # 256-column tile starts past 2**31 elements (6.1 GB in), while offsets
    # within a tile stay under 2**31 bytes. Only the rows the GEMM reads are
    # written.
    m, n, k, stride = 512, 800, 512, 4_000_000
    assert 768 * stride >= 2**31 and 255 * stride * 2 < 2**31
    torch.manual_seed(0)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
    near_b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    storage = torch.empty(((n - 1) * stride + k,), device="cuda", dtype=torch.bfloat16)
    far_b = storage.as_strided((n, k), (stride, 1))
    far_b.copy_(near_b)
    near_c = launch_gluon_mm_a16w16_prefill_gfx950(a, near_b, torch.bfloat16)

    far_c = launch_gluon_mm_a16w16_prefill_gfx950(a, far_b, torch.bfloat16)
    assert torch.equal(far_c, near_c)
    # The wait-rows GEMM over rows already in place: every counter is at its
    # target.
    ready = torch.zeros((8,), device="cuda", dtype=torch.int32)
    far_c = launch_gluon_mm_a16w16_prefill_wait_rows_gfx950(
        a,
        far_b,
        torch.empty_like(near_c),
        ready,
        num_sources=8,
        first_source=0,
        ready_target=0,
        num_programs=64,
    )
    assert torch.equal(far_c, near_c)
    del storage


def test_prefill_routes_k3_shapes_with_busy_cus() -> None:
    # qkvfab spans 25 workgroups across N. 4096 tokens launch 400 workgroups,
    # busying 78% of 256 CUs over two rounds; 3072 tokens launch 300, which
    # leaves most CUs idle in the second round.
    assert supports_gluon_mm_a16w16_prefill_gfx950(4096, 6288, 7168)
    assert supports_gluon_mm_a16w16_prefill_gfx950(4000, 6288, 7168)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(3072, 6288, 7168)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(1024, 6288, 7168)
    # K3 shapes need 70% of the CU time busy however many rounds the long
    # reductions take: 8192 tokens busy 78% over four rounds, 7168 tokens 91%
    # over three, 3584 tokens 68% over two.
    assert supports_gluon_mm_a16w16_prefill_gfx950(8192, 6288, 7168)
    assert supports_gluon_mm_a16w16_prefill_gfx950(7168, 6288, 7168)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(3584, 6288, 7168)
    assert supports_gluon_mm_a16w16_prefill_gfx950(12288, 6288, 7168)
    assert supports_gluon_mm_a16w16_prefill_gfx950(8192, 7168, 1536)
    # The attention output at 3328 tokens: 364 workgroups, 71% over two rounds.
    assert supports_gluon_mm_a16w16_prefill_gfx950(3328, 7168, 1536)
    # K3.1 MLA: the packed input projection spans 15 workgroups across N and
    # its gate-and-indexer rows 7, so 8192 tokens busy 94% and 88% of the CUs.
    assert supports_gluon_mm_a16w16_prefill_gfx950(8192, 3808, 7168)
    assert supports_gluon_mm_a16w16_prefill_gfx950(4096, 3808, 7168)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(2816, 3808, 7168)
    assert supports_gluon_mm_a16w16_prefill_gfx950(8192, 1696, 7168)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(4096, 1696, 7168)
    # Unmeasured or losing shapes keep hipBLASLt at any token count.
    assert not supports_gluon_mm_a16w16_prefill_gfx950(4096, 4096, 4096)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(7168, 2304, 1536)
    # Empty operands keep it too, with no CU math on zero workgroups.
    assert not supports_gluon_mm_a16w16_prefill_gfx950(0, 6288, 7168)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(4096, 0, 7168)


def test_prefill_routes_qwen4_in_proj_and_qkv_with_busy_cus() -> None:
    # GDN in_proj spans 49 workgroups across N: 6144 tokens launch 1176
    # workgroups over five rounds (92% busy); 3072 tokens launch 588 over
    # three, 76.6% busy, just under the bound.
    n, k = 12352, 2048
    assert supports_gluon_mm_a16w16_prefill_gfx950(6144, n, k)
    assert supports_gluon_mm_a16w16_prefill_gfx950(8192, n, k)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(3072, n, k)
    # QKV spans 36: 1536 tokens launch 216 workgroups in one round (84%).
    assert supports_gluon_mm_a16w16_prefill_gfx950(1536, 9216, k)
    assert not supports_gluon_mm_a16w16_prefill_gfx950(2048, 9216, k)
    # The PLE key/value projection keeps hipBLASLt.
    assert not supports_gluon_mm_a16w16_prefill_gfx950(8192, 10240, k)
    # mm takes the kernel there, with one BF16 rounding of the FP32 product.
    torch.manual_seed(0)
    a = torch.randn((6144, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    expected = launch_gluon_mm_a16w16_prefill_gfx950(a, b, torch.bfloat16)
    torch.testing.assert_close(
        expected, torch_mm(a, b, None, None, torch.bfloat16), atol=_ATOL, rtol=_RTOL
    )
    assert torch.equal(mm(a, b), expected)


# Kimi K3 TP8 decode shapes covering split-K (router with FP32 output, shared
# expert gate/up), N not a multiple of BLOCK_N (qkvfab), M not a multiple of
# BLOCK_M, and the single-pass path.
_DECODE_CASES = [
    pytest.param((4, 896, 7168), torch.float32, id="router-splitk-fp32"),
    pytest.param((20, 1536, 7168), torch.bfloat16, id="shared-gu-splitk"),
    pytest.param((8, 6288, 7168), torch.bfloat16, id="qkvfab-ragged-n"),
    pytest.param((40, 7168, 768), torch.bfloat16, id="shared-dn-ragged-m"),
    # 16x128 split-K tiles store C through the coalesced row layout.
    pytest.param((12, 8448, 7168), torch.bfloat16, id="dense-gu-coalesced-store"),
]


def _decode(a, b, out_dtype, out=None):
    m, k = a.shape
    counters = zeroed_state(
        gluon_mm_a16w16_decode_num_counters_gfx950(m, b.shape[0], k),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_a16w16_decode_gfx950(
        a, b, out_dtype, counters=counters, out=out
    )


def _decode_reference(a, b, out_dtype):
    # The product in the output dtype: FP32 accumulates FP32 copies.
    return torch_mm(a.to(out_dtype), b.to(out_dtype), None, None, out_dtype)


@pytest.mark.parametrize("shape,out_dtype", _DECODE_CASES)
def test_decode_gemm_correctness_across_repeated_calls(
    shape: tuple[int, int, int], out_dtype: torch.dtype
) -> None:
    torch.manual_seed(0)
    m, n, k = shape
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    # Split-K reuses per-tile arrival counters; the last program of each tile
    # resets them, so back-to-back launches must stay correct.
    for _ in range(3):
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
        out = _decode(a, b, out_dtype)
        assert out.dtype == out_dtype
        # FP32 output differs from the reference only by summation order.
        rtol = 1e-5 if out_dtype == torch.float32 else _RTOL
        torch.testing.assert_close(
            out, _decode_reference(a, b, out_dtype), atol=1e-4, rtol=rtol
        )


@pytest.mark.parametrize("session", [True, False], ids=["session", "no-session"])
def test_decode_gemm_graph_replays(session: bool) -> None:
    # The router bucket uses 16x16 tiles with split-K 7. A capture session
    # zeroes the counters once outside the graph, otherwise the graph zeroes
    # them itself; either way every replay leaves them zeroed for the next.
    torch.manual_seed(0)
    m, n, k = 4, 896, 7168
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    out = torch.empty((m, n), device="cuda", dtype=torch.float32)

    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _decode(a, b, torch.float32, out=out)
        scope = capture_session(graph) if session else contextlib.nullcontext()
        with scope, torch.cuda.graph(graph, stream=stream):
            _decode(a, b, torch.float32, out=out)
    stream.synchronize()

    for _ in range(3):
        a.copy_(torch.randn_like(a) * 0.25)
        graph.replay()
        torch.testing.assert_close(out, a.float() @ b.float().T, atol=1e-4, rtol=1e-5)


def test_kimi3_router_gluon_decode_matches_reference() -> None:
    # The router's 16-row split-K decode bucket, through the model-facing op;
    # the decode GEMM tests above cover its 4-row bucket.
    torch.manual_seed(0)
    m = 16
    a = torch.randn((m, 7168), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((896, 7168), device="cuda", dtype=torch.bfloat16) * 0.25
    for _ in range(2):
        out = kimi3_router_projection(a, b, solution="gluon_decode")
        torch.testing.assert_close(out, a.float() @ b.float().T, atol=1e-4, rtol=1e-5)


def test_decode_gemm_writes_strided_out() -> None:
    torch.manual_seed(0)
    m, n, k = 4, 896, 7168
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    backing = torch.empty((m, n + 17), device="cuda", dtype=torch.float32)
    out = backing[:, :n]

    actual = _decode(a, b, torch.float32, out=out)

    assert actual is out
    torch.testing.assert_close(out, a.float() @ b.float().T, atol=1e-4, rtol=1e-5)


def test_decode_gemm_supports_only_measured_buckets() -> None:
    # Every measured K3 shape from M=2 up to its fastest bucket.
    assert supports_gluon_mm_a16w16_decode_gfx950(2, 896, 7168)
    assert supports_gluon_mm_a16w16_decode_gfx950(64, 896, 7168)
    assert supports_gluon_mm_a16w16_decode_gfx950(3, 2304, 1536)
    # M=1 keeps the GEMV kernels; larger M and unknown shapes keep torch.
    assert not supports_gluon_mm_a16w16_decode_gfx950(1, 896, 7168)
    assert not supports_gluon_mm_a16w16_decode_gfx950(65, 896, 7168)
    assert not supports_gluon_mm_a16w16_decode_gfx950(4, 4096, 4096)
    # A bucket missing from a shape's table falls back instead of borrowing
    # the next bucket's config: dense gate/up is measured only for 9..32.
    assert not supports_gluon_mm_a16w16_decode_gfx950(8, 8448, 7168)
    assert supports_gluon_mm_a16w16_decode_gfx950(9, 8448, 7168)
    # Past 64 rows only the listed buckets serve: the Muse TP8 pre-expert
    # projection and the K3.1 TP8 verify shapes.
    assert supports_gluon_mm_a16w16_decode_gfx950(256, 512, 8192)
    assert not supports_gluon_mm_a16w16_decode_gfx950(65, 8192, 1024)
    assert not supports_gluon_mm_a16w16_decode_gfx950(257, 512, 8192)
    # The Muse TP4 pre-expert projection: 9-32 rows.
    assert not supports_gluon_mm_a16w16_decode_gfx950(8, 1024, 8192)
    assert supports_gluon_mm_a16w16_decode_gfx950(9, 1024, 8192)
    assert supports_gluon_mm_a16w16_decode_gfx950(32, 1024, 8192)
    assert not supports_gluon_mm_a16w16_decode_gfx950(33, 1024, 8192)
    # Row-tail entries serve only the rows their tiles cover.
    assert supports_gluon_mm_a16w16_decode_gfx950(144, 6288, 7168)
    assert not supports_gluon_mm_a16w16_decode_gfx950(145, 6288, 7168)
    assert supports_gluon_mm_a16w16_decode_gfx950(192, 1536, 7168)
    assert not supports_gluon_mm_a16w16_decode_gfx950(193, 1536, 7168)
    assert supports_gluon_mm_a16w16_decode_gfx950(288, 2112, 7168)
    assert not supports_gluon_mm_a16w16_decode_gfx950(289, 2112, 7168)
    assert not supports_gluon_mm_a16w16_decode_gfx950(65, 20480, 7168)
    # The Qwen3.8 attention q|gate|k|v 256-row bucket starts at 193 rows.
    assert not supports_gluon_mm_a16w16_decode_gfx950(192, 13312, 2560)
    assert supports_gluon_mm_a16w16_decode_gfx950(193, 13312, 2560)
    assert supports_gluon_mm_a16w16_decode_gfx950(256, 13312, 2560)
    assert not supports_gluon_mm_a16w16_decode_gfx950(257, 13312, 2560)
    # Qwen4 out_proj / o_proj: the measured 17-64 rows only. The MTP fc keeps
    # hipBLASLt.
    assert [
        rows
        for rows in (2, 16, 17, 32, 33, 64, 65, 128, 129, 256)
        if supports_gluon_mm_a16w16_decode_gfx950(rows, 2048, 4096)
    ] == [17, 32, 33, 64]
    assert not any(
        supports_gluon_mm_a16w16_decode_gfx950(rows, 2048, 2048)
        for rows in (2, 16, 17, 32, 33, 64, 65, 128, 129, 256)
    )
    # Its large projections keep hipBLASLt at every row count.
    for n in (12352, 9216, 10240, 248320):
        assert not any(
            supports_gluon_mm_a16w16_decode_gfx950(rows, n, 2048)
            for rows in (2, 16, 17, 64, 128, 256)
        )


# The K3.1 TP8 speculative-verify buckets at ragged and full row counts, twice
# each so split-K counters reset between calls.
_K31_VERIFY_BUCKETS = [
    ((6288, 7168), (36, 100)),
    ((1536, 7168), (68, 128)),
    ((7168, 768), (100, 132, 192)),
    ((8448, 7168), (36, 64)),
    ((7168, 4224), (44, 64)),
    ((160, 7168), (100, 132, 192)),
    ((6400, 1536), (36, 60)),
    ((1536, 128), (36, 100, 192)),
    ((2112, 7168), (60, 100, 188)),
    ((1536, 1536), (44, 100)),
    # The MLA input projection [q_a | kv_a | gate | wk | weights_proj].
    ((3808, 7168), (5, 16, 24, 40, 60, 72, 100, 140, 150, 160, 180)),
    ((6288, 7168), (40, 70, 96)),
]

# The K3.1 DSpark drafters' TP8 buckets: the preview drafter's q_a with kv_a
# at draft-block rows and its stacked context kv_a, and the released GQA
# drafter's q|k|v, stacked context k|v and MLP gate/up; both share the MLP
# down projection's and the context projection's rows.
_K31_DSPARK_BUCKETS = [
    ((2112, 7168), (7, 14, 28)),
    ((7168, 1792), (6, 7, 16, 28)),
    ((2880, 7168), (14, 32, 56)),
    ((896, 35840), (6, 7, 16, 28, 42, 270)),
    ((1024, 7168), (6, 16, 28, 48, 216, 288)),
    ((1280, 7168), (6, 16, 28, 48, 264)),
    ((3584, 7168), (6, 8, 42, 60)),
    ((7168, 1792), (42,)),
    ((7168, 768), (42,)),
    # 49-96 rows: 8-16 requests of a seven- or five-row draft block, and the
    # verify rows of their context writes.
    ((1024, 7168), (65, 80, 96)),
    ((3584, 7168), (65, 80, 96)),
    ((7168, 1792), (49, 56, 64, 65, 80, 96)),
    ((896, 35840), (49, 64, 65, 72, 96)),
    ((1280, 7168), (65, 72, 96)),
]

# Qwen3.8-Flash-Next TP1 GDN out_proj and attention o_proj: verify rows of
# 5-16 requests (four a request) and draft rows, at the edges of both buckets.
_QWEN38_TP1_BUCKETS = [
    ((2560, 6144), (17, 20, 32, 33, 48, 64)),
    # Attention q|gate|k|v at verify of 49-64 requests.
    ((13312, 2560), (193, 196, 256)),
]

# Qwen4-35B-A3B TP1 buckets, whose configs follow from the shape
# (_DERIVED_DECODE_BUCKETS): MoE router at verify rows (four a request) and
# draft rows, at both edges of each bucket.
_QWEN4_TP1_BUCKETS = [
    ((256, 2048), (17, 40, 64, 65, 129, 200, 256)),
]


@pytest.mark.parametrize(
    "n,k,rows",
    [
        pytest.param(n, k, rows, id=f"{n}x{k}-{rows[0]}")
        for (n, k), rows in _K31_VERIFY_BUCKETS
        + _K31_DSPARK_BUCKETS
        + _QWEN38_TP1_BUCKETS
        + _QWEN4_TP1_BUCKETS
    ],
)
def test_decode_gemm_k31_buckets(n: int, k: int, rows: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    for m in rows:
        assert supports_gluon_mm_a16w16_decode_gfx950(m, n, k)
        for _ in range(2):
            a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
            torch.testing.assert_close(
                _decode(a, b, torch.bfloat16),
                _decode_reference(a, b, torch.bfloat16),
                atol=1e-4,
                rtol=_RTOL,
            )


# Row-tail configs (ninth element): split and unsplit, a tail narrower than
# the eight-wave row pass, and row counts that end inside the main block,
# inside the tail, exactly at it, and in a second row tile.
@pytest.mark.parametrize(
    "n,k,config",
    [
        pytest.param(6288, 7168, (128, 128, 64, 2, 4, 4, 4, 8, 32), id="split-tail32"),
        pytest.param(3648, 7168, (128, 64, 64, 1, 4, 5, 2, 8, 16), id="split-tail16"),
        pytest.param(7168, 1536, (128, 64, 64, 1, 4, 4, 1, 1, 64), id="tail64"),
    ],
)
@pytest.mark.parametrize("m", [100, 129, 144, 160, 161, 288, 300])
def test_decode_gemm_row_tail_matches_reference(n, k, config, m) -> None:
    torch.manual_seed(0)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    rows_per_tile = config[0] + config[8]
    counters = zeroed_state(
        -(-m // rows_per_tile) * -(-n // config[1]) * SPLITK_COUNTER_STRIDE,
        dtype=torch.int32,
        device="cuda",
    )
    for _ in range(2):
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
        # Rows past M guard against stores of a partial last row tile.
        out = torch.full((m + 64, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        # Both weight cache hints: one row tile reads the weight once.
        _launch_decode_config(
            a, b, out[:m], counters, config, m <= rows_per_tile, warm=False
        )
        torch.testing.assert_close(
            out[:m], _decode_reference(a, b, torch.bfloat16), atol=1e-4, rtol=_RTOL
        )
        assert out[m:].isnan().all()
    assert not counters.any()


# Kimi K3 shared gate/up, the Muse TP8 pre-expert projection, whose 64-row
# bucket splits K, the indexer wq_b, which has only a 32-row and a 64-row
# tile, and the Qwen4 MoE router, whose configs are derived from its shape.
@pytest.mark.parametrize("n,k", [(1536, 7168), (512, 8192), (4096, 1536), (256, 2048)])
def test_decode_gemm_warmup_compiles_every_row_bucket(n: int, k: int) -> None:
    torch.manual_seed(0)
    a = torch.randn((64, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    counters = zeroed_state(
        gluon_mm_a16w16_decode_num_counters_gfx950(64, n, k),
        dtype=torch.int32,
        device=a.device,
    )

    def run(rows):
        if supports_gluon_mm_a16w16_decode_gfx950(rows, n, k):
            out = _decode(a[:rows], b, torch.bfloat16)
            torch.testing.assert_close(
                out, torch.mm(a[:rows], b.T), atol=1e-4, rtol=_RTOL
            )

    # The row count itself does not specialize, so one launch per bucket
    # covers every count in it, multiples of 16 included.
    assert_warmup_covers(
        (gluon_mm_a16w16_medium_gfx950,),
        lambda: launch_gluon_mm_a16w16_decode_gfx950(
            a, b, torch.bfloat16, counters=counters, warm_variants=True
        ),
        run,
        (2, 6, 7, 12, 14, 16, 20, 27, 32, 40, 48, 61, 64),
    )


# Kimi K3 shared gate/up (32-row tiles up to 128 rows, then row tails), the
# Qwen3.8 MTP fc (a 32-row tile for 64 rows), the Kimi K3 KDA projection (a
# tile per bucket), the Qwen4 router (derived, 64-row tiles to 256 rows) and
# the Kimi K3 shared down (two 64-row tiles measured faster non-temporal).
@pytest.mark.parametrize(
    "n,k,cached",
    [
        (1536, 7168, {64, 128, 288}),
        (2560, 2560, {64}),
        (6288, 7168, set()),
        (256, 2048, {128, 256}),
        (7168, 768, {256}),
        # GLM-5.3-Flash KDA projection: one tile a bucket, the 48-row tile with
        # its row tail included.
        (6416, 4096, set()),
    ],
)
def test_decode_gemm_weight_hint_follows_row_tiles_and_measurements(
    n: int, k: int, cached: set[int]
) -> None:
    configs = _decode_configs(n, k)
    row_tiles: dict[int, set[int]] = {}
    for m in range(DECODE_MIN_M, DECODE_M_BUCKETS[-1] + 1):
        bucket = _choose_decode_bucket(m, n, k)
        if bucket is not None:
            tiles = triton.cdiv(m, _decode_tile_rows(configs[bucket]))
            row_tiles.setdefault(bucket, set()).add(tiles)
    assert set(row_tiles) == set(configs)
    hints = {bucket: _decode_weight_nt(n, k, bucket) for bucket in configs}
    # A bucket whose launches all read the weight once copies it non-temporally;
    # one that re-reads it for a second row tile does only where that measured
    # faster.
    assert all(hints[bucket] for bucket, tiles in row_tiles.items() if tiles == {1})
    assert {bucket for bucket, hint in hints.items() if not hint} == cached


# Shapes and CU counts beyond the measured ones: ragged N, a K that is not a
# power of two, a long K that splits deep, and GPUs with fewer CUs. The
# derived config must launch and keep one BF16 rounding of the FP32 sum.
@pytest.mark.parametrize(
    "n,k,bucket,cus",
    [
        (1000, 2560, 32, 256),
        (2048, 4096, 128, 256),
        (640, 2048, 64, 80),
        (3000, 1536, 128, 304),
        (256, 16384, 256, 256),
        (512, 7168, 32, 104),
    ],
)
def test_derived_decode_configs_launch_on_other_shapes_and_cu_counts(
    n: int, k: int, bucket: int, cus: int
) -> None:
    torch.manual_seed(0)
    config = _derived_decode_config(bucket, n, k, cus)
    block_m, block_n, _, _, _, _, split_k, _ = config
    # At most one program per CU, unless the tiles alone exceed the CUs.
    tiles = triton.cdiv(bucket, block_m) * triton.cdiv(n, block_n)
    assert split_k == 1 or tiles * split_k <= cus
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    counters = zeroed_state(
        tiles * SPLITK_COUNTER_STRIDE, dtype=torch.int32, device=b.device
    )
    for m in (bucket // 2 + 1, bucket):
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        _launch_decode_config(
            a, b, out, counters, config, bucket <= block_m, warm=False
        )
        torch.testing.assert_close(
            out, _decode_reference(a, b, torch.bfloat16), atol=1e-4, rtol=_RTOL
        )
        assert not bool(counters.any())


def test_qwen4_decode_row_count_does_not_recompile() -> None:
    # The router's four derived buckets (17-32, 33-64, 65-128, 129-256 rows).
    torch.manual_seed(0)
    n, k = 256, 2048
    a = torch.randn((256, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25

    def run(rows):
        out = _decode(a[:rows], b, torch.bfloat16)
        torch.testing.assert_close(out, torch.mm(a[:rows], b.T), atol=1e-4, rtol=_RTOL)

    for rows in (17, 32, 33, 64, 65, 128, 129, 256):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (20, 27, 40, 61, 72, 100, 160, 200, 255):
            run(rows)


@pytest.mark.parametrize("m", [2, 7, 16, 24, 32])
def test_decode_add3_matches_single_rounding_reference(m: int) -> None:
    torch.manual_seed(0)
    n, k = 7168, 3584
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    addend_a = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
    # A column slice of a wider lane, as the K3 shared-expert output arrives.
    lane = torch.randn((m, n + 3584), device="cuda", dtype=torch.bfloat16)
    addend_b = lane[:, 3584:]

    out = launch_gluon_mm_a16w16_decode_add3_gfx950(a, b, addend_a, addend_b)

    expected = (a.float() @ b.float().T + addend_a.float() + addend_b.float()).to(
        torch.bfloat16
    )
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=_RTOL)


def test_decode_add3_supports_only_single_pass_buckets() -> None:
    assert supports_gluon_mm_a16w16_decode_add3_gfx950(2, 7168, 3584)
    assert supports_gluon_mm_a16w16_decode_add3_gfx950(32, 7168, 3584)
    # lat_up has no M=64 bucket; split-K shapes cannot fuse the addends.
    assert not supports_gluon_mm_a16w16_decode_add3_gfx950(33, 7168, 3584)
    assert not supports_gluon_mm_a16w16_decode_add3_gfx950(16, 3584, 7168)
    assert not supports_gluon_mm_a16w16_decode_add3_gfx950(1, 7168, 3584)
    # A ninth config element is a row tail, whose addends are not fused.
    assert not supports_gluon_mm_a16w16_decode_add3_gfx950(288, 4096, 1536)


def test_decode_add3_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    n, k = 7168, 3584
    a = torch.randn((32, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    addend = torch.randn((32, n), device="cuda", dtype=torch.bfloat16)

    def run(rows):
        launch_gluon_mm_a16w16_decode_add3_gfx950(
            a[:rows], b, addend[:rows], addend[:rows]
        )

    gluon_mm_a16w16_medium_gfx950.device_caches.clear()
    for rows in (3, 4, 5, 8, 9, 17):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (2, 6, 7, 12, 14, 16, 20, 27, 31, 32):
            run(rows)


# Qwen3.8-Flash-Next TP2 decode shapes, each at a ragged row count inside
# its bucket: split-K over every K tile in flight (32-row MTP fc, indexer),
# 64-row tiles (router), and split-K with a few buffers.
_QWEN38_DECODE_CASES = [
    pytest.param((20, 2560, 3072), id="out-proj"),
    pytest.param((30, 512, 2560), id="router-all-tiles-in-flight"),
    pytest.param((50, 512, 2560), id="router-64-row-tile"),
    pytest.param((3, 640, 2560), id="indexer"),
    pytest.param((27, 640, 2560), id="indexer-all-tiles-in-flight"),
    pytest.param((16, 2560, 2560), id="mtp-fc"),
    pytest.param((21, 2560, 2560), id="mtp-fc-all-tiles-in-flight"),
]

# Qwen4-35B-A3B TP1 verify rows of 5-16 requests.
_QWEN4_DECODE_CASES = [
    pytest.param((20, 256, 2048), id="qwen4-router"),
    pytest.param((64, 640, 2048), id="qwen4-indexer"),
    pytest.param((28, 2048, 4096), id="qwen4-out-proj"),
    pytest.param((52, 2048, 4096), id="qwen4-out-proj-64-row-tile"),
]


@pytest.mark.parametrize("shape", _QWEN38_DECODE_CASES + _QWEN4_DECODE_CASES)
def test_qwen_decode_gemm_matches_reference(shape: tuple[int, int, int]) -> None:
    torch.manual_seed(0)
    m, n, k = shape
    assert supports_gluon_mm_a16w16_decode_gfx950(m, n, k)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    for _ in range(2):
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
        out = _decode(a, b, torch.bfloat16)
        torch.testing.assert_close(out, torch.mm(a, b.T), atol=1e-4, rtol=_RTOL)


# K3.1 indexer verify row counts between buckets; wq_b up to 16 rows takes the GEMV.
_K31_INDEXER_DECODE_CASES = [
    pytest.param((27, 4096, 1536), id="wq-b-32-row-tile"),
    pytest.param((61, 4096, 1536), id="wq-b-64-row-bucket"),
    pytest.param((4, 160, 7168), id="key-weights-splitk-c1"),
    pytest.param((13, 160, 7168), id="key-weights-splitk-ragged"),
    pytest.param((64, 160, 7168), id="key-weights-splitk-c16"),
]


@pytest.mark.parametrize("shape", _K31_INDEXER_DECODE_CASES)
def test_k31_indexer_decode_gemm_matches_reference(
    shape: tuple[int, int, int],
) -> None:
    torch.manual_seed(0)
    m, n, k = shape
    assert supports_gluon_mm_a16w16_decode_gfx950(m, n, k)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    for _ in range(2):
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
        out = _decode(a, b, torch.bfloat16)
        torch.testing.assert_close(out, torch.mm(a, b.T), atol=1e-4, rtol=_RTOL)


def test_k31_indexer_decode_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    n, k = 160, 7168
    a = torch.randn((64, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25

    def run(rows):
        out = _decode(a[:rows], b, torch.bfloat16)
        torch.testing.assert_close(out, torch.mm(a[:rows], b.T), atol=1e-4, rtol=_RTOL)

    for rows in (3, 4, 5, 8, 9, 16, 17, 32, 33, 64):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (2, 6, 7, 12, 14, 20, 27, 40, 48, 61):
            run(rows)


def _absorbed_query_operands(rows: int, heads: int = 12):
    """q [rows, heads, 192] and the query buffer [rows, heads, 576] it absorbs into."""
    nope, rope, latent = 128, 64, 512
    q = torch.randn((rows, heads, nope + rope), device="cuda", dtype=torch.bfloat16)
    query = torch.full(
        (rows, heads, latent + rope), 7.0, device="cuda", dtype=torch.bfloat16
    )
    # K-major w_kc: the bmm operand w_kc.transpose(1, 2) is contiguous [H, N, K].
    w_kc_t = torch.randn((heads, latent, nope), device="cuda", dtype=torch.bfloat16)
    return q[..., :nope].transpose(0, 1), w_kc_t * 0.1, query


# One row count per config and the fallback past 64 rows; the row-count test
# below checks every other row count.
@pytest.mark.parametrize("rows", [13, 37, 100])
def test_absorbed_query_bmm_fills_only_latent_channels(rows: int) -> None:
    torch.manual_seed(0)
    q_nope, w_kc_t, query = _absorbed_query_operands(rows)

    bmm(q_nope, w_kc_t, out=query[..., :512].transpose(0, 1))

    expected = torch.bmm(q_nope.float(), w_kc_t.float().transpose(1, 2))
    torch.testing.assert_close(
        query[..., :512].transpose(0, 1).float(), expected, atol=1e-3, rtol=_RTOL
    )
    assert torch.all(query[..., 512:] == 7.0)


def test_absorbed_query_bmm_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    q_nope, w_kc_t, query = _absorbed_query_operands(64)

    def run(rows):
        out = query[:rows, :, :512].transpose(0, 1)
        bmm(q_nope[:, :rows], w_kc_t, out=out)
        expected = torch.bmm(q_nope[:, :rows].float(), w_kc_t.float().transpose(1, 2))
        torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=_RTOL)

    for rows in (1, 2, 16, 17, 32):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (3, 5, 8, 9, 15, 24, 33, 48, 61, 64):
            run(rows)


def _glm53_absorbed_query_operands(rows: int, integer: bool = False):
    """GLM-5.3-Flash TP4's absorption: q_nope [16, rows, 256] (a view of q's
    rows), the K-major w_kc operand [16, 512, 256] and the query buffer
    [rows, 16, 576] whose 512 latent channels it fills."""
    heads, nope, rope, latent = 16, 256, 64, 512
    generator = torch.Generator(device="cuda").manual_seed(rows)

    def values(shape, scale):
        if integer:
            return torch.randint(-8, 9, shape, device="cuda", generator=generator)
        return scale * torch.randn(shape, device="cuda", generator=generator)

    q = values((rows, heads, nope + rope), 1.0).to(torch.bfloat16)
    w_kc_t = values((heads, latent, nope), 0.05).to(torch.bfloat16)
    query = torch.full(
        (rows, heads, latent + rope), 7.0, device="cuda", dtype=torch.bfloat16
    )
    return q[..., :nope].transpose(0, 1), w_kc_t, query


_GLM53_ABSORB_ROWS = (17, 24, 32, 33, 48, 64)


def test_glm53_flash_absorbed_query_bmm_takes_the_grouped_decode_gemm() -> None:
    """17-64 rows launch the grouped decode GEMM, which fills only the latent
    channels with the BF16-rounded FP64 product of integer inputs (every FP32
    partial sum is exact); 16 rows have no config and keep torch.bmm."""
    for rows in _GLM53_ABSORB_ROWS:
        q_nope, w_kc_t, query = _glm53_absorbed_query_operands(rows, integer=True)
        with recorded_triton_launches() as launched:
            bmm(q_nope, w_kc_t, out=query[..., :512].transpose(0, 1))
        assert launched == ["gluon_mm_a16w16_medium_gfx950"], (rows, launched)
        exact = torch.bmm(q_nope.double(), w_kc_t.double().transpose(1, 2))
        actual = query[..., :512].transpose(0, 1)
        assert torch.equal(
            actual.view(torch.int16), exact.to(torch.bfloat16).view(torch.int16)
        ), rows
        assert torch.all(query[..., 512:] == 7.0)
    q_nope, w_kc_t, query = _glm53_absorbed_query_operands(16)
    with recorded_triton_launches() as launched:
        bmm(q_nope, w_kc_t, out=query[..., :512].transpose(0, 1))
    assert not launched


@pytest.mark.parametrize("rows", _GLM53_ABSORB_ROWS)
def test_glm53_flash_absorbed_query_bmm_matches_fp64_reference(rows: int) -> None:
    q_nope, w_kc_t, query = _glm53_absorbed_query_operands(rows)
    bmm(q_nope, w_kc_t, out=query[..., :512].transpose(0, 1))
    expected = torch.bmm(q_nope.double(), w_kc_t.double().transpose(1, 2))
    # One BF16 rounding of the FP32 sum: half a BF16 step.
    torch.testing.assert_close(
        query[..., :512].transpose(0, 1).double(), expected, atol=_ATOL, rtol=2**-8
    )


def test_glm53_flash_absorbed_query_bmm_row_count_does_not_recompile() -> None:
    q_nope, w_kc_t, query = _glm53_absorbed_query_operands(64)

    def run(rows):
        bmm(q_nope[:, :rows], w_kc_t, out=query[:rows, :, :512].transpose(0, 1))

    for rows in (17, 32, 33, 64):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in range(17, 65):
            run(rows)


# The row-count test below checks every row count up to 64.
@pytest.mark.parametrize("rows", [29, 100])
def test_value_projection_bmm_matches_reference(rows: int) -> None:
    torch.manual_seed(0)
    heads, latent, value = 12, 512, 128
    attn = torch.randn((rows, heads, latent), device="cuda", dtype=torch.bfloat16)
    # K-major w_vc: the bmm operand w_vc.transpose(1, 2) is contiguous [H, N, K].
    w_vc_t = (
        torch.randn((heads, value, latent), device="cuda", dtype=torch.bfloat16) * 0.05
    )
    out = torch.empty((rows, heads * value), device="cuda", dtype=torch.bfloat16)

    bmm(
        attn.transpose(0, 1),
        w_vc_t,
        out=out.view(rows, heads, value).transpose(0, 1),
    )

    expected = torch.einsum("mhk,hnk->mhn", attn.float(), w_vc_t.float())
    torch.testing.assert_close(
        out.view(rows, heads, value).float(), expected, atol=1e-3, rtol=_RTOL
    )


def test_value_projection_bmm_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    heads, latent, value = 12, 512, 128
    attn = torch.randn((64, heads, latent), device="cuda", dtype=torch.bfloat16)
    w_vc_t = (
        torch.randn((heads, value, latent), device="cuda", dtype=torch.bfloat16) * 0.05
    )
    out = torch.empty((64, heads, value), device="cuda", dtype=torch.bfloat16)

    def run(rows):
        bmm(attn[:rows].transpose(0, 1), w_vc_t, out=out[:rows].transpose(0, 1))
        expected = torch.einsum("mhk,hnk->mhn", attn[:rows].float(), w_vc_t.float())
        torch.testing.assert_close(out[:rows].float(), expected, atol=1e-3, rtol=_RTOL)

    for rows in (1, 2, 16, 17, 32, 33, 64):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (3, 5, 8, 9, 15, 24, 31, 40, 48, 61):
            run(rows)


@pytest.mark.parametrize("rows", [2, 4, 37, 128, 256])
def test_glm_indexer_key_projection_matches_reference(rows: int) -> None:
    # GLM-5.3's fused indexer wk + weights_proj: 160 rows over hidden 6144.
    torch.manual_seed(0)
    a = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((160, 6144), device="cuda", dtype=torch.bfloat16) * 0.02
    assert supports_gluon_mm_a16w16_decode_gfx950(rows, 160, 6144)
    out = _decode(a, b, torch.bfloat16)
    torch.testing.assert_close(out, torch.mm(a, b.T), atol=1e-3, rtol=_RTOL)


def test_grouped_bmm_without_a_config_matches_reference() -> None:
    torch.manual_seed(0)
    a = torch.randn((12, 4, 512), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((12, 512, 512), device="cuda", dtype=torch.bfloat16) * 0.05

    actual = bmm(a, b)

    expected = torch.bmm(a.float(), b.float().transpose(1, 2))
    torch.testing.assert_close(actual.float(), expected, atol=1e-3, rtol=_RTOL)


def _gated_value_operands(rows: int):
    """Attended latent, K-major w_vc [H, latent, value], and a column-slice gate."""
    heads, latent, value = 12, 512, 128
    attn = torch.randn((rows, heads, latent), device="cuda", dtype=torch.bfloat16)
    w_vc = (
        torch.randn((heads, value, latent), device="cuda", dtype=torch.bfloat16) * 0.05
    ).transpose(1, 2)
    # The model's gate is a column slice of the fused a-projection output.
    fused = torch.randn(
        (rows, 704 + heads * value), device="cuda", dtype=torch.bfloat16
    )
    return attn, w_vc, fused[:, 704:]


@pytest.mark.parametrize("rows", [1, 37, 64])
def test_grouped_decode_gemm_gate_matches_gemm_then_sigmoid_mul(rows: int) -> None:
    from tokenspeed_kernel.ops.activation.triton import sigmoid_mul

    torch.manual_seed(0)
    attn, w_vc, gate = _gated_value_operands(rows)
    weight = w_vc.transpose(1, 2)
    counters = torch.zeros(1, device="cuda", dtype=torch.int32)
    expected = torch.empty((rows, 12 * 128), device="cuda", dtype=torch.bfloat16)
    launch_gluon_grouped_mm_a16w16_decode_gfx950(
        attn, weight, counters, False, out=expected.view(rows, 12, 128)
    )
    sigmoid_mul(expected, gate)

    actual = torch.empty_like(expected)
    launch_gluon_grouped_mm_a16w16_decode_gfx950(
        attn,
        weight,
        counters,
        False,
        out=actual.view(rows, 12, 128),
        gate=gate.view(rows, 12, 128),
    )

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("rows", [1, 29, 64, 100])
def test_k_major_value_projection_matches_reference(rows: int, gated: bool) -> None:
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    torch.manual_seed(0)
    attn, w_vc, gate = _gated_value_operands(rows)
    gate = gate if gated else None

    out = mla_project_value(attn, w_vc, gate=gate)

    expected = torch.einsum("mhk,hkn->mhn", attn.float(), w_vc.float()).flatten(1)
    expected = expected.to(torch.bfloat16).float()
    if gated:
        expected = expected * torch.sigmoid(gate.float())
    torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=2**-6)


def test_k_major_value_projection_row_count_does_not_recompile() -> None:
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    torch.manual_seed(0)
    attn, w_vc, gate = _gated_value_operands(64)
    out = torch.empty((64, 12 * 128), device="cuda", dtype=torch.bfloat16)

    def run(rows):
        mla_project_value(attn[:rows], w_vc, gate=gate[:rows], out=out[:rows])

    for rows in (1, 2, 16, 17, 32, 33, 64):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (3, 5, 8, 9, 15, 24, 31, 40, 48, 61):
            run(rows)


def test_value_projection_warmup_compiles_every_row_bucket() -> None:
    """A startup prefill's gated value projection compiles every row bucket.

    The startup forward projects more rows than any grouped decode config
    (torch.bmm takes them), yet a short chunk or a mixed batch's extend rows
    take the grouped decode GEMM at any row count while serving. Those rows
    are sliced after other rows of the K3.1 buffers: attended latents
    ``[T, 12, 512]``, the gate a column slice of the 3808-wide packed
    projection, and the output rows. An odd row offset keeps every pointer
    16-byte aligned, so the warmed binaries serve them."""
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    torch.manual_seed(0)
    heads, latent, value, offset = 12, 512, 128, 3
    total = offset + 128
    attn = torch.randn((total, heads, latent), device="cuda", dtype=torch.bfloat16)
    w_vc = (
        torch.randn((heads, value, latent), device="cuda", dtype=torch.bfloat16) * 0.05
    ).transpose(1, 2)
    packed = torch.randn((total, 3808), device="cuda", dtype=torch.bfloat16)
    gate = packed[:, 2112 : 2112 + heads * value]
    out = torch.empty((total, heads * value), device="cuda", dtype=torch.bfloat16)

    def project(start, rows):
        rows_out = out[start : start + rows]
        mla_project_value(
            attn[start : start + rows],
            w_vc,
            gate=gate[start : start + rows],
            out=rows_out,
        )
        return rows_out

    def warm():
        with kernel_warmup(enabled=True):
            project(0, 100)

    def run(rows):
        got = project(offset, rows)
        expected = torch.einsum(
            "mhk,hkn->mhn", attn[offset : offset + rows].float(), w_vc.float()
        ).flatten(1)
        expected = expected.to(torch.bfloat16).float() * torch.sigmoid(
            gate[offset : offset + rows].float()
        )
        torch.testing.assert_close(got.float(), expected, atol=1e-3, rtol=2**-6)

    assert_warmup_covers(
        (gluon_mm_a16w16_medium_gfx950,), warm, run, (1, 7, 16, 17, 31, 33, 64)
    )


def test_absorbed_query_bmm_warmup_compiles_every_row_bucket() -> None:
    """A warm-up absorption at one row count compiles every bucket's binary."""
    torch.manual_seed(0)
    q_nope, w_kc_t, query = _absorbed_query_operands(64)

    def absorb(rows):
        bmm(q_nope[:, :rows], w_kc_t, out=query[:rows, :, :512].transpose(0, 1))

    def warm():
        with kernel_warmup(enabled=True):
            absorb(2)

    assert_warmup_covers(
        (gluon_mm_a16w16_medium_gfx950,), warm, absorb, (1, 5, 16, 17, 33, 64)
    )


def test_grouped_decode_gemm_splitk_writes_strided_out() -> None:
    torch.manual_seed(0)
    m, g, n, k = 8, 2, 1024, 4096
    x = torch.randn((m, g, k), device="cuda", dtype=torch.bfloat16) * 0.25
    weight = torch.randn((g, n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    backing = torch.full((m, g, n + 64), 7.0, device="cuda", dtype=torch.bfloat16)
    out = backing[..., :n]
    counters = zeroed_state(
        gluon_grouped_mm_a16w16_decode_num_counters_gfx950(m, g, n, k),
        dtype=torch.int32,
        device=x.device,
    )

    launch_gluon_grouped_mm_a16w16_decode_gfx950(x, weight, counters, False, out=out)

    expected = torch.einsum("mgk,gnk->mgn", x.float(), weight.float())
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=_RTOL)
    assert torch.all(backing[..., n:] == 7.0)


def _quantize_group32_ue8m0(values: torch.Tensor):
    """Return group-32 E4M3 codes and UE8M0 exponents of BF16 rows.

    The quantizing epilogue computes them this way (amax floored at 1e-4).
    """
    groups = values.float().view(values.shape[0], -1, 32)
    amax = groups.abs().amax(-1).clamp_min(1.0e-4)
    bits = (amax * torch.tensor(1.0 / 448.0)).view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    inverse = 1.0 / (exponent << 23).view(torch.float32)
    codes = (groups * inverse.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes.view(values.shape), exponent.to(torch.uint8)


@pytest.mark.parametrize("rows", [129, 192, 256, 300, 384, 512, 768])
def test_grouped_wo_a_decode_above_128_rows(rows: int) -> None:
    # V4.1 wo_a at TP4: 2 groups of [1024, 4096], verify rows of 22-128 requests.
    torch.manual_seed(rows)
    m, g, n, k = rows, 2, 1024, 4096
    x = torch.randn((m, g, k), device="cuda", dtype=torch.bfloat16) * 0.25
    weight = torch.randn((g, n, k), device="cuda", dtype=torch.bfloat16) * 0.02
    counters = zeroed_state(
        max(1, gluon_grouped_mm_a16w16_decode_num_counters_gfx950(m, g, n, k)),
        dtype=torch.int32,
        device=x.device,
    )

    out = launch_gluon_grouped_mm_a16w16_decode_gfx950(x, weight, counters, False)
    codes, scales = launch_gluon_grouped_mm_a16w16_decode_gfx950(
        x, weight, counters, True
    )

    expected = torch.einsum("mgk,gnk->mgn", x.float(), weight.float())
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=_RTOL)
    # The epilogue quantizes the same tile's BF16 result.
    want_codes, want_scales = _quantize_group32_ue8m0(out.view(m, g * n))
    assert torch.equal(
        codes.view(m, g * n).view(torch.uint8), want_codes.view(torch.uint8)
    )
    assert torch.equal(scales, want_scales)


def test_qwen38_decode_row_count_does_not_recompile() -> None:
    torch.manual_seed(0)
    n, k = 512, 2560
    a = torch.randn((64, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25

    def run(rows):
        out = _decode(a[:rows], b, torch.bfloat16)
        torch.testing.assert_close(out, torch.mm(a[:rows], b.T), atol=1e-4, rtol=_RTOL)

    for rows in (3, 4, 5, 8, 9, 16, 17, 32, 33, 64):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (2, 6, 7, 12, 14, 20, 27, 40, 48, 61):
            run(rows)


# A long-N decode projection and a split-K long-K one, at ragged rows.
_DECODE_SHAPES = [(8192, 1024), (512, 8192)]


@pytest.mark.parametrize("n,k", _DECODE_SHAPES)
# 24-64 rows are speculative verify batches of 3-8 requests.
@pytest.mark.parametrize("m", [2, 16, 24, 33, 64])
def test_decode_gemm_is_selected_and_matches_reference(m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    assert supports_gluon_mm_a16w16_decode_gfx950(m, n, k)
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    for _ in range(2):
        a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
        out = _decode(a, b, torch.bfloat16)
        torch.testing.assert_close(out, torch.mm(a, b.T), atol=1e-4, rtol=_RTOL)
        # gemm.mm hands the rows to the same kernel.
        assert torch.equal(mm(a, b), out)


def test_decode_gemm_serves_muse_pre_expert_verify_rows() -> None:
    # Speculative verify sends 65-172 rows (9-21 requests of eight) through the
    # Muse TP8 pre-expert projection; the 128- and 256-row buckets take them,
    # with rows a runtime argument inside each bucket.
    torch.manual_seed(0)
    n, k = 512, 8192
    a = torch.randn((256, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25

    def run(rows):
        assert supports_gluon_mm_a16w16_decode_gfx950(rows, n, k)
        out = _decode(a[:rows], b, torch.bfloat16)
        torch.testing.assert_close(out, torch.mm(a[:rows], b.T), atol=1e-4, rtol=_RTOL)
        assert torch.equal(mm(a[:rows], b), out)

    # Warm both integer classes (divisible by 16 or not) of each bucket.
    for rows in (65, 128, 129, 256):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (72, 100, 172, 200):
            run(rows)


def test_decode_gemm_serves_muse_tp4_pre_expert_rows() -> None:
    # The Muse TP4 pre-expert projection takes the decode GEMM at 9-32 rows;
    # fewer rows and 33 rows and up do not take it.
    torch.manual_seed(0)
    n, k = 1024, 8192
    for rows in (1, 2, 8, 33, 64, 128, 256):
        assert not supports_gluon_mm_a16w16_decode_gfx950(rows, n, k)
    a = torch.randn((32, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    reference = a.double() @ b.double().T

    def run(rows):
        assert supports_gluon_mm_a16w16_decode_gfx950(rows, n, k)
        out = _decode(a[:rows], b, torch.bfloat16)
        # One BF16 rounding of an FP32 accumulation over K = 8192.
        error = (out.double() - reference[:rows]).norm() / reference[:rows].norm()
        assert error < 4e-3, (rows, error.item())
        assert torch.equal(mm(a[:rows], b), out)
        return out

    # A row's bits do not depend on the batch's row count inside a bucket:
    # the bucket's tile and split are fixed and rows do not mix.
    for rows in ((9, 12, 16), (17, 24, 32)):
        outs = [run(m) for m in rows]
        for out in outs[1:]:
            assert torch.equal(out[: rows[0]], outs[0])
    # Each bucket compiles once per integer class (divisible by 16 or not).
    for rows in (9, 16, 17, 32):
        run(rows)
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for rows in (10, 15, 20, 31):
            run(rows)


def test_mm_warmup_compiles_the_decode_gemm_for_every_row_count() -> None:
    """A warm-up mm on a weight compiles every decode GEMM config it has.

    The Muse TP4 pre-expert projection takes the decode GEMM only at 9-32
    rows, with another config from 17 rows. A warm-up GEMM at 2 rows, which
    the decode GEMM does not take, still compiles both, so a startup that never
    runs 17 rows compiles nothing of it while serving."""
    torch.manual_seed(0)
    n, k = 1024, 8192
    a = torch.randn((32, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    assert not supports_gluon_mm_a16w16_decode_gfx950(2, n, k)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(a[:2], b)

    assert_warmup_covers(
        (gluon_mm_a16w16_medium_gfx950,),
        warm,
        lambda rows: mm(a[:rows], b),
        range(2, 33),
    )


def test_medium_coalesced_store_masks_strided_out() -> None:
    # 128x128 medium tiles store through the coalesced row layout; a padded
    # row stride must stay inside the output view.
    torch.manual_seed(0)
    m, n, k = 768, 3584, 7168
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.25
    backing = torch.full((m, n + 8), 7.0, device="cuda", dtype=torch.bfloat16)
    out = backing[:, :n]

    actual = launch_gluon_mm_a16w16_medium_gfx950(a, b, torch.bfloat16, out=out)

    assert actual is out
    torch.testing.assert_close(out, torch.mm(a, b.T), atol=1e-2, rtol=_RTOL)
    assert torch.all(backing[:, n:] == 7.0)


@pytest.mark.parametrize("m", [9, 13, 16])
def test_column_shard_equals_the_replicated_decode_gemm_columns(m: int) -> None:
    """Each 1024-column shard of the [8192, 4096] decode GEMM is bitwise its columns."""
    torch.manual_seed(60 + m)
    a = torch.randn((m, 4096), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((8192, 4096), device="cuda", dtype=torch.bfloat16) * 0.25
    assert supports_gluon_mm_a16w16_column_shard_gfx950(m, 8192, 1024, 4096)
    full = launch_gluon_mm_a16w16_decode_gfx950(
        a, b, torch.bfloat16, counters=torch.zeros(1, dtype=torch.int32, device="cuda")
    )
    for shard in (0, 5):
        out = torch.empty(m, 1024, dtype=torch.bfloat16, device="cuda")
        launch_gluon_mm_a16w16_column_shard_gfx950(
            a, b[shard * 1024 : (shard + 1) * 1024], out
        )
        assert torch.equal(out, full[:, shard * 1024 : (shard + 1) * 1024]), shard


def test_column_shard_row_count_does_not_recompile() -> None:
    torch.manual_seed(77)
    a = torch.randn((16, 4096), device="cuda", dtype=torch.bfloat16) * 0.25
    b = torch.randn((1024, 4096), device="cuda", dtype=torch.bfloat16) * 0.25
    out = torch.empty(16, 1024, dtype=torch.bfloat16, device="cuda")
    # One warm-up per integer specialization class of the row count (16 is
    # divisible by 16, 9 is not); every other row count reuses one of them.
    for m in (9, 16):
        launch_gluon_mm_a16w16_column_shard_gfx950(a[:m].contiguous(), b, out[:m])
    with assert_no_triton_compile(gluon_mm_a16w16_medium_gfx950):
        for m in range(9, 17):
            launch_gluon_mm_a16w16_column_shard_gfx950(a[:m].contiguous(), b, out[:m])


# A shape the skinny GEMM takes, its measured row range, and rows on both
# sides of the row-tile boundary and at the ends of each tile.
_SKINNY_N, _SKINNY_K = 1024, 8192
_SKINNY_FIRST_M, _SKINNY_LAST_M = 33, 160
_SKINNY_ROWS = [33, 48, 63, 64, 65, 96, 127, 128, 129, 136, 160]


def _skinny_problem(rows: int = _SKINNY_LAST_M):
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(
        (rows, _SKINNY_K), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    weight = 0.02 * torch.randn(
        (_SKINNY_N, _SKINNY_K), device="cuda", generator=generator
    )
    return a, weight.to(torch.bfloat16)


def _skinny(a, weight, out=None):
    return launch_gluon_mm_a16w16_skinny_gfx950(a, weight, out=out)


def _off_by_one(rows: int, columns: int) -> torch.Tensor:
    """A contiguous BF16 ``[rows, columns]`` view one element into a buffer.

    Legal GEMM input that is not 16-byte aligned."""
    flat = torch.zeros(rows * columns + 8, dtype=torch.bfloat16, device="cuda")
    view = flat[1 : 1 + rows * columns].view(rows, columns)
    assert view.is_contiguous() and view.data_ptr() % 16
    return view


# Both ends of each row tile and both sides of the boundary between them.
@pytest.mark.parametrize("m", [33, 63, 64, 65, 127, 128])
def test_skinny_gemm_rounds_the_exact_product_once(m: int):
    """With small integer inputs the result is the BF16-rounded FP64 product.

    Every FP32 partial sum is exact (at most 8192 * 64 < 2**24), so the only
    rounding is the final one to BF16, and the bits match exactly."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, _SKINNY_K), device="cuda", generator=generator)
    weight = torch.randint(
        -8, 9, (_SKINNY_N, _SKINNY_K), device="cuda", generator=generator
    )
    actual = _skinny(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    # Most outputs need the rounding: the check is not of representable sums.
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


# One row count per row tile; the exact-product test above covers the rest.
@pytest.mark.parametrize("m", [33, 128])
def test_skinny_gemm_matches_fp64_reference(m: int):
    a, weight = _skinny_problem()
    a = a[:m].contiguous()
    actual = _skinny(a, weight)
    expected = a.double() @ weight.double().T
    # One rounding to BF16, 8 significant bits: at most half a step, 2**-8
    # relative. _ATOL only covers FP32 accumulation noise on near-zero
    # outputs.
    torch.testing.assert_close(actual.double(), expected, atol=_ATOL, rtol=2**-8)


def test_skinny_gemm_rows_do_not_depend_on_the_batch():
    """A row has the same bits with any other rows and in either row tile.

    The K split and summation order never depend on M."""
    a, weight = _skinny_problem()

    def run(rows: torch.Tensor) -> torch.Tensor:
        return _skinny(rows.contiguous(), weight).view(torch.int16)

    full = run(a)
    for m in _SKINNY_ROWS:
        assert torch.equal(run(a[:m]), full[:m]), f"rows differ at M={m}"
    # The first 33 rows at another position of a launch in the other tile.
    shifted = run(torch.cat((a[60:100], a[:33])))
    assert torch.equal(shifted[40:], full[:33])
    assert torch.equal(run(a), full), "repeat launch differs"


@pytest.mark.parametrize("m", [33, 127])
def test_skinny_gemm_writes_only_its_rows(m: int):
    """Rows of the destination's buffer below row M keep their bits.

    The row tile and the reduce programs are taller than M."""
    a, weight = _skinny_problem(rows=m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full(
        (_SKINNY_LAST_M + 16, _SKINNY_N), guard, dtype=torch.int16, device="cuda"
    ).view(torch.bfloat16)
    result = _skinny(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(
        buffer[:m].view(torch.int16), _skinny(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


# Rows past the largest row tile: one more row, served counts (8 x running
# requests), the last rows before Muse's owned-rows layout, and a full second tile.
_SKINNY_WIDE_ROWS = [129, 136, 160, 192, 199, 255, 256]


@pytest.fixture
def wide_skinny(monkeypatch):
    """Let the (1024, 8192) skinny config take up to SKINNY_MAX_M rows.

    The served entry ends at 160; this also covers 161-256, a full second
    row tile."""
    key = (_SKINNY_N, _SKINNY_K)
    config = skinny_module._SKINNY_CONFIGS[key]
    monkeypatch.setitem(
        skinny_module._SKINNY_CONFIGS,
        key,
        config._replace(last_m=skinny_module.SKINNY_MAX_M),
    )


@pytest.mark.parametrize("m", _SKINNY_WIDE_ROWS)
def test_skinny_gemm_rounds_the_exact_product_once_past_one_row_tile(
    wide_skinny, m: int
):
    """As the one-tile test: every partial sum is exact, one BF16 rounding."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randint(-8, 9, (m, _SKINNY_K), device="cuda", generator=generator)
    weight = torch.randint(
        -8, 9, (_SKINNY_N, _SKINNY_K), device="cuda", generator=generator
    )
    actual = _skinny(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    expected = (a.double() @ weight.double().T).to(torch.bfloat16)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_skinny_gemm_rows_do_not_depend_on_the_row_tile(wide_skinny):
    """A row has the same bits in either row tile and in a one-tile launch.

    The K split and its summation order never depend on M or the row tile."""
    a, weight = _skinny_problem(rows=skinny_module.SKINNY_MAX_M)

    def run(rows: torch.Tensor) -> torch.Tensor:
        return _skinny(rows.contiguous(), weight).view(torch.int16)

    full = run(a)
    assert torch.equal(full[:128], run(a[:128]))
    assert torch.equal(full[128:], run(a[128:]))
    for m in _SKINNY_WIDE_ROWS:
        assert torch.equal(run(a[:m]), full[:m]), f"rows differ at M={m}"


@pytest.mark.parametrize("m", [136, 199])
def test_skinny_gemm_writes_only_its_rows_past_one_row_tile(wide_skinny, m: int):
    a, weight = _skinny_problem(rows=m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full(
        (skinny_module.SKINNY_MAX_M + 16, _SKINNY_N),
        guard,
        dtype=torch.int16,
        device="cuda",
    ).view(torch.bfloat16)
    _skinny(a, weight, out=buffer[:m])
    assert torch.equal(
        buffer[:m].view(torch.int16), _skinny(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_skinny_gemm_row_count_past_one_row_tile_does_not_recompile(wide_skinny):
    """M and the row-tile count are runtime.

    Rows 129-256 reuse the 128-row tile's binary."""
    a, weight = _skinny_problem(rows=skinny_module.SKINNY_MAX_M)
    _skinny(a[:129].contiguous(), weight)
    with assert_no_triton_compile(gluon_mm_a16w16_skinny_gfx950):
        for m in range(130, skinny_module.SKINNY_MAX_M + 1, 7):
            _skinny(a[:m].contiguous(), weight)


def test_skinny_partials_shape_stays_out_of_the_public_gemm():
    # Another model's output projection has the shape of the partials-only
    # config; gemm.mm must keep the kernel measured for it.
    n, k = 2048, 4096
    assert skinny_module.supports_gluon_mm_a16w16_skinny_parts_gfx950(64, n, k)
    a = torch.randn((64, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    assert not supports_gluon_mm_a16w16_skinny_gfx950(64, n, k)
    with pytest.raises(ValueError, match="no config"):
        _skinny(a, weight)


def test_skinny_gemm_refuses_strided_and_unaligned_tensors():
    a, weight = _skinny_problem(rows=96)
    wide = torch.empty((48, _SKINNY_N + 64), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="contiguous inputs"):
        _skinny(a[::2], weight)
    with pytest.raises(ValueError, match="contiguous"):
        _skinny(a[:48].contiguous(), weight, out=wide[:, :_SKINNY_N])

    # The direct-to-LDS loads and the kernels' stated alignment need 16
    # bytes: a direct launch on an offset view is refused.
    with pytest.raises(ValueError, match="aligned activation"):
        _skinny(_off_by_one(48, _SKINNY_K), weight)
    with pytest.raises(ValueError, match="aligned output"):
        _skinny(a[:48].contiguous(), weight, out=_off_by_one(48, _SKINNY_N))


def test_mm_declines_the_skinny_gemm_for_offset_views():
    """An activation or output that is not 16-byte aligned is legal mm input.

    Selection declines the skinny GEMM through its alignment traits, and mm
    takes the path it takes without that kernel, here Torch's GEMM."""
    m = 48
    a, weight = _skinny_problem(rows=m)
    kernels = (gluon_mm_a16w16_skinny_gfx950, gluon_mm_a16w16_skinny_reduce_gfx950)
    shifted = _off_by_one(m, _SKINNY_K)
    shifted.copy_(a)
    shifted_out = _off_by_one(m, _SKINNY_N)
    dtypes = (torch.bfloat16, torch.bfloat16)

    def select(operands_aligned: bool, out_aligned: bool) -> str:
        return _select_mv(
            m,
            _SKINNY_N,
            _SKINNY_K,
            True,
            *dtypes,
            False,
            operands_aligned,
            out_aligned,
        ).__name__

    assert select(True, True) == "gluon_mm_a16w16_skinny_gfx950"
    assert _use_mv(a, weight, None)
    for operands_aligned, out_aligned in ((False, True), (True, False)):
        assert select(operands_aligned, out_aligned) == "torch_decode_gemv"
    assert not _use_mv(shifted, weight, None)
    assert not _use_mv(a, weight, shifted_out)

    expected = torch.mm(a, weight.T).view(torch.int16)
    for kernel in kernels:
        kernel.device_caches.clear()
    assert torch.equal(mm(shifted, weight).view(torch.int16), expected)
    mm(a, weight, out=shifted_out)
    assert torch.equal(shifted_out.view(torch.int16), expected)
    # A direct mv selects with the same traits.
    assert torch.equal(mv(shifted, weight).view(torch.int16), expected)
    shifted_out.zero_()
    mv(a, weight, out=shifted_out)
    assert torch.equal(shifted_out.view(torch.int16), expected)
    # No call launched the skinny GEMM: it has no binary.
    assert not any(compiled_kernels(kernel) for kernel in kernels)


def test_skinny_reduce_loads_every_split_sixteen_bytes_wide():
    """Each reduce buffer load is 16 bytes a lane (four FP32 partials).

    The reduce states the alignment of the first split's base; the other
    splits sit at constant offsets from it, so no load of the binary is split
    into narrower loads."""
    a, weight = _skinny_problem(rows=_SKINNY_FIRST_M)
    gluon_mm_a16w16_skinny_reduce_gfx950.device_caches.clear()
    _skinny(a, weight)
    (binary,) = compiled_kernels(gluon_mm_a16w16_skinny_reduce_gfx950)
    loads = re.findall(r"^\s*(buffer_load_\w+)", binary.asm["amdgcn"], re.M)
    assert loads and set(loads) == {"buffer_load_dwordx4"}


def test_skinny_gemm_warmup_compiles_every_binary_from_any_row_count():
    """A GEMM on the weight inside kernel_warmup compiles every skinny binary.

    Startup warmup need not run a row count the skinny GEMM takes: that GEMM
    compiles both row tiles and the reduce, and then no row count of the
    measured range compiles either kernel."""
    a, weight = _skinny_problem()
    kernels = (gluon_mm_a16w16_skinny_gfx950, gluon_mm_a16w16_skinny_reduce_gfx950)
    below = a[: _SKINNY_FIRST_M - 1].contiguous()
    assert not supports_gluon_mm_a16w16_skinny_gfx950(
        below.shape[0], _SKINNY_N, _SKINNY_K
    )

    # Outside warmup the same GEMM compiles nothing of the skinny GEMM.
    for kernel in kernels:
        kernel.device_caches.clear()
    mm(below, weight)
    assert not any(compiled_kernels(kernel) for kernel in kernels)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(below, weight)

    # Nor does the hook inside warmup while the stream is capturing a graph.
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), kernel_warmup(enabled=True):
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            warm_gluon_mm_a16w16_skinny(below, weight)
    stream.synchronize()
    assert not any(compiled_kernels(kernel) for kernel in kernels)

    assert_warmup_covers(
        kernels,
        warm,
        lambda m: _skinny(a[:m].contiguous(), weight),
        range(_SKINNY_FIRST_M, _SKINNY_LAST_M + 1),
    )
    assert len(compiled_kernels(gluon_mm_a16w16_skinny_gfx950)) == 2
    assert len(compiled_kernels(gluon_mm_a16w16_skinny_reduce_gfx950)) == 1


def test_skinny_gemm_binaries_do_not_depend_on_where_the_tensors_live():
    """Startup's binaries serve views deep into storages over 2 GB.

    Triton keys a binary on a tensor's 16-byte alignment and, on AMD, on
    whether its storage fits in 2 GB. The skinny GEMM specializes no pointer,
    so the binaries startup compiled from small fresh tensors serve an
    activation and an output that are views deep into such storages."""
    a, weight = _skinny_problem()
    kernels = (gluon_mm_a16w16_skinny_gfx950, gluon_mm_a16w16_skinny_reduce_gfx950)
    below = a[: _SKINNY_FIRST_M - 1].contiguous()

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(below, weight)

    over_2gb = 2**31 + 2**20
    a_rows = over_2gb // (2 * _SKINNY_K) + _SKINNY_LAST_M
    out_rows = over_2gb // (2 * _SKINNY_N) + _SKINNY_LAST_M
    a_arena = torch.empty((a_rows, _SKINNY_K), dtype=torch.bfloat16, device="cuda")
    out_arena = torch.empty((out_rows, _SKINNY_N), dtype=torch.bfloat16, device="cuda")
    assert a_arena.untyped_storage().size() > 2**31
    assert out_arena.untyped_storage().size() > 2**31

    def run(m: int) -> None:
        # The last rows of each arena: past 2 GB from its base.
        x = a_arena[a_rows - m :]
        x.copy_(a[:m])
        out = out_arena[out_rows - m :]
        _skinny(x, weight, out=out)
        expected = _skinny(a[:m].contiguous(), weight)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))

    assert_warmup_covers(kernels, warm, run, _SKINNY_ROWS)
    assert len(compiled_kernels(gluon_mm_a16w16_skinny_gfx950)) == 2
    assert len(compiled_kernels(gluon_mm_a16w16_skinny_reduce_gfx950)) == 1


@pytest.mark.parametrize("m", [33, 128])
def test_skinny_gemm_replays_in_a_captured_graph(m: int):
    """A captured launch pair reads its inputs and scratch at replay."""
    a, weight = _skinny_problem(rows=m)
    out = torch.empty((m, weight.shape[0]), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _skinny(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _skinny(a, weight, out=out)
    stream.synchronize()
    for _ in range(3):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        expected = _skinny(a, weight)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    ("m", "selected"),
    [
        (_SKINNY_FIRST_M - 1, False),
        (_SKINNY_FIRST_M, True),
        (_SKINNY_LAST_M, True),
        (_SKINNY_LAST_M + 1, False),
    ],
)
def test_mm_selects_the_skinny_gemm_in_its_measured_row_range(m: int, selected: bool):
    """Selection reads only the row count, whatever the forward."""
    assert supports_gluon_mm_a16w16_skinny_gfx950(m, _SKINNY_N, _SKINNY_K) == selected
    name = _select_mv(
        m,
        _SKINNY_N,
        _SKINNY_K,
        True,
        torch.bfloat16,
        torch.bfloat16,
        False,
        True,
        True,
    ).__name__
    assert (name == "gluon_mm_a16w16_skinny_gfx950") == selected
    if selected:
        a, weight = _skinny_problem(rows=m)
        out = torch.empty((m, _SKINNY_N), dtype=torch.bfloat16, device="cuda")
        mm(a, weight, out=out)
        assert torch.equal(out.view(torch.int16), _skinny(a, weight).view(torch.int16))


@pytest.mark.parametrize(
    ("m", "kernel"),
    [
        (8, None),
        (9, "gluon_mm_a16w16_decode_gfx950"),
        (32, "gluon_mm_a16w16_decode_gfx950"),
        (_SKINNY_FIRST_M, "gluon_mm_a16w16_skinny_gfx950"),
        (_SKINNY_LAST_M, "gluon_mm_a16w16_skinny_gfx950"),
        (_SKINNY_LAST_M + 1, None),
    ],
)
def test_tp4_pre_expert_projection_selects_by_row_count(m: int, kernel: str | None):
    """The Muse TP4 pre-expert projection's kernels by row count.

    In any mm call it takes the decode GEMM at 9-32 rows and the skinny GEMM
    at 33-160 rows; outside those rows mm selects neither."""
    name = _select_mv(
        m, _SKINNY_N, _SKINNY_K, True, torch.bfloat16, torch.bfloat16, False, True, True
    ).__name__
    if kernel is None:
        assert name not in (
            "gluon_mm_a16w16_decode_gfx950",
            "gluon_mm_a16w16_skinny_gfx950",
        )
        return
    assert name == kernel
    a, weight = _skinny_problem(rows=m)
    expected = (
        _skinny(a, weight)
        if kernel == "gluon_mm_a16w16_skinny_gfx950"
        else _decode(a, weight, torch.bfloat16)
    )
    assert torch.equal(mm(a, weight).view(torch.int16), expected.view(torch.int16))


# The pipelined GEMM's measured shapes: the Qwen3.8 MoE router at 65-320
# rows (ragged row tiles and both ends), and the LM head at 49-64 rows.
_ROUTER_N, _ROUTER_K = 512, 2560
_ROUTER_ROWS = [65, 100, 193, 256, 320]
_LM_HEAD_N, _LM_HEAD_K = 248320, 2560


def _pipelined_problem(n: int, k: int, rows: int):
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda", generator=generator)
    weight = 0.02 * torch.randn((n, k), device="cuda", generator=generator)
    return a, weight.to(torch.bfloat16)


def _pipelined(a, weight, out=None):
    return launch_gluon_mm_a16w16_pipelined_gfx950(a, weight, out=out)


@pytest.mark.parametrize("m", _ROUTER_ROWS)
def test_pipelined_gemm_rounds_the_exact_product_once(m: int):
    """With small integer inputs the result is the BF16-rounded FP64 product.

    Every FP32 partial sum is exact (at most 2560 * 64 < 2**24), so the only
    rounding is the final one to BF16, and the bits match exactly."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (m, _ROUTER_K), device="cuda", generator=generator)
    weight = torch.randint(
        -8, 9, (_ROUTER_N, _ROUTER_K), device="cuda", generator=generator
    )
    actual = _pipelined(a.to(torch.bfloat16), weight.to(torch.bfloat16))
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16)
    assert int((expected.double() != exact).sum()) > exact.numel() // 2
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "n,k,m",
    [(_ROUTER_N, _ROUTER_K, m) for m in _ROUTER_ROWS]
    + [(_LM_HEAD_N, _LM_HEAD_K, 49), (_LM_HEAD_N, _LM_HEAD_K, 64)],
)
def test_pipelined_gemm_matches_fp64_reference(n: int, k: int, m: int):
    a, weight = _pipelined_problem(n, k, m)
    actual = _pipelined(a, weight)
    expected = a.double() @ weight.double().T
    # One rounding to BF16: at most half a step, 2**-8 relative.
    torch.testing.assert_close(actual.double(), expected, atol=_ATOL, rtol=2**-8)


def test_pipelined_gemm_rows_do_not_depend_on_the_batch():
    """A row has the same bits with any other rows and in any row tile."""
    a, weight = _pipelined_problem(_ROUTER_N, _ROUTER_K, 320)

    def run(rows: torch.Tensor) -> torch.Tensor:
        return _pipelined(rows.contiguous(), weight).view(torch.int16)

    full = run(a)
    for m in _ROUTER_ROWS:
        assert torch.equal(run(a[:m]), full[:m]), f"rows differ at M={m}"
    # The first 65 rows at an offset that is not a multiple of the row tile.
    shifted = run(torch.cat((a[200:207], a[:65])))
    assert torch.equal(shifted[7:], full[:65])


@pytest.mark.parametrize("m", [65, 100])
def test_pipelined_gemm_writes_only_its_rows(m: int):
    """Rows of the destination's buffer past row M keep their bits."""
    a, weight = _pipelined_problem(_ROUTER_N, _ROUTER_K, m)
    guard = 0x7FC1  # a NaN no product yields
    buffer = torch.full(
        (m + 40, _ROUTER_N), guard, dtype=torch.int16, device="cuda"
    ).view(torch.bfloat16)
    result = _pipelined(a, weight, out=buffer[:m])
    assert result.data_ptr() == buffer.data_ptr()
    assert torch.equal(
        buffer[:m].view(torch.int16), _pipelined(a, weight).view(torch.int16)
    )
    assert bool((buffer[m:].view(torch.int16) == guard).all())


def test_pipelined_gemm_refuses_strided_and_unaligned_tensors():
    a, weight = _pipelined_problem(_ROUTER_N, _ROUTER_K, 192)
    with pytest.raises(ValueError, match="contiguous inputs"):
        _pipelined(a[::2], weight)
    with pytest.raises(ValueError, match="aligned activation"):
        _pipelined(_off_by_one(96, _ROUTER_K).copy_(a[:96]), weight)
    with pytest.raises(ValueError, match="aligned output"):
        _pipelined(a[:96].contiguous(), weight, out=_off_by_one(96, _ROUTER_N))
    with pytest.raises(ValueError, match="no config"):
        _pipelined(a[:64].contiguous(), weight)


def test_mm_declines_the_pipelined_gemm_for_offset_views():
    """Selection declines the pipelined GEMM for an activation that is not
    16-byte aligned, and mm takes Torch's GEMM instead."""
    m = 128
    a, weight = _pipelined_problem(_ROUTER_N, _ROUTER_K, m)
    shifted = _off_by_one(m, _ROUTER_K)
    shifted.copy_(a)
    gluon_mm_a16w16_pipelined_gfx950.device_caches.clear()
    assert _use_mv(a, weight, None)
    assert not _use_mv(shifted, weight, None)
    expected = torch.mm(a, weight.T).view(torch.int16)
    assert torch.equal(mm(shifted, weight).view(torch.int16), expected)
    assert not compiled_kernels(gluon_mm_a16w16_pipelined_gfx950)


def test_pipelined_gemm_warmup_compiles_its_binary_from_any_row_count():
    """A GEMM on the weight inside kernel_warmup compiles the one binary.

    Warmup need not run a row count the pipelined GEMM takes; afterwards no
    row count of the measured range compiles, and views deep into storages
    over 2 GB (Triton keys pointers on that on AMD) reuse the binary."""
    a, weight = _pipelined_problem(_ROUTER_N, _ROUTER_K, 320)
    below = a[:16].contiguous()

    # Outside warmup, and inside it while capturing, nothing compiles.
    gluon_mm_a16w16_pipelined_gfx950.device_caches.clear()
    mm(below, weight)
    assert not compiled_kernels(gluon_mm_a16w16_pipelined_gfx950)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), kernel_warmup(enabled=True):
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            warm_gluon_mm_a16w16_pipelined(below, weight)
    stream.synchronize()
    assert not compiled_kernels(gluon_mm_a16w16_pipelined_gfx950)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            mm(below, weight)

    over_2gb = 2**31 + 2**20
    a_rows = over_2gb // (2 * _ROUTER_K) + 320
    a_arena = torch.empty((a_rows, _ROUTER_K), dtype=torch.bfloat16, device="cuda")

    def run(m: int) -> None:
        out = mm(a[:m].contiguous(), weight)
        x = a_arena[a_rows - m :]
        x.copy_(a[:m])
        assert torch.equal(mm(x, weight).view(torch.int16), out.view(torch.int16))

    assert_warmup_covers(
        (gluon_mm_a16w16_pipelined_gfx950,), warm, run, range(65, 321, 17)
    )
    assert len(compiled_kernels(gluon_mm_a16w16_pipelined_gfx950)) == 1


def test_pipelined_gemm_replays_in_a_captured_graph():
    a, weight = _pipelined_problem(_ROUTER_N, _ROUTER_K, 256)
    out = torch.empty((256, _ROUTER_N), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _pipelined(a, weight, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _pipelined(a, weight, out=out)
    stream.synchronize()
    for _ in range(3):
        a.copy_(torch.randn_like(a))
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(
            out.view(torch.int16), _pipelined(a, weight).view(torch.int16)
        )


@pytest.mark.parametrize(
    ("n", "k", "m", "kernel"),
    [
        (_ROUTER_N, _ROUTER_K, 4, "gluon_gemv_a16w16_gfx950"),
        (_ROUTER_N, _ROUTER_K, 64, "gluon_mm_a16w16_decode_gfx950"),
        (_ROUTER_N, _ROUTER_K, 65, "gluon_mm_a16w16_pipelined_gfx950"),
        (_ROUTER_N, _ROUTER_K, 320, "gluon_mm_a16w16_pipelined_gfx950"),
        (_ROUTER_N, _ROUTER_K, 321, "torch_decode_gemv"),
        (_LM_HEAD_N, _LM_HEAD_K, 48, "torch_decode_gemv"),
        (_LM_HEAD_N, _LM_HEAD_K, 49, "gluon_mm_a16w16_pipelined_gfx950"),
        (_LM_HEAD_N, _LM_HEAD_K, 64, "gluon_mm_a16w16_pipelined_gfx950"),
        (_LM_HEAD_N, _LM_HEAD_K, 65, "torch_decode_gemv"),
    ],
)
def test_qwen38_router_and_lm_head_select_by_row_count(
    n: int, k: int, m: int, kernel: str
):
    """Selection reads only the row count, whatever the forward."""
    assert supports_gluon_mm_a16w16_pipelined_gfx950(m, n, k) == (
        kernel == "gluon_mm_a16w16_pipelined_gfx950"
    )
    name = _select_mv(
        m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
    ).__name__
    assert name == kernel


# GLM-5.3-Flash TP4 projections at 17-64 rows (speculative verify of 3-10
# requests of six rows): the KDA fused q|k|v|beta|f_a|g_a projection takes the
# decode GEMM (17-32 rows, 33-48 in one tile with a row tail, 49-64), the KDA
# o_proj the pipelined GEMM (two row ranges with their own configs), and the
# MoE router gate and the DSA indexer's [wk; weights_proj] and KPool
# compression gate the decode GEMM's derived configs.
_GLM53_KDA_QKV = (6416, 4096)
_GLM53_KDA_O = (4096, 2048)
_GLM53_DERIVED = [(288, 4096), (160, 4096), (128, 4096)]
_GLM53_ROWS = (17, 24, 32, 33, 40, 48, 49, 56, 64)
_GLM53_CASES = [
    pytest.param(*_GLM53_KDA_QKV, "gluon_mm_a16w16_decode_gfx950", id="kda-qkv"),
    pytest.param(*_GLM53_KDA_O, "gluon_mm_a16w16_pipelined_gfx950", id="kda-o"),
    *[
        pytest.param(n, k, "gluon_mm_a16w16_decode_gfx950", id=f"derived-{n}x{k}")
        for n, k in _GLM53_DERIVED
    ],
]


def _glm53_direct(a: torch.Tensor, weight: torch.Tensor, kernel: str):
    """The kernel selection names, launched directly."""
    if kernel == "gluon_mm_a16w16_pipelined_gfx950":
        return _pipelined(a, weight)
    return _decode(a, weight, torch.bfloat16)


@pytest.mark.parametrize(("n", "k", "kernel"), _GLM53_CASES)
def test_glm53_flash_projections_select_by_row_count(n: int, k: int, kernel: str):
    """17-64 rows take the measured kernel and 65 keep Torch's path; up to 16
    rows the KDA projections keep the GEMV."""

    def selected(m: int) -> str:
        return _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        ).__name__

    for m in _GLM53_ROWS:
        assert selected(m) == kernel, m
    assert selected(65) == "torch_decode_gemv"
    if (n, k) in (_GLM53_KDA_QKV, _GLM53_KDA_O):
        assert selected(16) == "gluon_gemv_a16w16_gfx950"


def test_glm53_flash_kda_qkv_takes_a_48_row_tile_from_33_rows():
    """The 48-row sub-bucket serves 33-48 rows with one 32 + 16-row tile, and
    shapes that do not list it keep their 64-row bucket."""
    n, k = _GLM53_KDA_QKV
    assert [_choose_decode_bucket(m, n, k) for m in (17, 32, 33, 48, 49, 64)] == [
        32,
        32,
        48,
        48,
        64,
        64,
    ]
    assert _decode_tile_rows(_decode_configs(n, k)[48]) == 48
    assert _choose_decode_bucket(40, 640, 2560) == 64


@pytest.mark.parametrize(("n", "k", "kernel"), _GLM53_CASES)
def test_glm53_flash_projections_round_the_exact_product_once(
    n: int, k: int, kernel: str
):
    """With small integer inputs every FP32 partial sum, split-K's included,
    is exact (|sum| <= 4096 * 64 < 2**24), so mm returns the BF16-rounded FP64
    product bit for bit at every row count, as the selected kernel does."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 9, (64, k), device="cuda", generator=generator)
    weight = torch.randint(-8, 9, (n, k), device="cuda", generator=generator)
    a, weight = a.to(torch.bfloat16), weight.to(torch.bfloat16)
    exact = a.double() @ weight.double().T
    expected = exact.to(torch.bfloat16).view(torch.int16)
    assert int((expected.view(torch.bfloat16).double() != exact).sum()) > 0
    for m in _GLM53_ROWS:
        actual = mm(a[:m], weight).view(torch.int16)
        assert torch.equal(actual, expected[:m]), m
        direct = _glm53_direct(a[:m], weight, kernel).view(torch.int16)
        assert torch.equal(actual, direct), m


@pytest.mark.parametrize(("n", "k", "kernel"), _GLM53_CASES)
def test_glm53_flash_projections_match_fp64_reference(n: int, k: int, kernel: str):
    """One BF16 rounding of an FP32 accumulation: at most half a BF16 step
    (2**-8 relative) from the FP64 product, plus FP32 summation noise."""
    a, weight = _pipelined_problem(n, k, 64)
    for m in _GLM53_ROWS:
        actual = mm(a[:m], weight)
        expected = a[:m].double() @ weight.double().T
        torch.testing.assert_close(actual.double(), expected, atol=_ATOL, rtol=2**-8)
        assert torch.equal(
            actual.view(torch.int16),
            _glm53_direct(a[:m], weight, kernel).view(torch.int16),
        )


def test_glm53_flash_kda_o_proj_rows_do_not_depend_on_the_batch():
    """Both row ranges' configs give a row the same bits, so a row does not
    change with the batch's row count, across the range boundary too."""
    a, weight = _pipelined_problem(*_GLM53_KDA_O, 64)
    full = _pipelined(a, weight).view(torch.int16)
    for m in _GLM53_ROWS:
        assert torch.equal(_pipelined(a[:m], weight).view(torch.int16), full[:m]), m
    # Rows at an offset that is not a multiple of the row tile.
    shifted = _pipelined(torch.cat((a[40:47], a[:33])), weight).view(torch.int16)
    assert torch.equal(shifted[7:], full[:33])


def test_glm53_flash_kda_qkv_rows_do_not_depend_on_the_batch_in_a_bucket():
    """A bucket's tile and K split are fixed, so inside one a row's bits do
    not depend on the batch's row count."""
    a, weight = _pipelined_problem(*_GLM53_KDA_QKV, 64)
    for rows in ((17, 24, 32), (33, 40, 48), (49, 56, 64)):
        outs = [mm(a[:m], weight).view(torch.int16) for m in rows]
        for out in outs[1:]:
            assert torch.equal(out[: rows[0]], outs[0]), rows


@pytest.mark.parametrize(("n", "k", "kernel"), _GLM53_CASES)
def test_glm53_flash_projections_warm_every_row_count(n: int, k: int, kernel: str):
    """The warm hook mm runs on a weight during kernel warmup, met at two
    rows, which these kernels do not take, compiles every config of 17-64
    rows (both pipelined ranges, the decode GEMM's three buckets): no row
    count compiles afterwards. (The hook alone: mm would also warm the GEMV,
    whose once-per-shape memo outlives the cleared JIT caches of another
    test's warm-up check on the same weight shape.)"""
    a, weight = _pipelined_problem(n, k, 64)
    pipelined = kernel == "gluon_mm_a16w16_pipelined_gfx950"
    jit = (
        gluon_mm_a16w16_pipelined_gfx950 if pipelined else gluon_mm_a16w16_medium_gfx950
    )
    hook = warm_gluon_mm_a16w16_pipelined if pipelined else warm_gluon_mm_a16w16_decode

    def warm() -> None:
        with kernel_warmup(enabled=True):
            hook(a[:2], weight)

    def run(m: int) -> None:
        mm(a[:m], weight)

    assert_warmup_covers((jit,), warm, run, range(17, 65))
