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

import pytest
import torch
from tokenspeed_kernel.numerics.torch.gemm import torch_mm
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 decode GEMV tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.activation.triton import (  # noqa: E402
    rmsnorm_gated_sigmoid,
)
from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    _mv_row_strided,
    _select_mv,
    _use_mv,
    mm,
    mv_gate_rmsnorm_gated_sigmoid,
    mv_gate_rmsnorm_gated_sigmoid_supported,
    mv_rmsnorm,
    mv_rmsnorm_gated_sigmoid,
    mv_rmsnorm_gated_sigmoid_supported,
    mv_rmsnorm_supported,
)
from tokenspeed_kernel.ops.gemm.gluon import (  # noqa: E402
    gluon_gemv_a16w16_gfx950 as registered_gemv,
)
from tokenspeed_kernel.ops.layernorm.triton import (  # noqa: E402
    rmsnorm_fused_parallel,
)
from tokenspeed_kernel_amd._triton import triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (  # noqa: E402
    supports_gluon_rowcta_bf16_gemv_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (  # noqa: E402
    _MFMA_MAX_BLOCK_N,
    _MFMA_NARROW_MAX_M,
    _PREFERRED_BUCKETS,
    _PREFERRED_LAST_M,
    _ROWS_PER_PROGRAM,
    _config,
    gluon_gate_gemv_gated_norm_gfx950,
    gluon_gated_norm_gemv_a16w16_gfx950,
    gluon_gemv_a16w16_gfx950,
    gluon_rmsnorm_gemv_a16w16_gfx950,
    launch_gluon_gated_norm_gemv_a16w16_gfx950,
    launch_gluon_gemv_a16w16_gfx950,
    launch_gluon_rmsnorm_gemv_a16w16_gfx950,
    prefers_gluon_gemv_a16w16_gfx950,
    supports_gluon_rmsnorm_gemv_a16w16_gfx950,
)

# The kernel accumulates in FP32 and rounds once, so it differs from the FP32
# reference by at most one output ULP; atol covers FP32 summation-order noise
# on near-zero outputs.
_RTOL = {torch.bfloat16: 2**-7, torch.float16: 2**-10}
_ATOL = 1e-3

# (N, K): the register FMA tile (one chunk and several), the LDS-staged FMA
# tile, ragged N, a tiny N below one row per CU, and a long row whose MFMA
# tile splits K over eight waves (with a K tail).
_SHAPES = [
    (2560, 320),
    (2560, 3072),
    (512, 2560),
    (6656, 2560),
    (1000, 1040),
    (8, 64),
    (2304, 8192),
    (300, 8208),
]


def _reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch_mm(x.double(), w.double(), None, None, x.dtype)


# Every shape on the single-row FMA tile, the 2..16-row MFMA tile and the
# tall 32- and 64-row tiles in both dtypes, and BF16 on a partial and a full
# tile of each; row counts inside a bucket are a runtime argument of one
# binary. The measured shapes' tile height per row bucket:
# test_measured_tile_heights_match_reference.
@pytest.mark.parametrize(
    "m,dtype",
    [
        *(
            pytest.param(m, torch.bfloat16, id=f"{m}-bf16")
            for m in (1, 5, 16, 17, 32, 40, 64)
        ),
        *(pytest.param(m, torch.float16, id=f"{m}-fp16") for m in (1, 2, 24, 48)),
    ],
)
@pytest.mark.parametrize("n,k", _SHAPES)
def test_gemv_matches_reference(m, n, k, dtype):
    torch.manual_seed(n + k + m)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    w = torch.randn(n, k, device="cuda", dtype=dtype) / k**0.5
    out = torch.full((m, n), float("nan"), device="cuda", dtype=dtype)
    launch_gluon_gemv_a16w16_gfx950(x, w, out)
    torch.testing.assert_close(out, _reference(x, w), rtol=_RTOL[dtype], atol=_ATOL)


@pytest.mark.parametrize("k", [32768, 40960])
def test_gemv_long_k_fits_lds(k):
    # The LDS-staged tile holds the whole activation row next to its weight
    # ring; at long K the ring must shrink so both fit gfx950's LDS. On 256
    # CUs (two rows per wave), K = 32768 keeps the full ring (64 KB row +
    # 8 x 8 KB ring) and K = 40960 shrinks it to fill the LDS exactly
    # (128 KB row + 4 x 8 KB ring).
    m, n = 1, 1280
    torch.manual_seed(k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    out = x.new_empty(m, n)
    launch_gluon_gemv_a16w16_gfx950(x, w, out)
    torch.testing.assert_close(
        out, _reference(x, w), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


@pytest.mark.parametrize("m", [1, 5])
def test_gemv_ignores_memory_past_k_and_n(m):
    # NaN right after each activation row and after the weights: a masked K
    # tail that reads them instead of zeros turns outputs NaN. (1000, 2576)
    # has both a K tail and ragged N on the LDS-staged tile.
    n, k = 1000, 2576
    torch.manual_seed(m)
    x_rows = torch.full((m, k + 512), float("nan"), device="cuda", dtype=torch.bfloat16)
    x = x_rows[:, :k]
    x.copy_(torch.randn(m, k, device="cuda", dtype=torch.bfloat16))
    w_flat = torch.full(
        ((n + 1) * k,), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    w = w_flat[: n * k].view(n, k)
    w.copy_(torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5)
    out = x.new_empty(m, n)
    launch_gluon_gemv_a16w16_gfx950(x, w, out)
    torch.testing.assert_close(
        out, _reference(x, w), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


def test_gemv_honors_activation_and_output_row_strides():
    m, n, k = 4, 2560, 3072
    x_rows = torch.randn(m, k + 64, device="cuda", dtype=torch.bfloat16)
    x = x_rows[:, :k]
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    out_rows = torch.zeros(m, n + 32, device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w16_gfx950(x, w, out_rows[:, :n])
    expected = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w16_gfx950(x.contiguous(), w, expected)
    assert torch.equal(out_rows[:, :n], expected)
    assert torch.count_nonzero(out_rows[:, n:]) == 0


def test_gemv_rejects_unsupported_shapes():
    w = torch.empty(64, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not support"):
        x = torch.empty(65, 128, device="cuda", dtype=torch.bfloat16)
        launch_gluon_gemv_a16w16_gfx950(x, w, x.new_empty(65, 64))
    with pytest.raises(ValueError, match="contiguous"):
        x = torch.empty(1, 64, device="cuda", dtype=torch.bfloat16)
        launch_gluon_gemv_a16w16_gfx950(x, w[:, :64], x.new_empty(1, 64))


# A row count in each row bucket of _ROWS_PER_PROGRAM (1, 2-4, 5-8, 9-16).
_BUCKET_ROW_COUNT = {1: 1, 4: 3, 8: 7, 16: 13}
_MEASURED_TILES = [
    pytest.param(n, k, bucket, id=f"{n}x{k}-m{_BUCKET_ROW_COUNT[bucket]}")
    for (n, k), buckets in sorted(_ROWS_PER_PROGRAM.items())
    for bucket in sorted(buckets)
]


@pytest.mark.parametrize("n,k,bucket", _MEASURED_TILES)
def test_measured_tile_heights_match_reference(n, k, bucket):
    m = _BUCKET_ROW_COUNT[bucket]
    torch.manual_seed(n + k + m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w16_gfx950(x, w, out)
    torch.testing.assert_close(
        out, _reference(x, w), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


@pytest.mark.parametrize("n,k,bucket", [p for p in _MEASURED_TILES if p.values[2] > 1])
def test_measured_tile_heights_match_one_program_per_cu_bitwise(n, k, bucket):
    """Shorter MFMA tiles keep every column's MFMA chain, so the bits match."""
    m = _BUCKET_ROW_COUNT[bucket]
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    out = launch_gluon_gemv_a16w16_gfx950(x, w, x.new_empty(m, n))

    cus = torch.cuda.get_device_properties(x.device).multi_processor_count
    rows = triton.cdiv(n, cus)
    assert rows != _ROWS_PER_PROGRAM[(n, k)][bucket]
    one_per_cu = x.new_empty(m, n)
    gluon_gemv_a16w16_gfx950[(triton.cdiv(n, rows),)](
        x,
        w,
        one_per_cu,
        m,
        n,
        rows,
        x.stride(0),
        one_per_cu.stride(0),
        K=k,
        BLOCK_M=16,
        BLOCK_N=triton.next_power_of_2(rows),
        BLOCK_K=128,
        STAGES=0,
        num_warps=4,
    )

    assert torch.equal(out, one_per_cu)


@pytest.mark.parametrize("n,k", [(16480, 2560), (12352, 2048)])
def test_gemv_compiles_once_per_tile_bucket(n, k):
    # Each row bucket of a measured shape may take its own tile height, so
    # one launch per bucket covers every row count.
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

    def run(m):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        launch_gluon_gemv_a16w16_gfx950(x, w, x.new_empty(m, n))

    for m in (1, 2, 5, 9):
        run(m)
    with assert_no_triton_compile(gluon_gemv_a16w16_gfx950):
        for m in range(1, 17):
            run(m)


# Outputs wider than _MFMA_MAX_BLOCK_N columns a CU (MLP gate-up, GDN in_proj
# and attention QKV of Qwen3.8-27B) split into several programs a CU.
@pytest.mark.parametrize("n,k", [(34816, 5120), (14336, 5120), (8200, 1040)])
@pytest.mark.parametrize("m", [2, 4, 5, 16])
def test_wide_outputs_take_narrow_programs(m, n, k):
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    if triton.cdiv(n, cus) <= _MFMA_MAX_BLOCK_N:
        pytest.skip(f"{n} outputs are not wider than {_MFMA_MAX_BLOCK_N} a CU")
    rows, _, block_n, _, _, num_warps = _config(m, n, k, cus)
    narrow = m <= _MFMA_NARROW_MAX_M
    assert rows == block_n == (16 if narrow else _MFMA_MAX_BLOCK_N)
    assert num_warps == (8 if narrow else 4)
    torch.manual_seed(n + k + m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w16_gfx950(x, w, out)
    torch.testing.assert_close(
        out, _reference(x, w), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )


def test_gemv_compiles_once_per_row_bucket():
    n, k = 2560, 3072
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

    def run(m):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        launch_gluon_gemv_a16w16_gfx950(x, w, x.new_empty(m, n))

    # Warm the M = 1, M = 2..16, 17..32 and 33..64 buckets.
    for m in (1, 2, 17, 33):
        run(m)
    with assert_no_triton_compile(gluon_gemv_a16w16_gfx950):
        for m in range(1, 65):
            run(m)


# GLM-5.3-Flash TP4's indexer key and head-weight projection (measured
# 2-4 rows only) and a shape measured at every bucket.
@pytest.mark.parametrize("n,k", [(160, 4096), (1280, 2560)])
def test_warmup_on_a_chunk_prepares_every_gemv_row_count(n, k):
    """Under warmup a chunk-sized ``mm``, which the GEMV never takes, compiles
    the GEMV of every row count selection sends it."""
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_warmup_covers

    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    x = torch.randn(1024, k, device="cuda", dtype=torch.bfloat16)

    def run(m):
        mm(x[:m], w)

    def warm():
        with kernel_warmup(enabled=True):
            run(1024)

    assert_warmup_covers((gluon_gemv_a16w16_gfx950,), warm, run, tuple(range(1, 17)))


@pytest.mark.parametrize("m", [1, 4, 16])
def test_mm_takes_the_gemv_only_at_its_measured_buckets(m):
    for n, k in ((2560, 3072), (6144, 2560), (12288, 2560)):
        selected = _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        )
        assert (selected is registered_gemv) is prefers_gluon_gemv_a16w16_gfx950(
            m, n, k
        ), (m, n, k)


# Qwen4-35B-A3B TP1 dense projections: GDN in_proj (measured 64-row tiles
# from 5 rows), attention QKV, GDN out_proj / o_proj, PLE key/value, MTP fc,
# QSA indexer and MoE router, at draft (one a request) and verify (four a
# request) row counts.
_QWEN4_SHAPES = [
    (12352, 2048),
    (9216, 2048),
    (2048, 4096),
    (10240, 2048),
    (2048, 2048),
    (640, 2048),
    (256, 2048),
]


@pytest.mark.parametrize("m", [2, 5, 16])
@pytest.mark.parametrize("n,k", _QWEN4_SHAPES)
def test_mm_routes_qwen4_decode_rows_through_the_gemv(m, n, k):
    torch.manual_seed(n + k + m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    expected = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_gluon_gemv_a16w16_gfx950(x, w, expected)
    torch.testing.assert_close(
        expected, _reference(x, w), rtol=_RTOL[torch.bfloat16], atol=_ATOL
    )
    assert torch.equal(mm(x, w), expected)


def test_gemv_caps_the_tile_of_a_wide_weight():
    """A weight wider than 32 rows a CU (the unmeasured 248320-wide LM
    head) runs narrow 16-row programs at 2-4 rows, several a CU, and one
    binary serves that whole bucket."""
    n, k = 248320, 2048
    torch.manual_seed(0)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5

    def run(m):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        out = launch_gluon_gemv_a16w16_gfx950(x, w, x.new_empty(m, n))
        torch.testing.assert_close(
            out, _reference(x, w), rtol=_RTOL[torch.bfloat16], atol=_ATOL
        )
        assert torch.equal(mm(x, w), out)

    run(4)
    with assert_no_triton_compile(gluon_gemv_a16w16_gfx950):
        for m in (2, 3):
            run(m)


# Row counts each M bucket of _PREFERRED_BUCKETS covers.
_BUCKET_ROWS = {
    1: range(1, 2),
    4: range(2, 5),
    16: range(5, 17),
    32: range(17, 33),
    64: range(33, 65),
}


def test_selection_takes_the_gemv_on_every_listed_bucket():
    # A listed entry the GEMV cannot serve (say a K that is not a multiple of
    # 16) or a bucket other than 1, 4, 16, 32 or 64 would never be selected, silently
    # keeping the slower default. Row counts with a measured row-CTA tile
    # keep that tile.
    for (n, k), buckets in _PREFERRED_BUCKETS.items():
        for bucket in buckets:
            assert bucket in _BUCKET_ROWS, ((n, k), bucket)
            for m in _BUCKET_ROWS[bucket]:
                if m > _PREFERRED_LAST_M.get((n, k), 64):
                    continue
                selected = _select_mv(
                    m,
                    n,
                    k,
                    True,
                    torch.bfloat16,
                    torch.bfloat16,
                    False,
                    True,
                    True,
                )
                rowcta = m > 1 and supports_gluon_rowcta_bf16_gemv_gfx950(m, n, k)
                assert (selected is registered_gemv) is not rowcta, (m, n, k)
                if rowcta:
                    assert selected.__name__ == "gluon_rowcta_bf16_gemv_gfx950"


@pytest.mark.parametrize("m", [1, 4, 16])
def test_mm_routes_a_measured_shape_through_the_gemv(m):
    n, k = 1280, 2560
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    expected = x.new_empty(m, n)
    launch_gluon_gemv_a16w16_gfx950(x, w, expected)
    assert torch.equal(mm(x, w), expected)


# GLM-5.3-Flash's TP4 KDA output gate: its input g_a is the last 128 columns
# of the fused projection's [M, 6416] rows.
_GATE_N, _GATE_K, _PROJ = 2048, 128, 6416


def _row_strided(m, width, k, offset):
    """``[m, k]`` columns ``offset ..`` of ``[m, width]`` rows."""
    wide = torch.randn(m, width, device="cuda", dtype=torch.bfloat16)
    return wide[:, offset : offset + k]


@pytest.mark.parametrize("m", [1, 2, 4, 6, 8, 12, 16, 17, 24, 32, 33, 48, 64])
def test_mm_takes_the_gemv_for_row_strided_rows(m):
    """A column slice of wider rows takes the GEMV that the same rows,
    contiguous, take, and gives the same bits."""
    x = _row_strided(m, _PROJ, _GATE_K, _PROJ - _GATE_K)
    w = torch.randn(_GATE_N, _GATE_K, device="cuda", dtype=torch.bfloat16) / 11
    assert m == 1 or not x.is_contiguous()
    expected = x.new_empty(m, _GATE_N)
    launch_gluon_gemv_a16w16_gfx950(x.contiguous(), w, expected)
    torch.testing.assert_close(
        expected.float(), _reference(x, w).float(), rtol=_RTOL[x.dtype], atol=_ATOL
    )
    assert _use_mv(x, w, None)
    assert torch.equal(mm(x, w), expected)


def test_row_strided_rows_compile_nothing_new():
    """Row strides are a runtime argument: rows of other widths (multiples of
    16 elements) reuse the contiguous rows' binary."""
    m = 6
    w = torch.randn(_GATE_N, _GATE_K, device="cuda", dtype=torch.bfloat16) / 11
    mm(torch.randn(m, _GATE_K, device="cuda", dtype=torch.bfloat16), w)
    torch.cuda.synchronize()
    with assert_no_triton_compile(gluon_gemv_a16w16_gfx950):
        for width, offset in ((_PROJ, _PROJ - _GATE_K), (4096, 256), (8192, 0)):
            x = _row_strided(m, width, _GATE_K, offset)
            expected = x.new_empty(m, _GATE_N)
            launch_gluon_gemv_a16w16_gfx950(x.contiguous(), w, expected)
            assert torch.equal(mm(x, w), expected), width
        torch.cuda.synchronize()


def test_warmup_prepares_every_row_strided_gate_row_count():
    """Under warmup a chunk-sized mm on the gate's weight, which the GEMV
    never takes, compiles the GEMV of every row count 1-64 that the gate's
    row-strided input sends it, tall tiles included."""
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_warmup_covers

    w = torch.randn(_GATE_N, _GATE_K, device="cuda", dtype=torch.bfloat16) / 11
    x = _row_strided(64, _PROJ, _GATE_K, _PROJ - _GATE_K)
    chunk = torch.randn(1024, _GATE_K, device="cuda", dtype=torch.bfloat16)

    def run(m):
        assert _use_mv(x[:m], w, None), m
        mm(x[:m], w)

    def warm():
        with kernel_warmup(enabled=True):
            mm(chunk, w)

    assert_warmup_covers((gluon_gemv_a16w16_gfx950,), warm, run, tuple(range(1, 65)))


def test_gate_rows_do_not_depend_on_the_batch_in_a_tall_bucket():
    """A tall bucket's tile is fixed, so inside one a row's bits do not
    depend on the batch's row count."""
    w = torch.randn(_GATE_N, _GATE_K, device="cuda", dtype=torch.bfloat16) / 11
    x = _row_strided(64, _PROJ, _GATE_K, _PROJ - _GATE_K)
    for rows in ((17, 24, 32), (33, 48, 64)):
        outs = [mm(x[:m], w) for m in rows]
        for out in outs[1:]:
            assert torch.equal(out[: rows[0]], outs[0]), rows


def test_row_strided_rows_take_the_gemv_only_where_it_serves():
    """Strided rows take the GEMV only on its measured shapes and row
    buckets, with rows a multiple of 16 elements apart; elsewhere mm keeps
    its own path, as for any non-contiguous input before."""
    w = torch.randn(_GATE_N, _GATE_K, device="cuda", dtype=torch.bfloat16)
    # Rows 6 elements past a multiple of 16 apart.
    assert not _use_mv(_row_strided(6, _PROJ + 6, _GATE_K, 0), w, None)
    # A shape the GEMV has no measured bucket for keeps mm's path, strided or
    # not.
    other = torch.randn(1000, _GATE_K, device="cuda", dtype=torch.bfloat16)
    x = _row_strided(6, _PROJ, _GATE_K, 0)
    assert not prefers_gluon_gemv_a16w16_gfx950(6, 1000, _GATE_K)
    assert _use_mv(x, other, None) == _use_mv(x.contiguous(), other, None) is False
    # A strided column view (inner stride 2) keeps it too.
    assert not _use_mv(
        torch.randn(6, 2 * _GATE_K, device="cuda", dtype=torch.bfloat16)[:, ::2],
        w,
        None,
    )


def test_rows_past_32_bit_offsets_take_no_mv_kernel():
    """The GEMV's activation offsets are 32-bit: rows that far apart keep mm's
    own path (no storage is needed to ask)."""
    near = torch.empty_strided((2, 128), (1 << 29, 1), device="meta")
    far = torch.empty_strided((2, 128), (1 << 30, 1), device="meta")
    assert _mv_row_strided(near)
    assert not _mv_row_strided(far)


# The 2..4 and 5..8 row buckets.
@pytest.mark.parametrize("m", [2, 8])
def test_gated_norm_gemv_matches_the_gated_norm_then_mm(m):
    """One launch reproduces ``rmsnorm_gated_sigmoid`` and ``mm`` bit for bit.

    This is Kimi K3's TP8 KDA output projection at decode widths; the gate is
    a strided view of the wider input projection, as the attention leaves it.
    """
    n, heads, head_dim = 7168, 12, 128
    k = heads * head_dim
    generator = torch.Generator(device="cuda").manual_seed(20261112 + m)
    scale = torch.rand((m, heads, 1), device="cuda", generator=generator) * 4 + 0.05
    x = torch.randn((m, heads, head_dim), device="cuda", generator=generator)
    x = (x * scale).to(torch.bfloat16).reshape(m, k)
    projected = torch.randn(
        (m, 3 * k), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    gate = projected[:, k : 2 * k]
    norm_weight = torch.randn(head_dim, device="cuda", generator=generator) * 0.2 + 1
    norm_weight = norm_weight.to(torch.bfloat16)
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=generator)
        / 32
    )
    assert mv_rmsnorm_gated_sigmoid_supported(gate, norm_weight, weight)
    gated = rmsnorm_gated_sigmoid(
        x, gate, norm_weight, 1e-5, heads, head_dim, enable_pdl=False
    )
    expected = mm(gated, weight)
    actual = torch.full_like(expected, float("nan"))
    mv_rmsnorm_gated_sigmoid(x, gate, norm_weight, weight, 1e-5, actual)
    assert torch.equal(actual, expected)


def test_gated_norm_gemv_compiles_once_per_norm_bucket():
    n, heads, head_dim = 7168, 12, 128
    k = heads * head_dim
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    norm_weight = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)

    def run(m):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(m, 3 * k, device="cuda", dtype=torch.bfloat16)[:, k : 2 * k]
        launch_gluon_gated_norm_gemv_a16w16_gfx950(
            x, gate, norm_weight, weight, x.new_empty(m, n), 1e-5
        )

    # Warm the 2..4 and 5..8 row buckets.
    run(2)
    run(5)
    with assert_no_triton_compile(gluon_gated_norm_gemv_a16w16_gfx950):
        for m in range(2, 9):
            run(m)


def test_gated_norm_gemv_leaves_other_rows_and_heads_to_two_launches():
    n, k = 7168, 1536
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    norm_weight = torch.empty(128, dtype=torch.bfloat16, device="cuda")
    # One row takes the single-row GEMV, and past eight rows the norm would
    # outlast the weight stream.
    for m in (1, 12):
        gate = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
        assert not mv_rmsnorm_gated_sigmoid_supported(gate, norm_weight, weight)
    # Heads narrower than the MFMA tile's K step are not ones it can serve.
    gate = torch.empty((8, k), dtype=torch.bfloat16, device="cuda")
    assert not mv_rmsnorm_gated_sigmoid_supported(gate, norm_weight[:64], weight)


def _kda_output(m: int, generator: torch.Generator):
    """GLM-5.3-Flash's TP4 KDA output norm inputs: core rows of 16 heads with
    per-head scales, the output gate's up-projection input as the strided
    last columns of the fused projection, its weight and the norm weight."""
    heads, head_dim = _GATE_N // 128, 128
    scale = torch.rand((m, heads, 1), device="cuda", generator=generator) * 4 + 0.05
    x = torch.randn((m, heads, head_dim), device="cuda", generator=generator)
    x = (x * scale).to(torch.bfloat16).reshape(m, _GATE_N)
    projected = torch.randn(
        (m, _PROJ), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    g_a = projected[:, _PROJ - _GATE_K :]
    weight = (
        torch.randn(
            (_GATE_N, _GATE_K), dtype=torch.bfloat16, device="cuda", generator=generator
        )
        / 8
    )
    norm_weight = torch.randn(head_dim, device="cuda", generator=generator) * 0.2 + 1
    return x, g_a, weight, norm_weight.to(torch.bfloat16)


@pytest.mark.parametrize("m", [2, 3, 6, 8, 12, 16])
def test_gate_gemv_gated_norm_matches_the_gemv_then_the_gated_norm(m):
    """One launch reproduces ``mm`` on the gate input (the decode GEMV, with
    the input a strided view as the KDA projection leaves it) and
    ``rmsnorm_gated_sigmoid`` bit for bit."""
    generator = torch.Generator(device="cuda").manual_seed(20261224 + m)
    x, g_a, weight, norm_weight = _kda_output(m, generator)
    assert not g_a.is_contiguous()
    assert mv_gate_rmsnorm_gated_sigmoid_supported(g_a, weight, norm_weight)
    expected = rmsnorm_gated_sigmoid(
        x, mm(g_a, weight), norm_weight, 1e-6, _GATE_N // 128, 128, enable_pdl=False
    )
    actual = torch.full_like(expected, float("nan"))
    mv_gate_rmsnorm_gated_sigmoid(x, g_a, weight, norm_weight, 1e-6, actual)
    assert torch.equal(actual, expected)
    # Without a destination it allocates one.
    assert torch.equal(
        mv_gate_rmsnorm_gated_sigmoid(x, g_a, weight, norm_weight, 1e-6), expected
    )


@pytest.mark.parametrize("m", [1, 17, 48, 64])
def test_gate_gemv_gated_norm_leaves_other_rows_to_two_launches(m):
    """A single row takes the GEMV's FMA tile and past 16 rows mm takes its own
    GEMM: neither is the MFMA tile the launch reproduces."""
    generator = torch.Generator(device="cuda").manual_seed(7 + m)
    _, g_a, weight, norm_weight = _kda_output(m, generator)
    assert not mv_gate_rmsnorm_gated_sigmoid_supported(g_a, weight, norm_weight)


def test_gate_gemv_gated_norm_leaves_unsupported_heads_and_layouts():
    generator = torch.Generator(device="cuda").manual_seed(11)
    _, g_a, weight, norm_weight = _kda_output(6, generator)
    # Heads narrower than 128 values.
    assert not mv_gate_rmsnorm_gated_sigmoid_supported(g_a, weight, norm_weight[:64])
    # A gate input mm does not take the GEMV for (rows 6 elements past a
    # multiple of 16 apart).
    assert not mv_gate_rmsnorm_gated_sigmoid_supported(
        _row_strided(6, _PROJ + 6, _GATE_K, 0), weight, norm_weight
    )


def test_gate_gemv_gated_norm_compiles_once_for_every_row_count():
    """Rows and row strides are runtime arguments of one binary."""
    generator = torch.Generator(device="cuda").manual_seed(3)

    def run(m, width=_PROJ):
        x, _, weight, norm_weight = _kda_output(m, generator)
        g_a = _row_strided(m, width, _GATE_K, width - _GATE_K)
        mv_gate_rmsnorm_gated_sigmoid(x, g_a, weight, norm_weight, 1e-6)

    run(2)
    torch.cuda.synchronize()
    with assert_no_triton_compile(gluon_gate_gemv_gated_norm_gfx950):
        for m in range(2, 17):
            run(m)
        run(6, 4096)
        run(12, 8192)
        torch.cuda.synchronize()


# Both row buckets (2..4 and 5..8), each with and without the KV norm.
@pytest.mark.parametrize("m,with_kv", [(3, True), (8, True), (2, False), (5, False)])
def test_rmsnorm_gemv_matches_the_fused_norm_then_mm(m, with_kv):
    """One launch reproduces ``rmsnorm_fused_parallel`` and ``mm`` bit for bit.

    This is Kimi K3.1's TP8 DSA query path at decode widths: the q and KV
    latents are strided views of the wider a-projection, and the weight is the
    stacked [q_b; wq_b] projection.
    """
    n, k, kv_width, width = 6400, 1536, 512, 3648
    generator = torch.Generator(device="cuda").manual_seed(20261115 + m)
    scale = 10 ** (torch.rand((m, 1), device="cuda", generator=generator) * 4 - 2)
    rows = torch.randn((m, width), device="cuda", generator=generator) * scale
    rows = rows.to(torch.bfloat16)
    norm_weight = torch.rand(k, device="cuda", generator=generator) + 0.5
    norm_weight = norm_weight.to(torch.bfloat16)
    kv_norm_weight = torch.rand(kv_width, device="cuda", generator=generator) + 0.5
    kv_norm_weight = kv_norm_weight.to(torch.bfloat16)
    weight = (
        torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=generator)
        / 32
    )
    expected_rows = rows.clone()
    expected_norm = rows.new_empty((m, k))
    rmsnorm_fused_parallel(
        input1=expected_rows[:, :k],
        weight1=norm_weight,
        output1=expected_norm,
        input2=expected_rows[:, k : k + kv_width],
        weight2=kv_norm_weight,
        output2=expected_rows[:, k : k + kv_width],
        eps=1e-6,
    )
    if not with_kv:
        expected_rows = rows.clone()
    expected = mm(expected_norm, weight)
    x = rows[:, :k]
    kv = (rows[:, k : k + kv_width], kv_norm_weight) if with_kv else (None, None)
    assert mv_rmsnorm_supported(x, norm_weight, weight, *kv)
    x_norm = torch.full_like(expected_norm, float("nan"))
    actual = torch.full_like(expected, float("nan"))
    mv_rmsnorm(x, norm_weight, weight, 1e-6, actual, x_norm, *kv)
    assert torch.equal(actual, expected)
    assert torch.equal(x_norm, expected_norm)
    assert torch.equal(rows, expected_rows)


def test_rmsnorm_gemv_compiles_once_per_norm_bucket():
    n, k, kv_width = 6400, 1536, 512
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    norm_weight = torch.ones(k, device="cuda", dtype=torch.bfloat16)
    kv_norm_weight = torch.ones(kv_width, device="cuda", dtype=torch.bfloat16)

    def run(m):
        rows = torch.randn(m, k + kv_width, device="cuda", dtype=torch.bfloat16)
        x = rows[:, :k]
        launch_gluon_rmsnorm_gemv_a16w16_gfx950(
            x,
            norm_weight,
            weight,
            x.new_empty(m, n),
            x.new_empty(m, k),
            1e-6,
            rows[:, k:],
            kv_norm_weight,
        )

    # Warm the 2..4 and 5..8 row buckets.
    run(2)
    run(5)
    with assert_no_triton_compile(gluon_rmsnorm_gemv_a16w16_gfx950):
        for m in range(2, 9):
            run(m)


def test_rmsnorm_gemv_takes_only_the_sixteen_row_tile():
    """The RMSNorm GEMV runs the 16-row MFMA tile only, not the GEMV's tall
    tiles past 16 rows."""
    n, k = 6400, 1536
    assert supports_gluon_rmsnorm_gemv_a16w16_gfx950(16, n, k)
    assert not supports_gluon_rmsnorm_gemv_a16w16_gfx950(17, n, k)
    assert not supports_gluon_rmsnorm_gemv_a16w16_gfx950(64, n, k)


def test_rmsnorm_gemv_leaves_other_rows_to_two_launches():
    n, k = 6400, 1536
    weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
    norm_weight = torch.empty(k, dtype=torch.bfloat16, device="cuda")
    # One row takes the single-row GEMV, and past 8 rows the fused launch
    # measured slower than the two launches.
    for m in (1, 9, 16):
        x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
        assert not mv_rmsnorm_supported(x, norm_weight, weight)
    # Rows the Triton norm would not load in 16-byte vectors.
    rows = torch.empty((8, k + 8), dtype=torch.bfloat16, device="cuda")
    assert mv_rmsnorm_supported(rows[:, :k], norm_weight, weight)
    assert not mv_rmsnorm_supported(rows[:, 1 : k + 1], norm_weight, weight)
    # A shape where mm keeps its own GEMM.
    other = torch.empty((5000, k), dtype=torch.bfloat16, device="cuda")
    assert not mv_rmsnorm_supported(rows[:, :k], norm_weight, other)


def test_selection_leaves_rows_past_the_last_measured_win_to_the_default():
    n, k = 16480, 2560
    last = _PREFERRED_LAST_M[(n, k)]
    for m, expected in ((last, True), (last + 1, False), (16, False)):
        selected = _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        )
        assert (selected is registered_gemv) is expected, m


# Qwen3.8-27B TP1 shapes whose tuned hipBLASLt solutions beat the GEMV from
# the given row count through 16 rows: MLP gate-up, GDN in_proj, MLP down and
# attention QKV.
_TUNED_DEFAULT_FROM = {
    (34816, 5120): 11,
    (16480, 5120): 5,
    (5120, 17408): 12,
    (14336, 5120): 13,
}
# The software stack the tuned rows were picked on (ROCm 7.2).
_TUNED_STACK_HIPBLASLT = "100202-dabb6df2b9"


def _tn(m: int, n: int, k: int) -> tuple[str, str]:
    return "GemmTunableOp_BFloat16_TN", f"tn_{n}_{m}_{k}_ld_{k}_{k}_{n}"


@pytest.mark.parametrize("tuned", [True, False], ids=["tuned", "untuned"])
@pytest.mark.parametrize("n, k", list(_TUNED_DEFAULT_FROM))
def test_selection_leaves_rows_to_a_faster_tuned_default(n, k, tuned, request):
    from tokenspeed_kernel.ops.gemm._hipblaslt import tuning

    # What this process replays: the tuned rows (a section for the running
    # stack was loaded) or nothing (another stack, such as TheRock).
    replayed = frozenset(_tn(m, n, k) for m in range(5, 17)) if tuned else frozenset()
    saved = tuning._replayed
    tuning._set_replayed(replayed)
    request.addfinalizer(lambda: tuning._set_replayed(saved))
    first = _TUNED_DEFAULT_FROM[(n, k)]
    for m in range(5, 17):
        selected = _select_mv(
            m, n, k, True, torch.bfloat16, torch.bfloat16, False, True, True
        )
        to_default = tuned and m >= first
        assert (selected is registered_gemv) is not to_default, m
        if to_default:
            assert selected.__name__ == "torch_decode_gemv", m


def test_tuned_stack_section_lists_the_rows_left_to_the_default():
    from tokenspeed_kernel.ops.gemm._hipblaslt import tuning

    path = tuning.find_hipblaslt_tuned_file("gfx950:sramecc+:xnack-")
    (rows,) = [
        rows
        for stamp, rows in tuning.hipblaslt_file_sections(path)
        if stamp.get("HIPBLASLT_VERSION") == _TUNED_STACK_HIPBLASLT
    ]
    listed = {tuple(row.split(",")[:2]) for row in rows}
    for (n, k), first in _TUNED_DEFAULT_FROM.items():
        for m in range(first, 17):
            assert _tn(m, n, k) in listed, (m, n, k)
