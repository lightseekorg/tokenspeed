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

"""Which pinned TGV tile a decode-sized BF16 GEMM on a small weight gets.

The policy and the tactic lookup are plain functions of their arguments, so
these tests need no GPU. The GPU tests next to this file, in
``test_bf16_tgv_decode_gemm.py``, check that ``mm`` follows them and that the
tiles compute the product.
"""

from __future__ import annotations

import pytest
from tokenspeed_kernel.ops.gemm import flashinfer as fi

MIB = 1 << 20
L2 = 126 * MIB
# Shared memory per CTA of FI's TGV kernel: SM100 and SM103, and SM107.
SMEM_227K = 232448
SMEM_327K = 334848
TILE16, TILE32, TILE64, TILE128 = fi.tgv_decode_tiles(SMEM_227K)
SM107_TILE16, SM107_TILE32, SM107_TILE64, SM107_TILE128 = fi.tgv_decode_tiles(SMEM_327K)

# FlashInfer 0.7.3's TGV tactic table, the release requirements/cuda.txt pins:
# (cta_m, cta_n, num_ab_stage, use_2cta) at position = tactic id. Ids 0 to 28
# are those of 0.7.2.post1; 0.7.3 appends deeper-staged tiles that fit only
# SM107's larger shared memory and run only there.
FLASHINFER_0_7_3_TACTICS = [
    *((64, 8, stages, False) for stages in (6, 8, 10, 12)),
    *((64, 16, stages, False) for stages in (6, 8, 11)),
    *((64, 32, stages, False) for stages in (6, 9)),
    (64, 64, 7, False),
    (64, 128, 4, False),
    (128, 8, 6, False),
    (128, 16, 6, False),
    (128, 32, 5, False),
    (128, 64, 4, False),
    (128, 128, 3, False),
    *((64, 16, stages, True) for stages in (6, 8, 12)),
    *((64, 32, stages, True) for stages in (6, 8, 11)),
    *((64, 64, stages, True) for stages in (6, 9)),
    (64, 128, 7, True),
    (128, 16, 6, True),
    (128, 32, 6, True),
    (128, 64, 5, True),
    (128, 128, 4, True),
    # SM107 only, from id 29.
    (64, 8, 18, False),
    (64, 16, 16, False),
    (64, 32, 13, False),
    (64, 64, 10, False),
    (64, 128, 6, False),
    (128, 8, 9, False),
    (128, 16, 9, False),
    (128, 32, 8, False),
    (128, 64, 6, False),
    (128, 128, 5, False),
    (64, 16, 18, True),
    (64, 32, 16, True),
    (64, 64, 13, True),
    (64, 128, 10, True),
    (128, 16, 9, True),
    (128, 32, 9, True),
    (128, 64, 8, True),
    (128, 128, 6, True),
]


def select(m, n, k=2560, *, sm_count=148, smem_bytes=SMEM_227K, l2_bytes=L2, pdl=True):
    return fi.select_tgv_decode_tile(
        m=m,
        n=n,
        k=k,
        weight_bytes=2 * n * k,
        sm_count=sm_count,
        smem_bytes=smem_bytes,
        l2_bytes=l2_bytes,
        pdl=pdl,
    )


def sm107(m, n, k=2560, *, sm_count=212):
    return select(m, n, k, sm_count=sm_count, smem_bytes=SMEM_327K)


def test_tiles_take_the_stages_shared_memory_holds():
    """A stage holds 128 K-columns of 64 weight rows and of half the
    activation rows, so the stages are FI's tactic-table entries for 227 KiB
    and 327 KiB, and one byte less drops one stage."""
    assert [(t.cta_m, t.cta_n, t.use_2cta) for t in fi.tgv_decode_tiles(1)] == [
        (64, rows, True) for rows in (16, 32, 64, 128)
    ]
    assert [t.num_ab_stage for t in fi.tgv_decode_tiles(SMEM_227K)] == [12, 11, 9, 7]
    assert [t.num_ab_stage for t in fi.tgv_decode_tiles(SMEM_327K)] == [18, 16, 13, 10]
    assert fi.tgv_decode_tiles(13 * 24576)[2].num_ab_stage == 13
    assert fi.tgv_decode_tiles(13 * 24576 - 1)[2].num_ab_stage == 12


@pytest.mark.parametrize(
    "smem,sm_count,last", [(SMEM_227K, 148, TILE32), (SMEM_327K, 212, SM107_TILE64)]
)
def test_rows_above_the_joint_bound_up_to_512_are_routed(smem, sm_count, last):
    assert (fi.TGV_DECODE_MIN_M, fi.TGV_DECODE_MAX_M) == (32, 512)
    # A 512-row router weight: 8 CTAs of 64 rows, so every row count fits.
    first = fi.tgv_decode_tiles(smem)[0]
    for m, expected in (
        (fi.TGV_DECODE_MIN_M, None),
        (fi.TGV_DECODE_MIN_M + 1, first),
        (fi.TGV_DECODE_MAX_M, last),
        (fi.TGV_DECODE_MAX_M + 1, None),
    ):
        assert select(m, 512, sm_count=sm_count, smem_bytes=smem) == expected


@pytest.mark.parametrize("smem", [SMEM_227K, SMEM_327K])
def test_k_from_2048_is_routed(smem):
    assert fi.TGV_DECODE_MIN_K == 2048
    assert select(64, 512, 2047, smem_bytes=smem) is None
    assert select(64, 512, 2048, smem_bytes=smem) == fi.tgv_decode_tiles(smem)[0]


def test_weights_up_to_the_l2_size_are_routed():
    # 6288 x 7168 takes 86 MiB, which a 126 MiB L2 holds.
    assert select(64, 6288, 7168) == TILE64
    assert select(64, 6288, 7168, l2_bytes=2 * 6288 * 7168) == TILE64
    assert select(64, 6288, 7168, l2_bytes=2 * 6288 * 7168 - 1) is None
    assert select(64, 4096, 2048, l2_bytes=16 * MIB) == TILE32
    assert select(64, 4096, 2048, l2_bytes=16 * MIB - 1) is None


@pytest.mark.parametrize(
    "smem,staged_k", [(SMEM_227K, 12 * 128 * 2), (SMEM_327K, 18 * 128 * 2)]
)
def test_any_weight_rows_while_the_deepest_tile_stages_half_of_k(smem, staged_k):
    """Up to twice the K the 16-row tile stages, a weight of one 2-CTA
    cluster is routed; beyond it, only weights of at least
    TGV_DECODE_MIN_ROWS_PER_SM rows per SM are."""
    assert staged_k in (3072, 4608)
    assert select(48, 160, staged_k, smem_bytes=smem) == fi.tgv_decode_tiles(smem)[0]
    assert select(48, 160, staged_k + 128, smem_bytes=smem) is None
    assert select(48, 2048, staged_k + 128, smem_bytes=smem) is not None


@pytest.mark.parametrize("sm_count", [148, 160, 212])
@pytest.mark.parametrize(
    "smem,k",
    [(SMEM_227K, 3200), (SMEM_227K, 7168), (SMEM_327K, 4736), (SMEM_327K, 7168)],
)
def test_streaming_k_needs_ten_weight_rows_per_sm(sm_count, smem, k):
    assert fi.TGV_DECODE_MIN_ROWS_PER_SM == 10
    rows = fi.TGV_DECODE_MIN_ROWS_PER_SM * sm_count
    assert select(33, rows - 1, k, sm_count=sm_count, smem_bytes=smem) is None
    assert select(33, rows, k, sm_count=sm_count, smem_bytes=smem) is not None


@pytest.mark.parametrize(
    "m,n,k,expected",
    [
        # (2560, 6144): 40 CTAs per activation-row tile; 112 fit the budget.
        (64, 2560, 6144, SM107_TILE32),
        (65, 2560, 6144, SM107_TILE64),
        (128, 2560, 6144, SM107_TILE64),
        (129, 2560, 6144, SM107_TILE128),
        (256, 2560, 6144, SM107_TILE128),
        # Below twice the row floor, nothing past the budget: 66 CTAs.
        (192, 4224, 7168, None),
        # At least twice the row floor: the one-wave grid of fewest CTAs, 136.
        (192, 4288, 7168, SM107_TILE128),
        # Equal grids of 128 CTAs: the smaller tile.
        (48, 8192, 7168, SM107_TILE64),
        # The K3.1 KDA input projection shard at TP8, 6288 x 7168.
        (33, 6288, 7168, SM107_TILE64),
        (64, 6288, 7168, SM107_TILE64),
        (65, 6288, 7168, SM107_TILE128),
        (128, 6288, 7168, SM107_TILE128),
        (192, 6288, 7168, SM107_TILE128),
        (256, 6288, 7168, SM107_TILE128),
        (257, 6288, 7168, None),
        (512, 6288, 7168, None),
    ],
)
def test_streaming_k_takes_the_budget_then_one_wave(m, n, k, expected):
    assert sm107(m, n, k) == expected


@pytest.mark.parametrize(
    "smem,sm_count,budget",
    [(SMEM_327K, 212, 112), (SMEM_227K, 148, 148), (SMEM_227K, 160, 160)],
)
def test_staged_grids_fit_the_pipeline_budget(smem, sm_count, budget):
    """At most TGV_DECODE_STAGED_BYTES of pipelines, and one wave: 112 CTAs
    of 327 KiB on 212 SMs, every SM at 227 KiB."""
    assert fi.TGV_DECODE_STAGED_BYTES == 36 * MIB
    assert min(sm_count, fi.TGV_DECODE_STAGED_BYTES // smem) == budget
    # One 64-row activation tile over budget / 2 two-CTA clusters of weight.
    rows = 64 * budget
    tile64 = fi.tgv_decode_tiles(smem)[2]
    assert select(64, rows, sm_count=sm_count, smem_bytes=smem) == tile64
    assert select(64, rows + 64, sm_count=sm_count, smem_bytes=smem) is None


@pytest.mark.parametrize("sm_count", [148, 212])
def test_the_128_row_tile_is_never_chosen_while_k_is_half_staged(sm_count):
    # 2560 weight rows at 200 rows: the 64-row tile needs 160 CTAs.
    smem = SMEM_327K if sm_count == 212 else SMEM_227K
    assert select(200, 2560, 2560, sm_count=sm_count, smem_bytes=smem) is None
    assert select(200, 2560, 2560 * 3, sm_count=sm_count, smem_bytes=smem) is not None


@pytest.mark.parametrize("smem", [SMEM_227K, SMEM_327K])
@pytest.mark.parametrize(
    "m,n,k", [(33, 512, 2560), (64, 4096, 2048), (128, 2560, 2560), (128, 6288, 7168)]
)
def test_without_pdl_no_tile_is_chosen(smem, m, n, k):
    """The tiles are pinned for the overlap PDL gives them; without it every
    GEMM, including ones routed under PDL, keeps cuBLASLt."""
    sm_count = 212 if smem == SMEM_327K else 148
    assert select(m, n, k, sm_count=sm_count, smem_bytes=smem) is not None
    assert select(m, n, k, sm_count=sm_count, smem_bytes=smem, pdl=False) is None


@pytest.mark.parametrize(
    "m,n,sm_count,expected",
    [
        # MTP fc projection, 2560 x 2560: 40 CTAs per activation-row tile.
        (48, 2560, 148, TILE16),
        (49, 2560, 148, TILE32),
        (96, 2560, 148, TILE32),
        (97, 2560, 148, TILE64),
        (192, 2560, 148, TILE64),
        (193, 2560, 148, None),
        # More SMs keep the smaller activation tile for more rows.
        (64, 2560, 148, TILE32),
        (64, 2560, 160, TILE16),
        # Index projection, 640 x 2560: 10 CTAs per activation-row tile.
        (224, 640, 148, TILE16),
        (225, 640, 148, TILE32),
        (448, 640, 148, TILE32),
        (449, 640, 148, TILE64),
        (512, 640, 148, TILE64),
        # 21 tiles of 64 weight rows launch 22 CTAs, as whole 2-CTA clusters:
        # 7 activation-row tiles need 154 CTAs, which 148 SMs cannot hold.
        (400, 1344, 148, None),
        (400, 1344, 160, TILE64),
    ],
)
def test_first_tile_whose_grid_fits_in_one_wave(m, n, sm_count, expected):
    assert select(m, n, sm_count=sm_count) == expected


def _measured_sm100_window(m, n, k, sm_count):
    """The SM100/SM103 window this rule replaces."""
    if not (32 < m <= 512 and 2048 <= k <= 3072 and 2 * n * k <= 16 * MIB):
        return None
    return next(
        (
            tile
            for tile in (TILE16, TILE32, TILE64)
            if -(-n // 128) * 2 * -(-m // tile.cta_n) <= sm_count
        ),
        None,
    )


@pytest.mark.parametrize("sm_count", [148, 160])
def test_sm100_keeps_every_decision_of_its_measured_window(sm_count):
    """GB300 measured K from 2048 to 3072 on weights up to 16 MiB; there the
    rule routes the same GEMMs to the same tiles."""
    for k in (2048, 2080, 2560, 3072):
        for n in (64, 160, 512, 640, 1000, 1344, 2560, 4096):
            for m in range(fi.TGV_DECODE_MIN_M, fi.TGV_DECODE_MAX_M + 2):
                if 2 * n * k <= 16 * MIB:
                    expected = _measured_sm100_window(m, n, k, sm_count)
                    assert select(m, n, k, sm_count=sm_count) == expected


@pytest.mark.parametrize("smem", [SMEM_227K, SMEM_327K])
@pytest.mark.parametrize("sm_count", [148, 160, 212])
@pytest.mark.parametrize("n", [128, 512, 640, 960, 1344, 2560, 4096, 6288, 9600])
@pytest.mark.parametrize("k", [2560, 7168])
def test_tile_only_grows_with_rows(k, n, sm_count, smem):
    """The choice is a step function of M over the tiles, then None."""
    order = [*fi.tgv_decode_tiles(smem), None]
    steps = [
        order.index(select(m, n, k, sm_count=sm_count, smem_bytes=smem))
        for m in range(fi.TGV_DECODE_MIN_M + 1, fi.TGV_DECODE_MAX_M + 1)
    ]
    assert steps == sorted(steps)


def test_tactics_are_found_by_shape():
    tiles = fi.tgv_decode_tiles(SMEM_227K)
    assert fi.resolve_tgv_tactics(FLASHINFER_0_7_3_TACTICS, tiles) == {
        TILE16: 18,
        TILE32: 21,
        TILE64: 23,
        TILE128: 24,
    }
    assert fi.resolve_tgv_tactics(
        FLASHINFER_0_7_3_TACTICS, fi.tgv_decode_tiles(SMEM_327K)
    ) == {SM107_TILE16: 39, SM107_TILE32: 40, SM107_TILE64: 41, SM107_TILE128: 42}
    # A release that reorders or extends the table moves the ids. Reversed,
    # the SM107 tiles of the pinned shapes, with more stages, come first.
    reordered = FLASHINFER_0_7_3_TACTICS[::-1]
    assert fi.resolve_tgv_tactics(reordered, tiles) == {
        TILE16: 46 - 18,
        TILE32: 46 - 21,
        TILE64: 46 - 23,
        TILE128: 46 - 24,
    }
    extended = [(64, 16, 4, True), (64, 256, 2, True), *FLASHINFER_0_7_3_TACTICS]
    assert fi.resolve_tgv_tactics(extended, tiles) == {
        TILE16: 20,
        TILE32: 23,
        TILE64: 25,
        TILE128: 26,
    }


@pytest.mark.parametrize(
    "missing,replacement",
    [
        # SM107's tile of the same shape does not stand in for it.
        (TILE32, None),
        # Same tile shape with fewer stages: no longer the pinned tile.
        (TILE16, (64, 16, 10, True)),
        (TILE64, (64, 64, 9, False)),
    ],
)
def test_table_without_a_pinned_tile_resolves_to_nothing(missing, replacement):
    table = [
        replacement if entry == missing else entry for entry in FLASHINFER_0_7_3_TACTICS
    ]
    tiles = fi.tgv_decode_tiles(SMEM_227K)
    assert fi.resolve_tgv_tactics([entry for entry in table if entry], tiles) is None
    assert fi.resolve_tgv_tactics([], tiles) is None
