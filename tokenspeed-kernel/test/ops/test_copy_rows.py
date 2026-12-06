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

"""``copy_rows``, ``scatter_rows``, ``gather_rows``, ``fill_flagged_rows`` and
``clamped_copy``: one launch each for ``copy_``, ``index_put_`` +
``index_fill_``, ``index_select`` + ``clamp_``, a gathered-flag
``masked_fill_`` and ``clone`` + a slice's ``clamp_``."""

import pytest
import torch
from tokenspeed_kernel.ops.copy.triton import (
    clamped_copy,
    copy_rows,
    fill_flagged_rows,
    gather_rows,
    scatter_rows,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _block(rows, width, dtype):
    return torch.full((rows, width), float("nan"), device="cuda").to(dtype)


@pytest.mark.parametrize(
    "rows,cols,taps,dtype",
    [
        (1, 1, 1, torch.bfloat16),
        (3, 100, 2, torch.float16),
        (8, 7168, 5, torch.bfloat16),
        (32, 7168, 5, torch.bfloat16),
        (5, 4099, 3, torch.float32),
    ],
)
def test_copy_rows_writes_a_taps_columns_as_copy_does(rows, cols, taps, dtype):
    """Each tap fills its columns of a [rows, taps * cols] block, the DFLASH
    sink's layout; the other columns keep their bits."""
    generator = torch.Generator(device="cuda").manual_seed(rows * cols)
    sources = [
        torch.randn((rows, cols), device="cuda", generator=generator).to(dtype)
        for _ in range(taps)
    ]
    expected = _block(rows + 2, taps * cols, dtype)
    actual = expected.clone()
    for tap, source in enumerate(sources):
        expected[:rows, tap * cols : (tap + 1) * cols].copy_(source)
        copy_rows(actual[:rows, tap * cols : (tap + 1) * cols], source)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


def test_copy_rows_falls_back_to_copy_for_other_views():
    source = torch.randn((4, 64), device="cuda")
    # A dtype conversion, a strided column and an empty view.
    for make in (
        lambda: torch.empty((4, 64), device="cuda", dtype=torch.bfloat16),
        lambda: torch.empty((4, 128), device="cuda")[:, ::2],
        lambda: torch.empty((0, 64), device="cuda"),
    ):
        actual, expected = make(), make()
        src = source[: actual.shape[0]]
        expected.copy_(src)
        copy_rows(actual, src)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "slots,rows,cols,src_dtype,flagged",
    [
        (1, 1, 1, torch.int32, True),
        (17, 1, 8, torch.int32, True),
        (17, 5, 8, torch.int64, True),
        (257, 33, 16, torch.int32, False),
        (9, 4, 2500, torch.int64, True),
    ],
)
def test_scatter_rows_is_index_put_then_index_fill(
    slots, rows, cols, src_dtype, flagged
):
    gen = torch.Generator(device="cuda").manual_seed(slots * 100 + rows)
    index = torch.randperm(slots, generator=gen, device="cuda")[:rows]
    # Rows of a wider block, as the drafter's proposals sit.
    src = torch.randint(
        -(2**40), 2**40, (rows, cols + 3), generator=gen, device="cuda"
    ).to(src_dtype)[:, 3:]
    dst = torch.full((slots, cols), 11, dtype=torch.int32, device="cuda")
    flags = torch.zeros(slots, dtype=torch.bool, device="cuda")
    expected, expected_flags = dst.clone(), flags.clone()
    expected[index] = src.to(torch.int32)
    expected_flags.index_fill_(0, index, True)

    scatter_rows(dst, index, src, flags=flags if flagged else None)

    assert torch.equal(dst, expected)
    assert torch.equal(flags, expected_flags if flagged else torch.zeros_like(flags))


def test_scatter_rows_takes_the_indexing_ops_where_it_does_not_fit():
    dst = torch.zeros((4, 3), dtype=torch.int32, device="cuda")
    flags = torch.zeros(4, dtype=torch.bool, device="cuda")
    index = torch.tensor([2], device="cuda")
    # One column broadcast over the row, which index_put allows.
    scatter_rows(dst, index, torch.tensor([[5]], device="cuda"), flags=flags)
    assert dst.tolist() == [[0, 0, 0], [0, 0, 0], [5, 5, 5], [0, 0, 0]]
    assert flags.tolist() == [False, False, True, False]


@pytest.mark.parametrize(
    "slots,rows,cols,dtype,clamp",
    [
        (1, 1, 1, torch.int32, (0, 127)),
        (9, 1, 1, torch.int32, (0, 127)),
        (9, 4, 8, torch.int32, (0, 163839)),
        (257, 33, 16, torch.int64, (0, 127)),
        (9, 4, 2500, torch.int32, None),
        (9, 4, 8, torch.int32, (5, 5)),
    ],
)
def test_gather_rows_is_index_select_then_clamp(slots, rows, cols, dtype, clamp):
    gen = torch.Generator(device="cuda").manual_seed(slots * 100 + rows + cols)
    src = torch.randint(
        -400000, 400000, (slots, cols), generator=gen, device="cuda"
    ).to(dtype)
    index = torch.randint(0, slots, (rows,), generator=gen, device="cuda")
    expected = torch.empty((rows, cols), dtype=dtype, device="cuda")
    torch.index_select(src, 0, index, out=expected)
    if clamp is not None:
        expected.clamp_(*clamp)
    # Rows of a wider buffer, as the input ids sit.
    out = torch.full((rows * cols + 7,), 1, dtype=dtype, device="cuda")

    gather_rows(out[: rows * cols].view(rows, cols), src, index, clamp=clamp)

    assert torch.equal(out[: rows * cols].view(rows, cols), expected)
    assert out[rows * cols :].tolist() == [1] * 7


@pytest.mark.parametrize(
    "groups,rows,cols,dtype",
    [
        (0, 1, 1, torch.int32),
        (1, 1, 1, torch.int32),
        (2, 5, 9, torch.int32),
        (3, 33, 64, torch.int64),
        (2, 4, 2500, torch.int32),
    ],
)
def test_fill_flagged_rows_is_masked_fill_of_the_gathered_flags(
    groups, rows, cols, dtype
):
    gen = torch.Generator(device="cuda").manual_seed(groups * 100 + rows)
    shape = (rows, cols) if groups == 0 else (groups, rows, cols)
    table = torch.randint(0, 1000, shape, generator=gen, device="cuda").to(dtype)
    flags = torch.rand(17, generator=gen, device="cuda") < 0.5
    flags[3] = True
    index = torch.randint(0, 17, (rows,), generator=gen, device="cuda")
    index[0] = 3
    expected = table.clone()
    expected.masked_fill_(flags.index_select(0, index)[:, None], -1)

    fill_flagged_rows(table, flags, index, -1)

    assert torch.equal(table, expected)


@pytest.mark.parametrize(
    "n,rows,dtype",
    [
        (1, slice(0, 1), torch.int32),
        (4, slice(1, 4), torch.int32),
        (8, slice(3, None), torch.int64),
        (3000, slice(17, 2900), torch.int32),
        (5, slice(2, 2), torch.int32),
    ],
)
def test_clamped_copy_is_clone_then_clamp(n, rows, dtype):
    gen = torch.Generator(device="cuda").manual_seed(n)
    src = torch.randint(-3, 4, (n,), generator=gen, device="cuda").to(dtype)
    original = src.clone()
    expected = src.clone()
    expected[rows].clamp_(min=1)

    out = clamped_copy(src, rows, 1)

    assert out.dtype == dtype and out.data_ptr() != src.data_ptr()
    assert torch.equal(out, expected)
    assert torch.equal(src, original)
