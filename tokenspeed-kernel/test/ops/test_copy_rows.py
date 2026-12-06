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

"""``copy_rows``: a row copy into a strided destination, as ``copy_``."""

import pytest
import torch
from tokenspeed_kernel.ops.copy.triton import copy_rows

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
