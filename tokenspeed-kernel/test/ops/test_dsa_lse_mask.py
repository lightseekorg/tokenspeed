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

"""The one-launch LSE mask of empty sparse-attention rows."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa._triton.lse import (
    _mask_empty_lse_rows,
    mask_empty_lse_rows,
)
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _reference(lse, lengths, heads):
    return (
        lse[:, :heads].masked_fill((lengths == 0)[:, None], -float("inf")).contiguous()
    )


@pytest.mark.parametrize("width, heads", [(128, 96), (128, 128), (16, 12)])
def test_mask_matches_the_masked_slice_bit_for_bit(width, heads):
    """The leading heads, -inf on rows of length 0, every other bit kept:
    NaN payloads, infinities and signed zeros included."""
    generator = torch.Generator(device="cuda").manual_seed(width + heads)
    rows = 37
    lse = torch.randn((rows, width), device="cuda", generator=generator)
    lse[3, 5] = float("nan")
    lse[4, 0] = float("inf")
    lse[5, 1] = -0.0
    lengths = torch.randint(0, 3, (rows,), device="cuda", dtype=torch.int32)
    lengths[3] = 1
    masked = mask_empty_lse_rows(lse, lengths, heads)
    assert masked.shape == (rows, heads) and masked.is_contiguous()
    expected = _reference(lse, lengths, heads)
    assert torch.equal(masked.view(torch.int32), expected.view(torch.int32))
    assert torch.isneginf(masked[lengths == 0]).all()


def test_mask_compiles_once_across_rows_and_length_offsets():
    """Row counts, the LSE pitch and the lengths' offset stay runtime values."""

    def run(rows, offset):
        lse = torch.randn((rows, 128), device="cuda")
        lengths = torch.ones(rows + offset, device="cuda", dtype=torch.int32)
        mask_empty_lse_rows(lse, lengths[offset:], 96)

    run(16, 0)
    run(5, 1)
    with assert_no_triton_compile(_mask_empty_lse_rows):
        for rows, offset in ((1, 0), (7, 3), (512, 0), (1031, 1)):
            run(rows, offset)
