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

"""Token-major rows of a rank-major gather, zero-padded, in one launch."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
    _token_major_rows_kernel,
    token_major_rows,
)
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _reference(src: torch.Tensor, row: int) -> torch.Tensor:
    ranks, tokens, width = src.shape
    out = torch.zeros((tokens, row), dtype=src.dtype, device=src.device)
    out[:, : ranks * width].view(tokens, ranks, width).copy_(src.transpose(0, 1))
    return out


def _planes(ranks, tokens, width, pitch, dtype, seed):
    """Rank planes ``pitch`` elements apart, as a score gather lands its rider."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    flat = torch.randint(
        -(2**31), 2**31 - 1, (ranks * pitch,), device="cuda", generator=generator
    )
    words = flat.to(dtype) if dtype == torch.int64 else flat.view(torch.uint8)
    return (
        words[: ranks * pitch]
        .view(ranks, pitch)[:, -tokens * width :]
        .view(ranks, tokens, width)
    )


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8])
@pytest.mark.parametrize("gap", [0, 24])
def test_rows_match_the_zeroed_copy_bit_for_bit(dtype, gap):
    """K3.1's 96 gathered heads (8 ranks x 12 x 576 bytes) in a 128-head row,
    from contiguous rank planes and from planes behind each rank's scores."""
    word = 8 if dtype == torch.int64 else 1
    width, row, tokens = 12 * 576 // word, 128 * 576 // word, 37
    src = _planes(8, tokens, width, tokens * width + gap, dtype, gap)
    out = token_major_rows(src, row)
    assert out.shape == (tokens, row) and out.is_contiguous()
    assert torch.equal(out, _reference(src, row))
    full = token_major_rows(src, 8 * width)
    assert torch.equal(full, _reference(src, 8 * width))


def test_rows_compile_once_across_tokens_and_rank_strides():
    """Token counts and the rank stride stay runtime values."""

    def run(tokens, gap):
        src = _planes(8, tokens, 864, tokens * 864 + gap, torch.int64, tokens)
        token_major_rows(src, 9216)

    run(16, 0)
    run(5, 3)
    with assert_no_triton_compile(_token_major_rows_kernel):
        for tokens, gap in ((1, 0), (7, 5), (512, 2048 * 512), (1031, 1)):
            run(tokens, gap)


def test_a_rank_plane_with_a_token_pitch_is_refused():
    """The kernel reads each rank's rows at the width's pitch, so a plane
    whose rows sit further apart is refused rather than read wrong."""
    planes = torch.zeros((8, 4, 2 * 864), dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="contiguous rank planes"):
        token_major_rows(planes[:, :, :864], 9216)
    with pytest.raises(ValueError, match="contiguous rank planes"):
        token_major_rows(planes[:, :, ::2], 9216)
