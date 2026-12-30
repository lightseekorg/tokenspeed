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

"""Router logit partials: the slice rule (the most K slices whose output tiles fit one wave) and the wrapper's contract."""

import math

import pytest
import torch
from tokenspeed_kernel.ops.gemm import RouterLogitPartials, router_logit_slices


def _fits(rows: int, experts: int, slices: int, sms: int) -> bool:
    return math.ceil(rows / 128) * math.ceil(experts / 128) * slices <= sms


@pytest.mark.parametrize(
    "rows,slices",
    # 896 experts over 7168 on 212 SMs: four slices to 896 rows, two to 1920, none past.
    [(1, 4), (128, 4), (896, 4), (897, 2), (1024, 2), (1920, 2), (1921, 1), (8192, 1)],
)
def test_slices_fill_one_wave_and_keep_slices_wide(rows: int, slices: int) -> None:
    assert router_logit_slices(rows, 896, 7168, 212) == slices


@pytest.mark.parametrize(
    "experts,hidden,sms", [(896, 7168, 212), (256, 4096, 132), (384, 6144, 148)]
)
def test_slice_count_is_the_largest_that_fits(
    experts: int, hidden: int, sms: int
) -> None:
    for rows in range(1, 4097, 7):
        slices = router_logit_slices(rows, experts, hidden, sms)
        if slices > 1:
            assert _fits(rows, experts, slices, sms)
            assert hidden % (128 * slices) == 0
        # No wider split that keeps 1536-wide slices of whole tiles fits too.
        larger = [
            s
            for s in range(slices + 1, hidden // 128 + 1)
            if hidden % (128 * s) == 0 and hidden // s >= 1536
        ]
        assert not any(_fits(rows, experts, s, sms) for s in larger)


def test_slice_count_shrinks_as_rows_grow() -> None:
    counts = [router_logit_slices(rows, 896, 7168, 212) for rows in range(1, 4097)]
    assert counts == sorted(counts, reverse=True)


@pytest.mark.parametrize(
    "partials",
    [
        torch.zeros((4, 8)),
        torch.zeros((0, 4, 8)),
        torch.zeros((2, 4, 8), dtype=torch.bfloat16),
        torch.zeros((2, 8, 4)).transpose(1, 2),
    ],
)
def test_partials_hold_contiguous_fp32_slices(partials: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="contiguous FP32"):
        RouterLogitPartials(partials)
    assert RouterLogitPartials(torch.zeros((3, 4, 8))).partials.shape[0] == 3
