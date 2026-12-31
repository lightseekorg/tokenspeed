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

"""PPU BF16 routing and global-to-local expert ID conversion."""

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.moe.routing import (
        _local_route_ids_kernel,
        local_route_ids,
    )

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("offset, experts", [(0, 256), (64, 64), (192, 64)])
def test_local_routes_match_native_expression_and_reuse_rows(dtype, offset, experts):
    torch.manual_seed(123)
    ids = torch.randint(-8, 270, (4097, 16), dtype=dtype, device="cuda")

    def check(rows, stride):
        source = ids[:rows, ::stride][:, :8]
        x = source.to(torch.int32) - offset
        expected = torch.where((x >= 0) & (x < experts), x, -1)
        actual = local_route_ids(source, offset, experts)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    check(4, 1)
    with assert_no_triton_compile(_local_route_ids_kernel):
        for n in (0, 1, 2, 5, 8, 17, 129, 4097):
            for stride in (1, 2):
                check(n, stride)


def test_local_routes_source_offset_exceeds_int32():
    stride = 2**31 + 17
    source = torch.empty_strided((2, 1), (stride, 1), dtype=torch.int32, device="cuda")
    source[0, 0] = 3
    source[1, 0] = 9
    expected = torch.tensor([[-1], [5]], dtype=torch.int32, device="cuda")
    torch.testing.assert_close(local_route_ids(source, 4, 8), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,experts,k,id_dtype",
    [
        (63, 255, 7, torch.int32),
        (256, 256, 8, torch.int64),
        (257, 256, 8, torch.int64),
    ],
)
def test_ppu_bf16_compact_routes_match_full_width(rows, experts, k, id_dtype):
    logits = torch.randn(rows, experts, dtype=torch.bfloat16, device="cuda")
    logits[0].zero_()
    logits[0, ::2] = -0.0
    logits[1].fill_(-2.0)
    logits[1, ::3] = -float("inf")
    logits[1, -1] = -2.0 + torch.finfo(torch.bfloat16).eps  # Next BF16 above -2.

    def select(scores):
        return moe_topk(
            scores,
            k,
            score_function="softmax",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            topk_indices_dtype=id_dtype,
            solution="triton",
        )

    expected_weights, expected_ids = select(logits.float())
    weights, ids = select(logits)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32))
    assert torch.equal(ids[0], torch.arange(k, device="cuda", dtype=id_dtype))
