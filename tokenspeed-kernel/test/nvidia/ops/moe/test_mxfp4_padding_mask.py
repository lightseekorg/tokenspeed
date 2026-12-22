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
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import pytest
import torch
from tokenspeed_kernel.ops.moe._triton.row_mask import (
    _mask_padded_routes_kernel,
    mask_padded_routes,
)
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize(
    "capacity,tokens,live,padded",
    [
        (128, 100, 20, 20),
        (128, 125, 21, 25),
        (256, 150, 21, 30),
        (128, 125, 0, 25),
        (128, 20, 12, 20),
    ],
)
@pytest.mark.parametrize("row_padding", [0, 8])
def test_only_filler_and_unstaged_routes_are_cleared(
    capacity, tokens, live, padded, row_padding
):
    storage = torch.arange(
        capacity * (16 + row_padding), device="cuda", dtype=torch.int32
    ).reshape(capacity, 16 + row_padding)
    ids = storage[:, :16]
    expected = storage.clone()
    expected[tokens * live // padded :, :16] = -1
    requests = torch.tensor([live, padded], dtype=torch.int32, device="cuda")
    mask_padded_routes(ids, tokens, requests)
    torch.testing.assert_close(storage, expected, atol=0, rtol=0)


def test_graph_reads_updated_request_counts():
    ids = torch.full((128, 16), 17, dtype=torch.int32, device="cuda")
    requests = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    mask_padded_routes(ids, 125, requests)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mask_padded_routes(ids, 125, requests)
    for live in (25, 7, 0, 19):
        ids.fill_(17)
        requests.copy_(torch.tensor([live, 25], dtype=torch.int32, device="cuda"))
        graph.replay()
        expected = torch.full_like(ids, 17)
        expected[5 * live :] = -1
        torch.testing.assert_close(ids, expected, atol=0, rtol=0)


def test_runtime_counts_do_not_specialize():
    ids = torch.full((256, 16), 17, dtype=torch.int32, device="cuda")
    requests = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    mask_padded_routes(ids, 125, requests)
    with assert_no_triton_compile(_mask_padded_routes_kernel):
        for tokens in (1, 33, 80, 100, 150, 200):
            mask_padded_routes(ids, tokens, requests)


def test_route_row_offset_above_int32():
    stride = (1 << 30) + 32
    needed = (2 * stride + 16) * 4
    if torch.cuda.mem_get_info()[0] < needed + (512 << 20):
        pytest.skip("the far-offset routing view needs 8 GiB of free device storage")
    ids = torch.empty_strided((3, 16), (stride, 1), dtype=torch.int32, device="cuda")
    for row in range(3):
        ids[row].fill_(17)
    requests = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    mask_padded_routes(ids, 3, requests)
    torch.testing.assert_close(ids[0], torch.full_like(ids[0], 17), atol=0, rtol=0)
    torch.testing.assert_close(ids[1], torch.full_like(ids[1], 17), atol=0, rtol=0)
    torch.testing.assert_close(ids[2], torch.full_like(ids[2], -1), atol=0, rtol=0)
