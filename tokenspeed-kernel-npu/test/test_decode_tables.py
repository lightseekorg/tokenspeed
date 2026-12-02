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

import pytest
import torch

pytest.importorskip("torch_npu")
from tokenspeed_kernel.ops.metadata.decode_tables import prepare_decode_tables


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend")
@pytest.mark.parametrize(
    "bs,actual_bs,capacity,width,ratio",
    [
        (3, 2, 127, 1, 2),
        (4, 4, 8192, 8, 2),
        (3, 2, 127, 129, 3),
        (1, 1, 8192, 65, 2),
        (3, 2, 8192, 65, 2),
    ],
)
def test_decode_tables_match_torch(
    bs: int, actual_bs: int, capacity: int, width: int, ratio: int
) -> None:
    lengths = torch.tensor([(capacity - 4) * 16, 65, 1064, 1], dtype=torch.int32)[:bs]
    raw = (torch.arange(bs * capacity, dtype=torch.int32).reshape(bs, -1) % 19) - 2

    def prepare(device: str) -> tuple[torch.Tensor, ...]:
        source = raw.to(device)[:, ::2]
        tables = torch.full((2, bs, capacity), -99, dtype=torch.int32, device=device)
        locations = torch.full((2, bs * width), -99, dtype=torch.int64, device=device)
        leaf_table = torch.empty(
            (bs, capacity * 2 - 2), dtype=torch.int32, device=device
        )[:, ::2]
        leaf_lengths = torch.empty(bs * 2, dtype=torch.int32, device=device)[::2]
        prepare_decode_tables(
            (source, source),
            tables,
            locations,
            lengths.to(device),
            actual_bs=actual_bs,
            tokens_per_req=width,
            ratios=(ratio, 1),
            atom_pages_per_block=(4, 1),
            pages=(capacity - 1, capacity // 2),
            page_sizes=(16, 8),
            targets=((leaf_lengths, leaf_table, 128), None),
        )
        return tables, locations, leaf_table, leaf_lengths

    for actual, expected in zip(prepare("npu"), prepare("cpu"), strict=True):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
