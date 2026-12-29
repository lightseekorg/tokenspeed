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


"""Verify mapped-row addressing and duplicate expansion with wide byte offsets."""

import pytest
import torch

pytest.importorskip("torch_npu")
from tokenspeed_kernel.ops.embedding import host_gather
from tokenspeed_kernel.platform import current_platform


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_gather_row_beyond_two_gib():
    # Exercise the very same kernel and sparse address range used by host tables.
    # Back it on the NPU so registering it cannot pin 2 GiB of host pages.
    stride = 2**31 + 64
    if torch.npu.mem_get_info()[0] < stride + (128 << 20):
        pytest.skip("requires two GiB of available device address space")
    storage = torch.empty(stride + 70, dtype=torch.uint8, device="npu")
    table = storage.as_strided((2, 33), (stride, 2), storage_offset=3)
    expected = torch.arange(66, dtype=torch.uint8).reshape(2, 33)
    table.copy_(expected.npu())
    for repeats in (1, 8192):
        ids = torch.tensor([1, -1, 0, 2], dtype=torch.int64).repeat(repeats)
        values = host_gather.uint8_row_gather(table, ids.npu(), None)
        torch.testing.assert_close(
            values.cpu(),
            expected[ids.clamp(0, 1)].masked_fill(((ids < 0) | (ids >= 2))[:, None], 0),
            rtol=0,
            atol=0,
        )
