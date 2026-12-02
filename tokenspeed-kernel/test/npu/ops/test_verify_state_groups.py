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

"""Exact Ascend parity for grouped state verify and graph padding."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
if not torch_npu.npu.is_available():
    pytest.skip("NPU unavailable", allow_module_level=True)

from tokenspeed_kernel.ops.attention.kda._triton.state_pages import (
    _verify_state_groups_ascend_kernel,
    verify_state_groups,
)
from utils import assert_no_triton_compile


def _check_verify(
    groups, batch_size, padded_batch_size, *, with_live, width, offset, pad_page
):
    rows = max(batch_size, 1)
    packed = torch.arange(1, offset + groups * rows * width + 1, dtype=torch.int32)
    packed_tables = packed[offset:].view(groups, rows, width)
    packed_tables[:, ::3, 0] = 0
    packed_tables[:, 1::3, 0] = -1
    reference = packed_tables[:, :batch_size]
    tables = packed.npu()[offset:].view_as(packed_tables).unbind()
    shape = (groups, padded_batch_size + offset + 1)
    pages = torch.full(shape, -99, dtype=torch.int32, device="npu")
    live = torch.full_like(pages, -99)
    verify_state_groups(
        tables,
        batch_size=batch_size,
        padded_batch_size=padded_batch_size,
        pages_out=pages[:, offset:].unbind(),
        live_pages_out=live[:, offset:].unbind() if with_live else None,
        pad_page=pad_page,
    )
    checkpoint = reference[:, :, 0]
    working = reference[:, :, 1]
    expected = torch.full(shape, -99, dtype=torch.int32)
    expected[:, offset : offset + batch_size] = torch.where(
        checkpoint > 0, checkpoint, working
    )
    expected[:, offset + batch_size : offset + padded_batch_size] = pad_page
    assert torch.equal(pages.cpu(), expected)
    if with_live:
        expected[:, offset : offset + batch_size] = working
    else:
        expected.fill_(-99)
    assert torch.equal(live.cpu(), expected)


@pytest.mark.parametrize(
    "groups,batch_size,padded_batch_size,with_live",
    [
        (1, 1, 1, False),
        (7, 3, 5, True),
        (8, 0, 2, True),
        (8, 3, 5, False),
        (9, 3, 5, True),
    ],
)
def test_verify_state_groups(groups, batch_size, padded_batch_size, with_live):
    _check_verify(
        groups,
        batch_size,
        padded_batch_size,
        with_live=with_live,
        width=3,
        offset=1,
        pad_page=-5,
    )


def test_verify_state_groups_compiles_once_across_shapes_and_offsets():
    _check_verify(8, 3, 8, with_live=True, width=2, offset=0, pad_page=-1)
    with assert_no_triton_compile(_verify_state_groups_ascend_kernel):
        _check_verify(8, 1, 4, with_live=True, width=16, offset=1, pad_page=-4)
        _check_verify(8, 16, 20, with_live=True, width=3, offset=2, pad_page=0)


def test_verify_state_groups_with_cpu_live_output():
    table = torch.tensor([[0, 23]], dtype=torch.int32, device="npu")
    page = torch.empty(2, dtype=torch.int32, device="npu")
    live = torch.empty(2, dtype=torch.int32)
    verify_state_groups(
        (table,),
        batch_size=1,
        padded_batch_size=2,
        pages_out=(page,),
        live_pages_out=(live,),
        pad_page=-5,
    )
    expected = torch.tensor([23, -5], dtype=torch.int32)
    assert torch.equal(page.cpu(), expected)
    assert torch.equal(live, expected)


def test_verify_state_groups_large_row_offset():
    if torch.npu.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("large row offsets require 10 GiB free")
    # The stride fits int32, but the last row starts beyond 2**31 elements.
    stride = 2**30 + 1
    backing = torch.empty(2 * stride + 2, dtype=torch.int32, device="npu")
    table = backing.as_strided((3, 2), (stride, 1))
    for row, slots in enumerate(((1, 2), (0, 5), (10, 11))):
        table[row].copy_(torch.tensor(slots, dtype=torch.int32, device="npu"))
    page = torch.empty(4, dtype=torch.int32, device="npu")
    verify_state_groups(
        (table,),
        batch_size=3,
        padded_batch_size=4,
        pages_out=(page,),
        live_pages_out=None,
        pad_page=-1,
    )
    assert torch.equal(page.cpu(), torch.tensor([1, 5, 10, -1], dtype=torch.int32))
