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

"""The head-row push stores each peer's head block of every row into that peer's rows, bit for bit."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.communication.triton import (
    _push_head_rows_kernel,
    triton_push_head_rows,
)
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not (current_platform().is_nvidia or current_platform().is_amd),
    reason="the head-row push needs a GPU",
)


@pytest.mark.parametrize("rows", [0, 1, 7, 1000, 1025])
@pytest.mark.parametrize(
    "world,heads,padded,dim", [(8, 12, 128, 512), (4, 3, 16, 64), (4, 5, 24, 512)]
)
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("row_gap", [0, 8])
def test_every_peer_gets_its_heads_of_this_rank_rows(
    rows, world, heads, padded, dim, rank, row_gap
):
    # Peers are separate buffers of one GPU; this rank's rows land at its offset in each.
    first_row, total = 5, rows + 11
    attended = torch.randn(rows, padded + row_gap, dim, device="cuda").bfloat16()
    attended = attended[:, :padded]
    buffers = [
        torch.full((total, heads, dim), 3.0, device="cuda").bfloat16()
        for _ in range(world)
    ]
    before = [buffer.clone() for buffer in buffers]
    peers = torch.tensor(
        [b.data_ptr() for b in buffers], dtype=torch.int64, device="cuda"
    )
    triton_push_head_rows(attended, heads, peers, first_row, rank % world)
    torch.cuda.synchronize()
    for peer, buffer in enumerate(buffers):
        mine = slice(first_row, first_row + rows)
        block = attended[:, peer * heads : (peer + 1) * heads]
        assert torch.equal(
            buffer[mine].view(torch.int16), block.contiguous().view(torch.int16)
        )
        untouched = torch.ones(total, dtype=torch.bool)
        untouched[mine] = False
        assert torch.equal(buffer[untouched], before[peer][untouched])


def test_offsets_past_int32_reach_the_far_rows():
    # Byte elements: source row 8 starts past 2^31, and every stored row lies past 2^31 from the peers' bases.
    world, heads, padded, dim, rows = 2, 3, 8, 64, 9
    stride = 2**28 + 64
    width = heads * dim
    first_row = 2**31 // width + 1
    storage = torch.empty(
        (rows - 1) * stride + padded * dim, dtype=torch.uint8, device="cuda"
    )
    attended = storage.as_strided((rows, padded, dim), (stride, dim, 1))
    attended[-1].copy_(torch.randint(0, 256, (padded, dim), dtype=torch.uint8))
    buffers = [
        torch.zeros((rows, heads, dim), dtype=torch.uint8, device="cuda")
        for _ in range(world)
    ]
    peers = torch.tensor(
        [b.data_ptr() - first_row * width for b in buffers],
        dtype=torch.int64,
        device="cuda",
    )
    triton_push_head_rows(attended, heads, peers, first_row, 1)
    torch.cuda.synchronize()
    for peer, buffer in enumerate(buffers):
        assert torch.equal(buffer, attended[:, peer * heads : (peer + 1) * heads])


def test_row_indices_past_int32_reach_the_far_rows():
    # One byte a row: the second tile's rows start below 2^31 and end past it.
    world, heads, padded, dim, rows = 2, 1, 2, 1, 9
    first_row = 2**31 - 8
    attended = torch.randint(0, 256, (rows, padded, dim), dtype=torch.uint8).cuda()
    buffers = [
        torch.zeros((rows, heads, dim), dtype=torch.uint8, device="cuda")
        for _ in range(world)
    ]
    peers = torch.tensor(
        [b.data_ptr() - first_row for b in buffers], dtype=torch.int64, device="cuda"
    )
    triton_push_head_rows(attended, heads, peers, first_row, 0)
    torch.cuda.synchronize()
    for peer, buffer in enumerate(buffers):
        assert torch.equal(buffer, attended[:, peer * heads : (peer + 1) * heads])


def test_the_push_refuses_a_layout_it_does_not_read():
    attended = torch.randn(4, 16, 8, device="cuda").bfloat16()
    peers = torch.zeros(4, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError):
        triton_push_head_rows(attended.transpose(1, 2), 3, peers, 0, 0)
    with pytest.raises(ValueError):
        triton_push_head_rows(attended, 5, peers, 0, 0)
    # A strided peer table would be read at unit stride.
    with pytest.raises(ValueError):
        triton_push_head_rows(attended, 3, peers.repeat(2)[::2], 0, 0)
    # Seven row strides of a tile and one row's width reach 2^31.
    stride = (2**31 - 3 * 8) // 7 + 1
    wide = torch.empty(stride + 128, device="cuda", dtype=torch.uint8)
    with pytest.raises(ValueError):
        triton_push_head_rows(
            wide.as_strided((2, 16, 8), (stride, 8, 1)), 3, peers, 0, 0
        )


def test_row_counts_and_offsets_do_not_recompile():
    heads, padded, dim, world = 12, 128, 512, 8
    buffers = [
        torch.empty((4200, heads, dim), device="cuda").bfloat16() for _ in range(world)
    ]
    peers = torch.tensor(
        [b.data_ptr() for b in buffers], dtype=torch.int64, device="cuda"
    )

    def push(rows, first_row, rank):
        attended = torch.randn(rows, padded, dim, device="cuda").bfloat16()
        triton_push_head_rows(attended, heads, peers, first_row, rank)

    push(16, 0, 0)
    with assert_no_triton_compile(_push_head_rows_kernel):
        for rows, first_row, rank in (
            (1, 3, 1),
            (1000, 1000, 1),
            (1025, 2050, 2),
            (7, 4007, 7),
        ):
            push(rows, first_row, rank)
