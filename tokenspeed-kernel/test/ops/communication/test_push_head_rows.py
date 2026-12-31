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
@pytest.mark.parametrize("world,heads,padded,dim", [(8, 12, 128, 512), (4, 3, 16, 64)])
@pytest.mark.parametrize("rank", [0, 3])
def test_every_peer_gets_its_heads_of_this_rank_rows(
    rows, world, heads, padded, dim, rank
):
    # Peers are separate buffers of one GPU; this rank's rows land at its offset in each.
    first_row, total = 5, rows + 11
    attended = torch.randn(rows, padded, dim, device="cuda").bfloat16()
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


def test_the_push_refuses_a_layout_it_does_not_read():
    attended = torch.randn(4, 16, 8, device="cuda").bfloat16()
    peers = torch.zeros(4, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError):
        triton_push_head_rows(attended.transpose(1, 2), 3, peers, 0, 0)
    with pytest.raises(ValueError):
        triton_push_head_rows(attended, 5, peers, 0, 0)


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
