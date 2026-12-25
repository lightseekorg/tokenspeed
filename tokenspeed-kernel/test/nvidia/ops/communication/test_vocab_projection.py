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


from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.communication._triton.vocab_projection import (
    _gather_hidden,
    _scatter_vocab,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA GPU required",
)


def test_gather_hidden_keeps_rank_order_without_recompilation():
    world, width = 4, 1032
    src = torch.randn(world, 32, width, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(world, world * 32, width, device="cuda", dtype=torch.bfloat16)
    peers = torch.tensor(
        [part.data_ptr() for part in out], device="cuda", dtype=torch.int64
    )

    def gather(rows):
        out.zero_()
        for rank in range(world):
            _gather_hidden[(world, rows, 2)](
                src[rank], peers, rows, width, rank, 1024, num_warps=4
            )
        expected = src[:, :rows].reshape(world * rows, width)
        torch.testing.assert_close(
            out[:, : world * rows], expected.expand(world, -1, -1), rtol=0, atol=0
        )
        assert not out[:, world * rows :].count_nonzero()

    gather(12)
    with assert_no_triton_compile(_gather_hidden):
        for rows in (1, 5, 16, 27, 32):
            gather(rows)


def test_gather_hidden_indexes_wide_rank_offsets():
    if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("needs space for a 4 GiB allocation")
    rank, rows, width = 2, 1 << 20, 1024
    src = torch.randn(1, width, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(rank * rows + 1, width, device="cuda", dtype=torch.bfloat16)
    peers = torch.tensor([out.data_ptr()], device="cuda", dtype=torch.int64)
    # Launch only the first row of rank 2's slice, at element 2**31.
    _gather_hidden[(1, 1, 1)](src, peers, rows, width, rank, 1024, num_warps=4)
    torch.testing.assert_close(out[-1:], src, rtol=0, atol=0)


def test_scatter_vocab_preserves_neighbor_tiles_without_recompilation():
    width = 1032
    src = torch.randn(64, width, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(2, 32, width + 64, device="cuda", dtype=torch.bfloat16)
    peers = torch.tensor(
        [part.data_ptr() for part in out], device="cuda", dtype=torch.int64
    )

    def publish(rows, col):
        out.zero_()
        _scatter_vocab[(2, rows, 2)](
            src, peers, rows, width, col, width + 64, 1024, num_warps=4
        )
        torch.testing.assert_close(
            out[:, :rows, col : col + width],
            src[: rows * 2].view(2, rows, width),
            rtol=0,
            atol=0,
        )
        assert not out[:, :, :col].count_nonzero()
        assert not out[:, :, col + width :].count_nonzero()
        assert not out[:, rows:].count_nonzero()

    publish(12, 16)
    with assert_no_triton_compile(_scatter_vocab):
        for rows, col in [(1, 0), (5, 8), (16, 24), (27, 32), (32, 64)]:
            publish(rows, col)


def test_scatter_vocab_indexes_wide_output_rows():
    if torch.cuda.mem_get_info()[0] < 6 * 1024**3:
        pytest.skip("needs space for a 4 GiB allocation")
    width, stride = 256, 1 << 30
    out = torch.empty_strided(
        (3, width), (stride, 1), device="cuda", dtype=torch.bfloat16
    )
    src = torch.randn(3, width, device="cuda", dtype=torch.bfloat16)
    peers = torch.tensor([out.data_ptr()], device="cuda", dtype=torch.int64)
    _scatter_vocab[(1, 3, 1)](src, peers, 3, width, 0, stride, 1024, num_warps=4)
    torch.testing.assert_close(out, src, rtol=0, atol=0)
