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


"""Check native peer fetch against checkpoint rows, including padding and chunk reuse."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("torch_npu")
pytest.importorskip("deep_ep")
from tokenspeed_kernel.ops.embedding import publish_engram_shard
from tokenspeed_kernel.platform import current_platform


def _check_peer_rows(rank, rendezvous):
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=rendezvous, rank=rank, world_size=2)
    try:
        rows, width, columns = 507, 256, 24
        row = torch.arange(512).reshape(-1, 1)
        codes = ((row + torch.arange(width)) % 15 - 7).to(torch.float8_e4m3fn)
        scales = (125 + (row + torch.arange(width // 32)) % 5).byte()
        start = rank * 256
        fetch = publish_engram_shard(
            dist.group.WORLD,
            torch.device("npu", rank),
            codes[start : start + 256],
            scales[start : start + 256],
            rows=rows,
            columns=columns,
            capacity=4,
        )
        ids = ((torch.arange(6 * columns) * 253 + rank) % rows).reshape(6, columns)
        ids[0, :4] = torch.tensor([-1, 255, 256, rows])
        valid = (ids >= 0) & (ids < rows)
        safe = ids.masked_fill(~valid, 0)
        values = codes.float()[safe].unflatten(-1, (-1, 32))
        factors = torch.exp2(scales.float()[safe] - 127)
        expected = (values * factors.unsqueeze(-1)).flatten(-2).bfloat16()
        expected.masked_fill_(~valid.unsqueeze(-1), 0)
        expected_codes = codes.view(torch.uint8)[safe].masked_fill(
            ~valid.unsqueeze(-1), 0
        )
        expected_scales = scales[safe].masked_fill(~valid.unsqueeze(-1), 127)
        for n in (1, 6, 0, 4):
            actual_codes, actual_scales = fetch.fp8_rows(ids[:n].npu())
            torch.testing.assert_close(
                actual_codes.view(torch.uint8).cpu(), expected_codes[:n], rtol=0, atol=0
            )
            torch.testing.assert_close(
                actual_scales.cpu().view(torch.uint8),
                expected_scales[:n],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                fetch(ids[:n].npu()).cpu(), expected[:n], rtol=0, atol=0
            )
        del fetch
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not current_platform().is_ascend_950 or torch.npu.device_count() < 2,
    reason="requires two Ascend 950 devices",
)
def test_peer_engram_fetch(tmp_path):
    mp.spawn(_check_peer_rows, args=((tmp_path / "hccl").as_uri(),), nprocs=2)
