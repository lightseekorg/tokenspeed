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

"""The Iris MXFP8 row gather reads every row from the rank that owns it,
including rows past 2**31 bytes into a shard, without recompiling."""

import traceback

import pytest
import torch
import torch.distributed as dist
from iris_dist_utils import get_open_port, skip_if_unsupported, spawn_and_collect
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the Iris row gather requires gfx950"
)

WORLD_SIZE = 4
DIM = 256
WIDTH = DIM + DIM // 32


def _worker(rank, world_size, port, error_dict):
    try:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://localhost:{port}",
            rank=rank,
            world_size=world_size,
            device_id=device,
        )
        _check(rank, world_size, device)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _check(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.row_gather import (
        _iris_mxfp8_row_gather_kernel,
    )
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_row_shards,
        iris_mxfp8_row_gather,
    )
    from utils import assert_no_triton_compile

    # A small table, and one whose shards pass 2**31 bytes (8.2M rows of 264).
    small = 1_000_003
    large_rows_per_rank = (1 << 31) // WIDTH + 4096
    large = large_rows_per_rank * world_size - 5
    _, shards, bases, offsets = create_iris_row_shards(
        [(-(-small // world_size), WIDTH), (large_rows_per_rank, WIDTH)], device
    )
    tables = []
    for rows, shard, offset in zip((small, large), shards, offsets):
        per_rank = shard.shape[0]
        generator = torch.Generator(device=device).manual_seed(1234 + rank)
        shard.copy_(
            torch.randint(
                0,
                256,
                shard.shape,
                dtype=torch.uint8,
                device=device,
                generator=generator,
            )
        )
        tables.append((rows, per_rank, shard, offset))
    torch.cuda.synchronize()
    dist.barrier()

    def owner_rows(per_rank, shard, ids):
        """Every looked-up row, fetched from its owner through RCCL."""
        flat = ids.reshape(-1).clamp(min=0)
        rows = torch.empty(flat.numel(), WIDTH, dtype=torch.uint8, device=device)
        for owner in range(world_size):
            local = (flat - owner * per_rank).clamp(0, per_rank - 1)
            part = shard[local] if owner == rank else torch.empty_like(rows)
            dist.broadcast(part, src=owner)
            mine = (flat // per_rank) == owner
            rows[mine] = part[mine]
        return rows.view(*ids.shape, WIDTH)

    def check(rows, per_rank, shard, offset, ids):
        codes, scales = iris_mxfp8_row_gather(bases, offset, per_rank, rows, DIM, ids)
        valid = (ids >= 0) & (ids < rows)
        expected = owner_rows(per_rank, shard, ids)
        tokens, columns = ids.shape
        want_codes = torch.where(valid[..., None], expected[..., :DIM], 0)
        want_scales = torch.where(valid[..., None], expected[..., DIM:], 105)
        assert torch.equal(codes.view(torch.uint8), want_codes.reshape(tokens, -1))
        assert torch.equal(scales, want_scales.reshape(tokens, -1))

    generator = torch.Generator(device=device).manual_seed(7)
    rows, per_rank, shard, offset = tables[0]
    check(
        rows,
        per_rank,
        shard,
        offset,
        torch.zeros(1, 24, dtype=torch.int64, device=device),
    )
    with assert_no_triton_compile(_iris_mxfp8_row_gather_kernel):
        for tokens, columns in ((1, 24), (7, 24), (64, 24), (8192, 24), (3, 5)):
            ids = torch.randint(
                -3, rows + 3, (tokens, columns), device=device, generator=generator
            )
            check(rows, per_rank, shard, offset, ids)
            # Strided ids.
            check(rows, per_rank, shard, offset, torch.cat([ids, ids], 1)[:, ::2])
    # int32 ids compile once, then serve every shape.
    check(rows, per_rank, shard, offset, ids.to(torch.int32))
    # The far end of the large shards, past 2**31 bytes into each.
    rows, per_rank, shard, offset = tables[1]
    tail = torch.arange(per_rank - 64, per_rank, device=device)
    ids = torch.cat([owner * per_rank + tail for owner in range(world_size)])
    ids = torch.cat([ids, torch.tensor([rows - 1, rows, -1], device=device)])
    check(rows, per_rank, shard, offset, ids.view(-1, 1))
    torch.cuda.synchronize()


def test_iris_row_gather():
    skip_if_unsupported(WORLD_SIZE, "Iris row gather tests")
    spawn_and_collect(_worker, (WORLD_SIZE, get_open_port()), WORLD_SIZE)
