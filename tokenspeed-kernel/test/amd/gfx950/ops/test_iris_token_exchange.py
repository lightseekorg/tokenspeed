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

"""The Iris token-aware all-gather and reduce-scatter match RCCL and the
rank-ordered FP32 sum for any token mix, without recompiling."""

import random
import traceback

import pytest
import torch
import torch.distributed as dist
from iris_dist_utils import get_open_port, skip_if_unsupported, spawn_and_collect
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the Iris token exchange requires gfx950"
)

WORLD_SIZE = 4


def _worker(rank, world_size, port, check, error_dict):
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
        check(rank, world_size, device)
    except Exception:
        error_dict[rank] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _exchange(world_size, device, max_elements):
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_heap,
        create_iris_token_exchange,
        discover_iris_world,
        iris_token_exchange_heap_bytes,
        reserve_iris_heap,
    )

    discover_iris_world()
    reserve_iris_heap("test", iris_token_exchange_heap_bytes(max_elements, world_size))
    create_iris_heap()
    return create_iris_token_exchange(
        dist.group.WORLD, dist.get_rank(), device, max_elements
    )


def _reference_gather(x, counts, device):
    width = x.shape[1]
    pad = max(max(counts), 1)
    padded = torch.zeros(pad, width, device=device, dtype=x.dtype)
    padded[: x.shape[0]] = x
    parts = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(parts, padded)
    return torch.cat([part[:count] for part, count in zip(parts, counts)])


def _reference_scatter(y, counts, rank):
    parts = [torch.empty_like(y) for _ in counts]
    dist.all_gather(parts, y)
    total = parts[0].float()
    for part in parts[1:]:
        total = total + part.float()
    start = sum(counts[:rank])
    return total[start : start + counts[rank]].to(y.dtype)


def _mixes_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.token_exchange import (
        _iris_token_all_gather,
        _iris_token_reduce_scatter,
    )
    from utils import assert_no_triton_compile

    exchange = _exchange(world_size, device, 8192 * world_size * 5128)
    rng = random.Random(7)
    torch.manual_seed(100 + rank)

    def check(counts, width):
        x = torch.randn(counts[rank], width, device=device, dtype=torch.bfloat16)
        out = exchange.all_gather(x, counts)
        assert torch.equal(out, _reference_gather(x, counts, device)), counts
        y = torch.randn(sum(counts), width, device=device, dtype=torch.bfloat16)
        out = exchange.reduce_scatter(y, counts)
        assert torch.equal(out, _reference_scatter(y, counts, rank)), counts

    # Every width the sweep uses compiles once; the counts then never recompile.
    for width in (64, 5120, 5128):
        check([1] * world_size, width)
    with assert_no_triton_compile(_iris_token_all_gather, _iris_token_reduce_scatter):
        for _ in range(120):
            width = rng.choice((64, 5120, 5128))
            pick = rng.random()
            if pick < 0.3:
                counts = [rng.randint(0, 8) for _ in range(world_size)]
            elif pick < 0.6:
                counts = [rng.randint(0, 300) for _ in range(world_size)]
            else:
                counts = [
                    rng.choice((0, 1, 8192, rng.randint(0, 8192)))
                    for _ in range(world_size)
                ]
            check(counts, width)
    torch.cuda.synchronize()


def _far_end_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.token_exchange import (
        IrisTokenExchange,
    )

    limit = IrisTokenExchange.MAX_ELEMENTS
    exchange = _exchange(world_size, device, limit)
    assert not exchange.can_run(
        torch.empty(0, 8, device=device, dtype=torch.bfloat16), limit // 8 + 1
    )
    # The last rank's rows end at the capacity, 2 KiB short of 2**31 bytes.
    width = 4096
    rows = limit // width
    counts = [8] * (world_size - 1) + [rows - 8 * (world_size - 1)]
    torch.manual_seed(rank)
    x = torch.randn(counts[rank], width, device=device, dtype=torch.bfloat16)
    out = exchange.all_gather(x, counts)
    assert out.shape == (rows, width)
    assert torch.equal(
        out[-counts[-1] :], _reference_gather(x, counts, device)[-counts[-1] :]
    )
    y = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
    out = exchange.reduce_scatter(y, counts)
    assert torch.equal(out, _reference_scatter(y, counts, rank))
    torch.cuda.synchronize()


def _capacity_worker(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris import (
        IrisGroup,
        get_or_create_context,
    )
    from tokenspeed_kernel.ops.communication._iris.token_exchange import (
        IrisTokenExchange,
    )

    ctx = get_or_create_context(heap_size=256 << 20)
    peers = IrisGroup(ctx, dist.group.WORLD, rank, device)
    with pytest.raises(ValueError, match="32-bit"):
        IrisTokenExchange(peers, IrisTokenExchange.MAX_ELEMENTS + 1)


@pytest.mark.parametrize("check", [_mixes_worker, _far_end_worker, _capacity_worker])
def test_iris_token_exchange(check):
    skip_if_unsupported(WORLD_SIZE, "Iris token exchange tests")
    spawn_and_collect(_worker, (WORLD_SIZE, get_open_port(), check), WORLD_SIZE)
