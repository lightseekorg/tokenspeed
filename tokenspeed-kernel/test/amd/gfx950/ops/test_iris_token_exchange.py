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


def _check(rank, world_size, device):
    from tokenspeed_kernel.ops.communication._iris.token_exchange import (
        IrisTokenExchange,
        _iris_token_all_gather,
        _iris_token_reduce_scatter,
    )
    from utils import assert_no_triton_compile

    limit = IrisTokenExchange.MAX_ELEMENTS
    exchange = _exchange(world_size, device, limit)
    rng = random.Random(7)
    torch.manual_seed(100 + rank)

    def check(counts, width):
        x = torch.randn(counts[rank], width, device=device, dtype=torch.bfloat16)
        out = exchange.all_gather(x, counts)
        assert torch.equal(out, _reference_gather(x, counts, device)), counts
        y = torch.randn(sum(counts), width, device=device, dtype=torch.bfloat16)
        out = exchange.reduce_scatter(y, counts)
        assert torch.equal(out, _reference_scatter(y, counts, rank)), counts

    # Random token mixes run one compiled kernel.
    check([1] * world_size, 5128)
    with assert_no_triton_compile(_iris_token_all_gather, _iris_token_reduce_scatter):
        for _ in range(20):
            counts = [rng.choice((0, 1, 7, 300, 8192)) for _ in range(world_size)]
            check(counts, 5128)
    # The last rank's rows end at the capacity, 2 KiB short of 2**31 bytes;
    # one more row is refused.
    rows = limit // 4096
    assert not exchange.can_run(
        torch.empty(0, 4096, device=device, dtype=torch.bfloat16), rows + 1
    )
    check([8] * (world_size - 1) + [rows - 8 * (world_size - 1)], 4096)
    torch.cuda.synchronize()


def test_iris_token_exchange():
    skip_if_unsupported(WORLD_SIZE, "Iris token exchange tests")
    spawn_and_collect(_worker, (WORLD_SIZE, get_open_port(), _check), WORLD_SIZE)
