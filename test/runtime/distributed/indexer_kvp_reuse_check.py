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

"""Real eight-rank packed Indexer reuse checks and gather microbenchmark.

Run with torchrun --standalone --nproc-per-node=8 on an otherwise idle host.
"""

import json
import os
import time

import torch
import torch.distributed as dist

from tokenspeed.runtime.distributed.comm_backend import set_global_backend
from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg,
)
from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement
from tokenspeed.runtime.layers.attention.deepseek_v41_kvp import (
    PrefillIndexHistoryCache,
    gather_paged_history,
    index_history_reuse_bytes,
)


def main():
    world = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    mapping = Mapping(
        rank=rank,
        world_size=world,
        attn_tp_size=world,
        attn_dp_size=1,
        attn_qcp_size=world,
        attn_kvp_size=world,
        mqcp_size=1,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=world,
        nnodes=1,
    )
    pg.init_distributed(mapping, timeout=180, device_id=device)
    pg.init_process_group(mapping.attn.kvp_group)
    set_global_backend(NcclBackend())
    checks = 0
    results = []
    for rows in [1, 65, 1057, 1048576]:
        pages = (rows + 63) // 64
        # Reversed placement exercises non-monotonic physical pages.
        host_table = torch.arange(pages, 0, -1, dtype=torch.int32)
        table = host_table.to(device)
        virtual = table.long()[:, None] * 64 + torch.arange(64, device=device)
        virtual = virtual.flatten()
        logical = torch.arange(pages * 64, device=device)
        expected = (
            (logical[:, None] * 13 + torch.arange(132, device=device)) % 256
        ).byte()
        mine = (virtual // 64 - 1) % world == rank
        local = ((virtual // 64 - 1) // world + 1) * 64 + virtual % 64
        storage = torch.zeros(
            ((pages + world - 1) // world + 1, 64, 148),
            dtype=torch.uint8,
            device=device,
        )
        cache = storage[:, :, :132]
        cache[local[mine] // 64, local[mine] % 64] = expected[mine]
        placement = CachePlacement(64, pages + 1, mapping.attn.kvp_group, rank)
        budget = index_history_reuse_bytes(rows, 132)
        reuse = PrefillIndexHistoryCache(budget)

        def read(request):
            return reuse.gather(
                cache,
                table,
                host_table,
                owner=20,
                request=request,
                rows=rows,
                placement=placement,
            )

        # The zero-query rank still visits once; other ranks split into a
        # different number of windows. Reindex revisits the same request.
        for request in [0, 0, 1, 2, 0]:
            first = read(request)
            for _ in range(rank):
                assert read(request) is first
            torch.testing.assert_close(
                first[1:].reshape(-1, 132), expected, rtol=0, atol=0
            )
            assert not first[0].any()
            assert reuse.retained_bytes == budget
            checks += 1
        cache.bitwise_xor_(7)
        expected.bitwise_xor_(7)
        reuse.clear()
        torch.testing.assert_close(
            read(0)[1:].reshape(-1, 132), expected, rtol=0, atol=0
        )
        checks += 1
        reuse.clear()
        if rows == 1048576:
            # Same rank-uniform eight scoring windows, with all work timed.
            for cached in [False, True]:
                samples = []
                for iteration in range(4):
                    reuse.clear()
                    dist.barrier()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(8):
                        if cached:
                            output = read(0)
                        else:
                            output = gather_paged_history(
                                cache, table, host_table, rows=rows, placement=placement
                            )
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    duration = torch.tensor(elapsed, device=device)
                    dist.all_reduce(duration, op=dist.ReduceOp.MAX)
                    if iteration:
                        samples.append(duration.item())
                    del output
                results.append(
                    dict(
                        reuse=cached,
                        seconds=samples,
                        mean_seconds=sum(samples) / len(samples),
                    )
                )
        reuse.clear()
    dist.barrier()
    if rank == 0:
        print(
            json.dumps(
                dict(checks_per_rank=checks, world=world, microbenchmark=results)
            ),
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
