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

"""A vocabulary-parallel embedding's lookup over a real four-rank Iris group
(CDNA4): the shard gather writes its partial into the all-reduce's producer
memory, which the reduction reads in place.

With the group's reduction prepared as the server prepares it, every row is
the full table's row bit for bit (one shard holds it, the others add zero),
no staging copy runs, the result stays valid across later lookups (it is not
the producer memory the next lookup overwrites), and a captured lookup
replays with new ids.
"""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD = 4
# GLM-5.3-Flash's table: 154880 tokens of 4096.
VOCAB, HIDDEN = 154880, 4096
ROWS = (1, 6, 16, 48)


def _ids(rows, seed):
    """The same ids on every rank, shard boundaries included."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (rows,), generator=generator)
    edges = torch.tensor([0, VOCAB // WORLD - 1, VOCAB // WORLD, VOCAB - 1])
    ids[: min(rows, 4)] = edges[: min(rows, 4)]
    return ids


def _kernel_names(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return {
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    }


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD,
        device_id=device,
        timeout=timedelta(seconds=300),
    )
    graph = None
    try:
        group = tuple(range(WORLD))
        coordination = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group("gloo", group, coordination)
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        assert prepare_all_reduce_runtime([group], torch.bfloat16, backend=None)

        table = (
            torch.randn(
                VOCAB, HIDDEN, generator=torch.Generator(device=device).manual_seed(0),
                device=device,
            )
            .bfloat16()
        )  # fmt: skip
        # Negative zeros sum to positive zero across the shards, as the
        # reduction of a shard's row with the others' zero rows does.
        table[7, :8] = -0.0
        embedding = (
            VocabParallelEmbedding(
                VOCAB,
                HIDDEN,
                params_dtype=torch.bfloat16,
                tp_rank=rank,
                tp_size=WORLD,
                tp_group=group,
            )
            .to(device)
            .requires_grad_(False)
        )
        shard = VOCAB // WORLD
        embedding.weight.copy_(table[rank * shard : (rank + 1) * shard])

        def expected(ids):
            # x + 0.0 turns -0.0 into +0.0, as the group sum does.
            return table[ids] + 0.0

        earlier = []
        for rows in ROWS:
            ids = _ids(rows, rows).to(device)
            out = embedding(ids)
            assert torch.equal(out, expected(ids)), f"rows={rows}"
            kernels = _kernel_names(lambda: embedding(ids))
            assert not any("copyBuffer" in k for k in kernels), sorted(kernels)
            earlier.append((ids, out))
        # Later lookups reuse the producer memory, not the results.
        for ids, out in earlier:
            assert torch.equal(out, expected(ids))

        rows = 6
        ids = _ids(rows, 1).to(device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                embedding(ids)
        torch.cuda.current_stream().wait_stream(stream)
        dist.barrier(group=coordination)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = embedding(ids)
        for seed in (2, 3):
            ids.copy_(_ids(rows, seed))
            dist.barrier(group=coordination)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured, expected(ids)), f"replay {seed}"
        dist.barrier(group=coordination)
    finally:
        if graph is not None:
            graph.reset()
        dist.destroy_process_group()


def test_vocab_parallel_embedding_reduces_in_producer_memory(tmp_path):
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    if not current_platform().is_cdna4:
        pytest.skip("the Iris producer-direct all-reduce runs on CDNA4")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=WORLD,
        join=True,
    )
