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

"""A KVP group's head-sharded combine through its prepared value tail.

Where ``prepare_decode_exchange`` prepared the group's value tail,
``combine_attention_partials`` of BF16 latent partials without a sink runs
the tail's merge: one launch, one mailbox use per mailbox of rows, with the
bits of the records all-to-all and combine, eager and under CUDA graph replay
with new inputs. A sink, the head-replicated form or another width keep the
generic exchange.
"""

import gc
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=120,
    suite="runtime-2gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="the value tail is an NVIDIA NVLink path",
    exclusive_group="process-groups",
)

_HEADS, _LATENT, _ROWS = 12, 512, 64


def _partials(tokens: int, degree: int, seed: int, device, width: int = _LATENT):
    """Every gathered head's BF16 partials and natural-log LSEs, some empty."""
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (tokens, degree * _HEADS)
    output = torch.randn((*shape, width), device=device, generator=generator)
    lse = torch.randn(shape, device=device, generator=generator) * 4
    lse.view(-1)[::7] = -float("inf")
    return output.to(torch.bfloat16), lse


def _worker(rank: int, degree: int, rendezvous: str) -> None:
    """One rank of the group; every rank makes the same collective calls.

    Each rank prepares the value tail, then checks that every partials size
    merges through it, one mailbox use per mailbox of rows, bit for bit with
    the generic NCCL exchange, and that wider, sink and all-heads calls keep the
    generic path without a tail call. Last, it captures a merge of several
    rounds in a CUDA graph and replays it on fresh inputs against the generic
    exchange.
    """
    torch.cuda.set_device(rank)
    from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
        combine_dcp_attention_partials,
        dispatch_dcp_attention_partials,
    )
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.attention.dcp import comm

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=degree,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    try:
        gather_fabric_map()
        group = tuple(range(degree))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group(
            "gloo", group, dist.new_group(backend="gloo")
        )
        backend = AutoBackend()
        set_global_backend(backend)
        comm.prepare_decode_exchange(
            group,
            120,
            value_heads=_HEADS,
            decode_rows=_ROWS,
            float_words=False,
            pull_bytes=0,
            score_pull_bytes=0,
        )
        tail = comm._VALUE_TAILS[group]

        def calls() -> int:
            """The tail's device call count: which combines it ran."""
            torch.cuda.synchronize()
            return int(tail.mailbox.ctrl[0])

        def generic(output: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
            records = dispatch_dcp_attention_partials(output, lse, degree=degree)
            received = torch.empty_like(records)
            backend.nccl.all_to_all_single(received.flatten(), records.flatten(), group)
            return combine_dcp_attention_partials(
                received,
                head_dim=output.shape[-1],
                partial_dtype=output.dtype,
                output_dtype=output.dtype,
                sink=None,
            )

        def combine(output: torch.Tensor, lse: torch.Tensor, **form) -> torch.Tensor:
            return comm.combine_attention_partials(
                output, lse, group=group, rank=rank, **form
            )

        head_sharded = dict(sink=None, keep_all_heads=False)
        # Every size takes it, bit for bit: one mailbox use per mailbox of rows.
        sizes = (1, 17, _ROWS, _ROWS + 1, 5 * _ROWS - 3, 512, 513, 1024, 2014, 2048, 8192, 16384)  # fmt: skip
        for seed, tokens in enumerate(sizes):
            output, lse = _partials(tokens, degree, 100 + 10 * seed + rank, device)
            before = calls()
            combined = combine(output, lse, **head_sharded)
            assert calls() == before + -(-tokens // _ROWS)
            assert combined.shape == (tokens, _HEADS, _LATENT)
            assert torch.equal(combined.view(torch.int16), generic(output, lse).view(torch.int16))  # fmt: skip
        # Another width, a sink or every head keep the generic path.
        before = calls()
        output, lse = _partials(8, degree, 50 + rank, device, width=128)
        assert torch.equal(combine(output, lse, **head_sharded), generic(output, lse))
        output, lse = _partials(8, degree, 60 + rank, device)
        sink = torch.zeros(_HEADS, device=device)
        combine(output, lse, sink=sink, keep_all_heads=False)
        combine(output, lse, sink=None, keep_all_heads=True)
        assert calls() == before

        # Graph replays with new inputs.
        streamed = 2 * _ROWS + 7
        output, lse = _partials(streamed, degree, 70 + rank, device)
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            combine(output, lse, **head_sharded)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            combined = combine(output, lse, **head_sharded)
        for seed in (80, 90):
            fresh_output, fresh_lse = _partials(streamed, degree, seed + rank, device)
            output.copy_(fresh_output)
            lse.copy_(fresh_lse)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(combined, generic(output, lse))
        dist.barrier()
        graph.reset()
        set_global_backend(backend.nccl)
        del backend
        gc.collect()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _value_tail_supported() -> bool:
    return torch.cuda.get_device_capability() in ((10, 0), (10, 3), (10, 7))


@pytest.mark.parametrize("degree", [2, 4])
def test_a_prepared_value_tail_merges_head_sharded_partials(degree, tmp_path):
    if torch.cuda.device_count() < degree:
        pytest.skip(f"needs {degree} GPUs")
    if not _value_tail_supported():
        pytest.skip("the value tail runs on SM100, SM103 and SM107")
    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(_worker, args=(degree, rendezvous), nprocs=degree, join=True)
