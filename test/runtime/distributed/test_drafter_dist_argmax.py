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

"""Greedy DFlash records full-vocabulary winners over two shards, including ties."""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))  # ``ci_system``
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="runtime-2gpu", exclusive_group="process-groups")

_VOCAB, _HIDDEN, _BS, _WIDTH = 32768, 64, 2, 4
_GROUP = (0, 1)


def _reference(hidden: torch.Tensor, shard: torch.Tensor) -> torch.Tensor:
    """The argmax of the gathered rows of every rank's shard logits."""
    local = hidden @ shard.T
    gathered = [torch.empty_like(local) for _ in _GROUP]
    dist.all_gather(gathered, local)
    return torch.cat(gathered, dim=-1).argmax(dim=-1).to(torch.int32)


def _case(rank: int) -> None:
    from test.runtime.block_draft_test_utils import bind_greedy_block

    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    device = torch.device("cuda", rank)
    processor = LogitsProcessor(
        PretrainedConfig(vocab_size=_VOCAB),
        tp_rank=rank,
        tp_size=len(_GROUP),
        tp_group=_GROUP,
        attn_tp_size=len(_GROUP),
        dp_lm_head_tp=False,
    )
    head = (
        ParallelLMHead(
            _VOCAB,
            _HIDDEN,
            params_dtype=torch.bfloat16,
            padding_size=1,
            tp_rank=rank,
            tp_size=len(_GROUP),
            tp_group=_GROUP,
        )
        .to(device)
        .requires_grad_(False)
    )
    generator = torch.Generator(device=device).manual_seed(7)
    weights = torch.randn(
        _VOCAB, _HIDDEN, device=device, generator=generator
    ).bfloat16()
    # The first and last ids, on different ranks, tie on an all-ones row.
    weights[0] = weights[-1] = 1
    width = _VOCAB // len(_GROUP)
    shard = weights[rank * width : (rank + 1) * width]
    head.weight.copy_(shard)

    drafter = DFlash.__new__(DFlash)
    drafter.hidden_size = _HIDDEN
    drafter.lm_head, drafter.logits_processor = head, processor
    states, slots = bind_greedy_block(
        drafter,
        _BS,
        _WIDTH,
        _VOCAB,
        device,
        point_proposals=False,
        shares_dp_head=False,
    )
    processor.prepare_communication(head)
    hidden = torch.randn(
        _BS, _WIDTH, _HIDDEN, device=device, generator=generator
    ).bfloat16()
    hidden[0, 1] = 1
    anchors = torch.zeros(_BS, _WIDTH, dtype=torch.int32, device=device)
    out = torch.empty_like(anchors)

    def run():
        drafter._sample_block(hidden, anchors, out)

    def check():
        rows = hidden[:, 1:].reshape(-1, _HIDDEN)
        expected = _reference(rows, shard).view(_BS, _WIDTH - 1)
        assert torch.equal(out[:, 1:], expected)
        assert not states.invalid_draft_rows(slots, expected).any()
        q = torch.nn.functional.one_hot(expected.long(), _VOCAB).float()
        assert torch.equal(states.draft_probs[slots, :-1], q)

    run()
    check()
    assert out[0, 1].item() == 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for seed in range(3):
        rows = torch.Generator(device=device).manual_seed(seed)
        hidden.copy_(torch.randn(hidden.shape, device=device, generator=rows))
        states.reset_draft_probs(slots)
        graph.replay()
        check()
    graph.reset()


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=len(_GROUP),
        device_id=torch.device("cuda", rank),
        timeout=timedelta(seconds=120),
    )
    process_group_manager.register_process_group("nccl", _GROUP, dist.group.WORLD)
    set_global_backend(NcclBackend())
    _case(rank)
    # Clean runs only: a failed run's pending collective would hang teardown.
    dist.destroy_process_group()


def test_greedy_block_records_sharded_winners_on_replay(tmp_path):
    if torch.version.cuda is None or torch.cuda.device_count() < 2:
        pytest.skip("requires two NVIDIA GPUs")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=len(_GROUP),
        join=True,
    )
