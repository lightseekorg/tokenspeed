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

"""A greedy draft head's distributed argmax, prepared at startup, on two GPUs.

``prepare_communication`` gives a greedy DFlash drafter over a vocab-sharded
head the group's distributed argmax wherever the platform builds one; its
proposals are then the full-vocabulary argmax, the lowest id on a tie across
shards, eagerly and from a captured graph. A sampling drafter prepares none.
"""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))  # ``ci_system``
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-2gpu", exclusive_group="process-groups")

_VOCAB, _HIDDEN, _MAX_BS, _SPEC_NUM_TOKENS, _ROWS = 32768, 64, 4, 4, 6
_GROUP = (0, 1)


def _drafter(head, processor, draft_sampler):
    """A DFlash drafter carrying only its greedy head's state."""
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    drafter = DFlash.__new__(DFlash)
    drafter.lm_head = head
    drafter.logits_processor = processor
    drafter.draft_sampler = draft_sampler
    drafter.input_buffers = SimpleNamespace(max_bs=_MAX_BS)
    drafter._head_max_bs = _MAX_BS
    drafter._shares_dp_head = False
    drafter.spec_num_tokens = _SPEC_NUM_TOKENS
    drafter._dist_argmax_state = None
    drafter._greedy_gathered_max = None
    drafter._greedy_gathered_ids = None
    drafter._greedy_gather_cap = 0
    return drafter


def _reference(hidden: torch.Tensor, shard: torch.Tensor) -> torch.Tensor:
    """The argmax of the gathered rows of every rank's shard logits."""
    local = hidden @ shard.T
    gathered = [torch.empty_like(local) for _ in _GROUP]
    dist.all_gather(gathered, local)
    return torch.cat(gathered, dim=-1).argmax(dim=-1).to(torch.int32)


def _case(rank: int) -> None:
    from transformers import PretrainedConfig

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

    sampling = _drafter(head, processor, draft_sampler=object())
    sampling.prepare_communication()
    assert sampling._dist_argmax_state is None

    greedy = _drafter(head, processor, draft_sampler=None)
    greedy.prepare_communication()
    platform_state = processor.acquire_dist_argmax_state(
        head,
        max_M=_MAX_BS * (_SPEC_NUM_TOKENS - 1),
        skip_ping_pong=False,
        dtype=torch.bfloat16,
    )
    assert greedy._dist_argmax_state is platform_state

    hidden = torch.randn(_ROWS, _HIDDEN, device=device, generator=generator).bfloat16()
    hidden[0] = 1
    expected = _reference(hidden, shard)
    assert expected[0].item() == 0
    torch.testing.assert_close(
        greedy._greedy_argmax_vocab_parallel(hidden), expected, rtol=0, atol=0
    )

    out = torch.empty(_ROWS, dtype=torch.int32, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        greedy._greedy_argmax_vocab_parallel(hidden, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        greedy._greedy_argmax_vocab_parallel(hidden, out=out)
    for seed in range(3):
        rows = torch.Generator(device=device).manual_seed(seed)
        hidden.copy_(torch.randn(_ROWS, _HIDDEN, device=device, generator=rows))
        graph.replay()
        torch.testing.assert_close(out, _reference(hidden, shard), rtol=0, atol=0)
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


def test_a_greedy_draft_head_argmaxes_with_its_prepared_state(tmp_path):
    if torch.version.cuda is None or torch.cuda.device_count() < 2:
        pytest.skip("requires two NVIDIA GPUs")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=len(_GROUP),
        join=True,
    )
