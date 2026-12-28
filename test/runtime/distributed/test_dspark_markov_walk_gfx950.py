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

"""The one-launch DSpark greedy walk over four vocabulary shards (gfx950).

Every rank prepares the head group's ordinary Iris reductions and word MAX
as startup does, then a drafter's one-launch walk
(``DSpark.prepare_communication``). Its walks draw the tokens of a drafter
that keeps a shard-key launch and a word MAX a step, bit for bit, eagerly
and under CUDA-graph replay, across shards whose rows tie, hold NaN or
infinities; rows past the walk's keep the step loop, as does a head whose
processor projects FP32 logits (Ergo's).
"""

import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tokenspeed.runtime.distributed.mapping import Mapping

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=90, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD = 4
# A rank of 512 and 4096 columns a shard: the one-launch walk's geometry.
_VOCAB, _RANK, _WIDTH, _HIDDEN = WORLD * 4096, 512, 7, 64
# One past the walk's rows (WALK_MAX_ROWS).
_ROWS = 17


def _drafter(mapping: Mapping, device: torch.device, *, fp32_logits: bool):
    from test.runtime.block_draft_test_utils import bind_greedy_block

    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.models.dspark import VanillaMarkov
    from tokenspeed.runtime.models.ergo import ErgoLogitsProcessor

    tp = {
        "tp_rank": mapping.attn.tp_rank,
        "tp_size": mapping.attn.tp_size,
        "tp_group": mapping.attn.tp_group,
    }
    drafter = DSpark.__new__(DSpark)
    drafter.logits_processor = (
        ErgoLogitsProcessor if fp32_logits else LogitsProcessor
    )(
        PretrainedConfig(vocab_size=_VOCAB),
        dp_lm_head_tp=False,
        attn_tp_size=mapping.attn.tp_size,
        **tp,
    )
    drafter.lm_head = (
        ParallelLMHead(
            _VOCAB, _HIDDEN, params_dtype=torch.bfloat16, padding_size=1, **tp
        )
        .to(device)
        .requires_grad_(False)
    )
    drafter.draft_sampler = None
    drafter._samples_vocab_shard = False
    drafter._greedy_workspace = None
    drafter._greedy_keys = drafter._greedy_gathered_keys = None
    drafter._markov_walk = None
    drafter.markov_head = VanillaMarkov(vocab_size=_VOCAB, markov_rank=_RANK).to(
        device=device, dtype=torch.bfloat16
    )
    drafter.markov_head.requires_grad_(False)
    bind_greedy_block(drafter, _ROWS, _WIDTH, _VOCAB, device, point_proposals=True)
    assert drafter._greedy_keys is not None
    return drafter


def _block_logits(seed: int) -> torch.Tensor:
    """The same random rows on every rank, and rows whose greedy rule spans
    the shards."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(_WIDTH - 1, _ROWS, _VOCAB, generator=generator) * 3
    shard = _VOCAB // WORLD
    # Equal winners on every shard (with equal Markov rows): the lowest id wins.
    logits[:, 0] = -4.0
    logits[:, 0, 5::shard] = 30.0
    # NaN on the first two shards, -inf on the others: the first -inf column wins.
    logits[:, 1, : 2 * shard] = torch.nan
    logits[:, 1, 2 * shard :] = -torch.inf
    logits[:, 2] = -torch.inf
    logits[:, 3] = torch.nan
    logits[:, 4, 3 * shard + 77] = torch.inf
    return logits.to(torch.bfloat16)


def _check_walk(mapping: Mapping, device: torch.device) -> None:
    rank = mapping.attn.tp_rank
    torch.manual_seed(11)
    walker = _drafter(mapping, device, fp32_logits=False)
    stepper = _drafter(mapping, device, fp32_logits=False)
    weight = walker.markov_head.markov_w2.weight
    for column in range(5, _VOCAB, _VOCAB // WORLD):
        weight[column].copy_(weight[5])
    stepper.markov_head.load_state_dict(walker.markov_head.state_dict())
    walker.prepare_communication()
    walk = walker._markov_walk
    assert walk is not None and walk.max_rows == _ROWS - 1
    columns = slice(rank * (_VOCAB // WORLD), (rank + 1) * (_VOCAB // WORLD))
    shard_logits = _block_logits(seed=3)[:, :, columns].to(device).contiguous()
    anchors = torch.arange(_ROWS, dtype=torch.int32, device=device) * 911
    anchors[0], anchors[1] = -1, _VOCAB + 40
    hidden = shard_logits.new_empty(_ROWS, _WIDTH - 1, 0)
    expected = anchors.new_empty(_ROWS, _WIDTH)
    actual = anchors.new_empty(_ROWS, _WIDTH)
    shard = _VOCAB // WORLD
    edge = anchors.new_tensor([5, 2 * shard, 0, 0, 3 * shard + 77])

    def run(drafter, out, count):
        drafter._sample_block(
            hidden[:count],
            anchors[:count, None],
            out[:count],
            block_logits=shard_logits[:, :count],
        )

    def calls() -> int:
        torch.cuda.synchronize(device)
        return int(walk.calls)

    for count in (_ROWS - 1, 1, 3, _ROWS):
        run(stepper, expected, count)
        before = calls()
        actual.fill_(-1)
        run(walker, actual, count)
        steps = calls() - before
        # The walk takes its rows in one launch; more keep the step loop.
        assert steps == (_WIDTH - 1 if count < _ROWS else 0), count
        assert torch.equal(actual[:count], expected[:count]), count
        rows = min(count, edge.numel())
        assert (actual[:rows, 1:] == edge[:rows, None]).all(), count
    assert not walk.slots.any()

    graphs = []
    try:
        for count in (1, _ROWS - 1):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run(walker, actual, count)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            graphs.append(graph)
            with torch.cuda.graph(graph, stream=stream):
                run(walker, actual, count)
            for seed in range(3):
                fresh = _block_logits(seed=17 + seed)[:, :, columns]
                shard_logits.copy_(fresh.to(device))
                run(stepper, expected, count)
                actual.fill_(-1)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.equal(actual[:count], expected[:count]), (count, seed)
    finally:
        for graph in graphs:
            graph.reset()
    assert not walk.slots.any()


def _check_fp32_projection(mapping: Mapping, device: torch.device) -> None:
    """A head projected into FP32 keeps the step loop on a group that
    prepares the walk, and draws the step loop's tokens."""
    rank = mapping.attn.tp_rank
    torch.manual_seed(13)
    walker = _drafter(mapping, device, fp32_logits=True)
    stepper = _drafter(mapping, device, fp32_logits=True)
    stepper.markov_head.load_state_dict(walker.markov_head.state_dict())
    generator = torch.Generator().manual_seed(17)
    weight = torch.randn(_VOCAB, _HIDDEN, generator=generator).bfloat16()
    shard = _VOCAB // WORLD
    for drafter in (walker, stepper):
        drafter.lm_head.weight.copy_(weight[rank * shard : (rank + 1) * shard])
    walker.prepare_communication()
    assert walker._markov_walk is None
    hidden = torch.randn(_ROWS, _WIDTH - 1, _HIDDEN, generator=generator)
    hidden = hidden.bfloat16().to(device)
    anchors = torch.arange(_ROWS, dtype=torch.int32, device=device) * 577
    expected = anchors.new_empty(_ROWS, _WIDTH)
    actual = anchors.new_empty(_ROWS, _WIDTH)
    for count in (_ROWS - 1, 1):
        stepper._sample_block(hidden[:count], anchors[:count, None], expected[:count])
        actual.fill_(-1)
        walker._sample_block(hidden[:count], anchors[:count, None], actual[:count])
        assert torch.equal(actual[:count], expected[:count]), count


def _worker(rank: int, rendezvous: str) -> None:
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.comm_ops import (
        prepare_all_reduce_runtime,
        prepare_word_max,
    )
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    mapping = Mapping(
        rank=rank,
        world_size=WORLD,
        attn_tp_size=WORLD,
        moe_tp_size=WORLD,
        moe_ep_size=1,
    )
    pg_manager.init_distributed(
        mapping, distributed_init_method=rendezvous, backend="nccl", device_id=device
    )
    pg_manager.init_process_group(tuple(range(WORLD)))
    global_server_args_dict["mapping"] = mapping
    initialize_comm_backend()
    # Startup's order: the ordinary reductions (which create the heap), then
    # the head group's word MAX.
    assert prepare_all_reduce_runtime(
        mapping.all_reduce_groups, torch.bfloat16, backend=None
    )
    assert prepare_word_max(mapping.attn.tp_group, _ROWS, backend=None)
    with torch.inference_mode():
        _check_walk(mapping, device)
        _check_fp32_projection(mapping, device)
    # Clean runs only: a rank that failed a check exits at once, so mp.spawn
    # stops the peers that wait in a walk's exchange for its keys.
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.version.hip is None, reason="Iris runs on AMD")
def test_one_launch_walk_draws_the_step_loops_tokens(tmp_path):
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("the one-launch walk runs on gfx950")
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    mp.spawn(
        _worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=WORLD, join=True
    )
