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

"""Greedy DSpark point walks over two vocabulary shards draw the gathered walk's tokens,
from supplied block logits and through the head's own projection (BF16 or FP32 logits),
on a plain TP head and on an attention-DP head within one attention TP group. A scaled
DP head the shard walk cannot take keeps q and drafts through the gathered rows.

On NVIDIA the walk exchanges its keys through the NCCL backend's gather. On
gfx950 it runs the Gluon Markov step (BF16 logits, a rank of 32) and reduces
the keys through the Iris word MAX: on two ranks the pull exchange's
(``IrisBackend._pull_word_max``), the arm the Lamport word MAX leaves to
groups it does not serve.
"""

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

# A rank of 32 selects the gfx950 Markov step for the BF16 logits.
_VOCAB, _RANK, _ROWS, _WIDTH, _HIDDEN = 8192, 32, 9, 8, 64
_GROUP = (0, 1)


def _drafter(
    rank: int,
    device: torch.device,
    *,
    point_proposals: bool,
    fp32_logits: bool,
    dp_head: bool,
    logit_scale: float | None,
):
    from test.runtime.block_draft_test_utils import bind_greedy_block

    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.models.dspark import VanillaMarkov
    from tokenspeed.runtime.models.ergo import ErgoLogitsProcessor

    tp = {"tp_rank": rank, "tp_size": len(_GROUP), "tp_group": _GROUP}
    drafter = DSpark.__new__(DSpark)
    drafter.logits_processor = (
        ErgoLogitsProcessor if fp32_logits else LogitsProcessor
    )(
        PretrainedConfig(vocab_size=_VOCAB),
        skip_all_gather=dp_head,
        logit_scale=logit_scale,
        dp_lm_head_tp=dp_head,
        attn_tp_size=len(_GROUP),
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
    drafter.markov_head = VanillaMarkov(vocab_size=_VOCAB, markov_rank=_RANK).to(
        device=device, dtype=torch.bfloat16
    )
    drafter.markov_head.requires_grad_(False)
    states, slots = bind_greedy_block(
        drafter,
        _ROWS,
        _WIDTH,
        _VOCAB,
        device,
        point_proposals=point_proposals,
        shares_dp_head=dp_head,
    )
    return drafter, states, slots


def _block_logits(device: torch.device, seed: int) -> torch.Tensor:
    """Random rows, and rows whose greedy rule spans both shards."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(_WIDTH - 1, _ROWS, _VOCAB, generator=generator)
    half = _VOCAB // 2
    # Equal winners on each shard (with equal Markov rows): the lower id wins.
    logits[:, 0] = -4.0
    logits[:, 0, 5] = logits[:, 0, half + 5] = 30.0
    # NaN on rank 0's columns, -inf on rank 1's: the first -inf column wins.
    logits[:, 1, :half] = torch.nan
    logits[:, 1, half:] = -torch.inf
    logits[:, 2] = -torch.inf
    logits[:, 3] = torch.nan
    logits[:, 4, half + 77] = torch.inf
    return logits.to(device, torch.bfloat16)


def _iris_exchange_epoch() -> int | None:
    """The group's pull exchange epoch on AMD (it advances per exchange), else None."""
    if torch.version.hip is None:
        return None
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        get_global_backend,
    )

    exchange = get_global_backend().iris.pull_exchange(_GROUP)
    torch.cuda.synchronize()
    return int(exchange.state[0])


def _case(rank: int, *, dp_head: bool) -> None:
    device = torch.device("cuda", rank)
    torch.manual_seed(11)
    dense, dense_states, slots = _drafter(
        rank,
        device,
        point_proposals=False,
        fp32_logits=False,
        dp_head=dp_head,
        logit_scale=None,
    )
    shard, _, _ = _drafter(
        rank,
        device,
        point_proposals=True,
        fp32_logits=False,
        dp_head=dp_head,
        logit_scale=None,
    )
    assert dense._greedy_keys is None and shard._greedy_keys is not None
    weight = dense.markov_head.markov_w2.weight
    weight[_VOCAB // 2 + 5].copy_(weight[5])
    shard.markov_head.load_state_dict(dense.markov_head.state_dict())
    start = rank * (_VOCAB // len(_GROUP))
    columns = slice(start, start + _VOCAB // len(_GROUP))
    logits = _block_logits(device, seed=3)
    shard_logits = logits[:, :, columns].contiguous()
    anchors = torch.arange(_ROWS, dtype=torch.int32, device=device) * 911
    anchors[0], anchors[1] = -1, _VOCAB + 40
    hidden = logits.new_empty(_ROWS, _WIDTH - 1, 0)
    expected = anchors.new_empty(_ROWS, _WIDTH)
    actual = anchors.new_empty(_ROWS, _WIDTH)
    half = _VOCAB // 2
    edge = anchors.new_tensor([5, half, 0, 0, half + 77])

    def walk(count):
        dense._sample_block(
            hidden[:count],
            anchors[:count, None],
            expected[:count],
            block_logits=logits[:, :count],
        )
        shard._sample_block(
            hidden[:count],
            anchors[:count, None],
            actual[:count],
            block_logits=shard_logits[:, :count],
        )

    def check(count):
        assert torch.equal(actual[:count], expected[:count])
        rows = min(count, edge.numel())
        assert (actual[:rows, 1:] == edge[:rows, None]).all()

    if torch.version.hip is not None:
        from tokenspeed_kernel.selection import select_kernel
        from tokenspeed_kernel.signature import dense_tensor_format, format_signature

        selected = select_kernel(
            "sampling",
            "draft_markov_shard_keys",
            format_signature(logits=dense_tensor_format(torch.bfloat16)),
            traits={"rank_multiple_of_32": _RANK % 32 == 0},
        )
        assert selected.name == "gluon_draft_markov_shard_keys_gfx950"
    for count in (_ROWS, 1, 2, _ROWS):
        dense_states.reset_draft_probs(slots)
        epoch = _iris_exchange_epoch()
        walk(count)
        check(count)
        # Every greedy step's keys went through the Iris word MAX.
        assert epoch is None or _iris_exchange_epoch() != epoch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dense_states.reset_draft_probs(slots)
        walk(_ROWS)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        walk(_ROWS)
    for seed in range(3):
        fresh = _block_logits(device, seed=17 + seed)
        logits.copy_(fresh)
        shard_logits.copy_(fresh[:, :, columns])
        dense_states.reset_draft_probs(slots)
        graph.replay()
        torch.cuda.synchronize()
        check(_ROWS)
    graph.reset()
    assert not shard._greedy_workspace.keys.view(torch.int64).any()
    assert not shard._greedy_workspace.arrivals.any()


def _projection_case(rank: int, *, fp32_logits: bool, dp_head: bool) -> None:
    """Both walks project the block through the head: the shard walk with the processor's own projection."""
    device = torch.device("cuda", rank)
    torch.manual_seed(13)
    dense, dense_states, slots = _drafter(
        rank,
        device,
        point_proposals=False,
        fp32_logits=fp32_logits,
        dp_head=dp_head,
        logit_scale=None,
    )
    shard, _, _ = _drafter(
        rank,
        device,
        point_proposals=True,
        fp32_logits=fp32_logits,
        dp_head=dp_head,
        logit_scale=None,
    )
    assert shard._greedy_keys is not None
    shard.markov_head.load_state_dict(dense.markov_head.state_dict())
    generator = torch.Generator(device="cpu").manual_seed(17)
    weight = torch.randn(_VOCAB, _HIDDEN, generator=generator).bfloat16()
    width = _VOCAB // len(_GROUP)
    for drafter in (dense, shard):
        drafter.lm_head.weight.copy_(weight[rank * width : (rank + 1) * width])
    hidden = torch.randn(_ROWS, _WIDTH - 1, _HIDDEN, generator=generator)
    hidden = hidden.bfloat16().to(device)
    anchors = torch.arange(_ROWS, dtype=torch.int32, device=device) * 577
    expected = anchors.new_empty(_ROWS, _WIDTH)
    actual = anchors.new_empty(_ROWS, _WIDTH)
    for count in (_ROWS, 1, 2):
        dense_states.reset_draft_probs(slots)
        dense._sample_block(hidden[:count], anchors[:count, None], expected[:count])
        shard._sample_native_block(
            hidden[:count], anchors[:count, None], actual[:count], base_ctx=None
        )
        assert torch.equal(actual[:count], expected[:count])
    if dp_head:
        # An idle DP replica's ranks all skip the walk: no collective is left pending.
        shard._sample_native_block(
            hidden[:0], anchors[:0, None], actual[:0], base_ctx=None
        )


def _scaled_dp_head_case(rank: int) -> None:
    """A DP head within one attention TP group whose scaled logits the shard
    walk cannot take keeps q: one draft runs through the bound sampler over the
    gathered rows."""
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    device = torch.device("cuda", rank)
    torch.manual_seed(19)
    drafter, states, slots = _drafter(
        rank,
        device,
        point_proposals=False,
        fp32_logits=False,
        dp_head=True,
        logit_scale=0.5,
    )
    assert not drafter.supports_point_proposals() and drafter._greedy_keys is None
    generator = torch.Generator(device="cpu").manual_seed(23)
    weight = torch.randn(_VOCAB, _HIDDEN, generator=generator).bfloat16()
    width = _VOCAB // len(_GROUP)
    drafter.lm_head.weight.copy_(weight[rank * width : (rank + 1) * width])
    hidden = torch.randn(_ROWS, _WIDTH - 1, _HIDDEN, generator=generator)
    hidden = hidden.bfloat16().to(device)
    anchors = torch.arange(_ROWS, dtype=torch.int32, device=device) * 131
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=_ROWS,
        num_extends=0,
        input_num_tokens=_ROWS,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, _ROWS, 1),
        global_bs=[_ROWS] * len(_GROUP),
        global_num_tokens=[_ROWS] * len(_GROUP),
        all_decode_or_idle=True,
    )
    actual = anchors.new_empty(_ROWS, _WIDTH)
    expected = anchors.new_empty(_ROWS, _WIDTH)
    states.reset_draft_probs(slots)
    drafter._sample_native_block(hidden, anchors[:, None], actual, base_ctx=ctx)
    states.reset_draft_probs(slots)
    drafter._sample_block(hidden, anchors[:, None], expected)
    assert torch.equal(actual, expected)
    assert ((actual >= 0) & (actual < _VOCAB)).all()


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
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
    if torch.version.hip is None:
        from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend

        set_global_backend(NcclBackend())
    else:
        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

        process_group_manager.register_process_group(
            "gloo", _GROUP, dist.new_group(backend="gloo")
        )
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        # The walk's keys of one step: an even row count of int64 words.
        key_bytes = (_ROWS + _ROWS % 2) * 8
        backend.reserve_pull_exchange(_GROUP, key_bytes)
        assert backend.prepare_pull_exchange(_GROUP, key_bytes)
    with torch.inference_mode():
        for dp_head in (False, True):
            _case(rank, dp_head=dp_head)
            for fp32_logits in (False, True):
                _projection_case(rank, fp32_logits=fp32_logits, dp_head=dp_head)
        _scaled_dp_head_case(rank)
    # Clean runs only: a failed run's pending collective would hang teardown.
    dist.destroy_process_group()


def test_shard_walk_draws_the_gathered_walks_tokens_on_replay(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    if torch.version.hip is not None:
        from tokenspeed_kernel.platform import current_platform

        if not current_platform().is_cdna4:
            pytest.skip("the AMD case takes the gfx950 Markov step and Iris")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=len(_GROUP),
        join=True,
    )
