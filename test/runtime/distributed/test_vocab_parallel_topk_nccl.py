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


"""Shard-local candidate selection, over a real NCCL all-gather.

The single-process test stands a hand-computed peer in for the other rank.
This one runs the actual collective on two GPUs, so the packing, the global-id
offset and the rank-major to row-major fold are checked against the layout
NCCL really delivers rather than against the one the mock reproduces.

Usage:
    python -m pytest test/runtime/distributed/test_vocab_parallel_topk_nccl.py -v
"""

import os
import sys
from functools import partial
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _TEST_DIR)  # ``ci_system``
sys.path.insert(0, os.path.dirname(_TEST_DIR))  # ``test.runtime.*``
from test.runtime.rank_workers_test_utils import RankWorkers

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, suite="runtime-2gpu", exclusive_group="process-groups")

VOCAB, HIDDEN, ROWS, TOP_K = 64, 16, 5, 4
SEED = 3


def _inputs(device):
    """The same weight and activations on every rank."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    weight = torch.randn(VOCAB, HIDDEN, generator=generator)
    hidden = torch.randn(ROWS, HIDDEN, generator=generator)
    return weight.to(device), hidden.to(device)


def _quantized_head(shard, rank, world_size, device, group, logits):
    """A head the production predicate accepts as genuinely quantized.

    Mock the NVFP4 capability probe during construction and stand in for
    ``apply`` with precomputed logits. This checks quantized dispatch through
    the real all-gather on every GPU vendor without requiring an NVFP4 GEMM
    or modeling its rounding in the reference.
    """
    from torch import nn

    import tokenspeed.runtime.layers.dense.nvfp4 as nvfp4_module
    from tokenspeed.runtime.layers.dense.nvfp4 import Nvfp4W4A16LinearMethod
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    head = ParallelLMHead(
        num_embeddings=shard * world_size,
        embedding_dim=HIDDEN,
        org_num_embeddings=shard * world_size,
        padding_size=1,
        tp_rank=rank,
        tp_size=world_size,
        tp_group=group,
        params_dtype=torch.float32,
    ).to(device)
    head.register_parameter(
        "weight",
        nn.Parameter(
            torch.empty((shard, HIDDEN // 2), dtype=torch.uint8, device=device),
            requires_grad=False,
        ),
    )
    head.register_parameter(
        "weight_scale",
        nn.Parameter(
            torch.ones((1,), dtype=torch.float32, device=device), requires_grad=False
        ),
    )
    head.alpha = torch.ones((1,), dtype=torch.float32, device=device)
    head.input_size_per_partition = HIDDEN
    head.output_size_per_partition = shard
    with mock.patch.object(
        nvfp4_module, "kernel_has_flashinfer_cute_dsl_nvfp4_a16", return_value=True
    ):
        head.quant_method = Nvfp4W4A16LinearMethod(SimpleNamespace(group_size=16))
    head.quant_method.apply = lambda layer, x, bias: logits
    return head


def _selector(rank, world_size, device, group, quantized=False):
    """The production selector, planned against this rank's shard."""
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.layers.vocab_parallel_topk import VocabParallelTopK

    weight, _ = _inputs(device)
    shard = VOCAB // world_size
    if quantized:
        _, hidden = _inputs(device)
        rank_logits = torch.matmul(hidden, weight[rank * shard : (rank + 1) * shard].T)
        head = _quantized_head(shard, rank, world_size, device, group, rank_logits)
    else:
        head = ParallelLMHead(
            num_embeddings=VOCAB,
            embedding_dim=HIDDEN,
            org_num_embeddings=VOCAB,
            padding_size=1,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=group,
            params_dtype=weight.dtype,
        ).to(device)
        with torch.no_grad():
            head.weight.copy_(weight[rank * shard : (rank + 1) * shard])
    selector = VocabParallelTopK(
        head,
        tp_size=world_size,
        tp_rank=rank,
        tp_group=group,
        vocab_size=VOCAB,
        top_k=TOP_K,
        max_rows=ROWS,
        logit_scale=None,
        softcapping=None,
        skip_all_gather=False,
        dp_sampling_enabled=False,
        fp8_weight=None,
    )
    assert selector.enabled, "this shard geometry must reach the packed gather"
    return selector


def _check_candidates(rank, world_size, device, group, quantized=False, **_):
    """Every rank must agree with one top-k over the whole vocabulary."""
    weight, hidden = _inputs(device)
    selector = _selector(rank, world_size, device, group, quantized=quantized)

    candidate_ids, unary_logits = selector(hidden)

    reference = torch.matmul(hidden, weight.T).float()
    want = torch.topk(reference, TOP_K, dim=-1).values
    got = torch.gather(reference, 1, candidate_ids)
    assert sorted(got.flatten().tolist()) == sorted(want.flatten().tolist())
    torch.testing.assert_close(unary_logits, got, atol=1e-4, rtol=0)


def _check_capture_and_replay(rank, world_size, device, group, **_):
    """The staging and landing buffers must survive graph capture and replay."""
    weight, hidden = _inputs(device)
    selector = _selector(rank, world_size, device, group)

    # Warm: allocates the resident buffers and runs NCCL eagerly once, which
    # capture requires.
    selector(hidden)
    resident = selector._gather_buffers

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_ids, captured_logits = selector(hidden)
    assert selector._gather_buffers is resident, "capture reallocated"

    graph.replay()
    torch.cuda.synchronize()

    reference = torch.matmul(hidden, weight.T).float()
    want = torch.topk(reference, TOP_K, dim=-1).values
    got = torch.gather(reference, 1, captured_ids)
    assert sorted(got.flatten().tolist()) == sorted(want.flatten().tolist())
    torch.testing.assert_close(captured_logits, got, atol=1e-4, rtol=0)


def _check_greedy_tokens(rank, world_size, device, group, **_):
    """The greedy sampler's tokens on this rank, eager and replayed, are the
    lowest ids of each whole row's best allowed logit."""
    from tokenspeed.runtime.grammar.base_grammar_backend import (
        get_apply_vocab_mask_func,
    )
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    rows, shard = 8, 4096
    vocab = world_size * shard
    generator = torch.Generator().manual_seed(SEED)

    def draw(offset):
        """Rows full of ties, then rows whose winner is in a shard of its own,
        with a NaN beside it."""
        logits = torch.randint(-3, 4, (rows, vocab), generator=generator).float()
        for row in range(rows // 2, rows):
            winner = (row + offset) % world_size * shard + row
            logits[row, winner] = 9.0
            logits[row, winner + 1] = float("nan")
        return logits.to(device, torch.bfloat16)

    allowed = torch.rand(rows, vocab, generator=generator) < 0.5
    allowed[rows // 2 :] = True
    bits = allowed.view(rows, -1, 32).long() << torch.arange(32)
    bits = bits.sum(-1)
    mask = torch.where(bits >= 2**31, bits - 2**32, bits).int().to(device)

    def expected(logits):
        x = logits.cpu().float().masked_fill(~allowed, float("-inf"))
        x = x.nan_to_num(nan=float("-inf"), neginf=float("-inf"))
        return (x == x.max(-1, keepdim=True).values).int().argmax(-1).int()

    logits = draw(0)
    backend = GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=rows,
            max_draft_tokens_per_req=1,
            max_req_pool_size=rows,
            vocab_size=vocab,
            device=str(device),
            tp_group=group,
            # Rank 0's tokens would hide another rank's wrong ones.
            enable_tp_sync=False,
        )
    )
    output = LogitsProcessorOutput(
        next_token_logits=None,
        vocab_shard=SampledVocabShard(
            logits=logits[:, rank * shard : (rank + 1) * shard],
            columns=shard,
            vocab_start=rank * shard,
            logit_scale=None,
            softcap=None,
            softcap_form=None,
            tp_size=world_size,
            tp_group=group,
            gather_full=None,
        ),
    )
    info = SamplingBatchInfo(
        req_pool_indices=torch.arange(rows, device=device),
        vocab_mask=mask,
        apply_vocab_mask=get_apply_vocab_mask_func("xgrammar"),
        vocab_size=vocab,
        device=str(device),
    )
    tokens, _ = backend.sample(output, info)
    assert torch.equal(tokens.cpu(), expected(logits))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens, _ = backend.sample(output, info)
    logits.copy_(draw(1))
    tokens.fill_(-2)
    graph.replay()
    assert torch.equal(tokens.cpu(), expected(logits))


def _setup(rank, world_size, rendezvous):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl", init_method=rendezvous, rank=rank, world_size=world_size
    )
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )

    pg_manager.init_process_group(tuple(range(world_size)))


def _check(rank, test_fn):
    world_size = dist.get_world_size()
    test_fn(
        rank=rank,
        world_size=world_size,
        device=torch.device(f"cuda:{rank}"),
        group=tuple(range(world_size)),
    )


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("need 2 GPUs")
    workers = RankWorkers(_setup, tmp_path_factory.mktemp("ranks"), timeout_s=600)
    yield workers
    workers.close()


def _check_quantized_candidates(rank, world_size, device, group, **kwargs):
    _check_candidates(rank, world_size, device, group, quantized=True, **kwargs)


def test_two_ranks_pick_what_a_whole_vocabulary_topk_would(ranks):
    ranks.run(2, _check, _check_candidates)


def test_a_quantized_head_survives_the_real_collective(ranks):
    ranks.run(2, _check, _check_quantized_candidates)


def test_two_ranks_keep_their_candidates_through_a_cuda_graph(ranks):
    ranks.run(2, _check, _check_capture_and_replay)


@pytest.mark.parametrize("world_size", [2, 8])
def test_greedy_tokens_of_shards_are_those_of_whole_rows(ranks, world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"need {world_size} GPUs")
    ranks.run(world_size, _check, _check_greedy_tokens)


def _check_gvr_candidates(rank, world_size, device, group, *, dtype):
    from tokenspeed_kernel.platform import pdl_enabled
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    from tokenspeed.runtime.layers.vocab_parallel_topk import VocabParallelTopK

    rows, shard, top_k = 56, 25256, 16
    selected = select_kernel(
        "sampling",
        "vocab_shard_topk",
        format_signature(logits=dense_tensor_format(dtype)),
        traits={
            "n": shard,
            "k": top_k,
            "softcap": False,
            "softcap_form": None,
            "vocab_mask": False,
            "values_out": False,
            "halo_out": False,
        },
    )
    assert selected.name == "cute_dsl_gvr_vocab_shard_topk"
    generator = torch.Generator().manual_seed(SEED)
    logits = torch.randn(rows, world_size * shard, generator=generator).to(
        device, dtype
    )
    logits[0].zero_()
    logits[0, ::512] = 8
    # Force an FP32 cutoff bin whose members differ in their low mantissa bits.
    bits = (
        0x3F800000
        + torch.arange(world_size * shard, device=device, dtype=torch.int32) % 191
    )
    logits[1] = bits.view(torch.float32).to(dtype)
    head = _quantized_head(
        shard,
        rank,
        world_size,
        device,
        group,
        logits[:, rank * shard : (rank + 1) * shard],
    )
    selector = VocabParallelTopK(
        head,
        tp_size=world_size,
        tp_rank=rank,
        tp_group=group,
        vocab_size=world_size * shard,
        top_k=top_k,
        max_rows=rows,
        logit_scale=None,
        softcapping=None,
        skip_all_gather=False,
        dp_sampling_enabled=False,
        fp8_weight=None,
    )
    assert selector.enabled
    hidden = torch.zeros(rows, HIDDEN, device=device, dtype=dtype)
    expected_ids = logits.argsort(dim=1, descending=True, stable=True)[:, :top_k]
    expected_values = logits.gather(1, expected_ids).float()
    pdl_default = pdl_enabled()
    pdl_enabled(True)
    ids, values = selector(hidden)
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, values = selector(hidden)
    logits.zero_()
    logits[:, -20:] = 9
    expected_ids = logits.argsort(dim=1, descending=True, stable=True)[:, :top_k]
    expected_values = logits.gather(1, expected_ids).float()
    ids.fill_(-1)
    values.fill_(float("nan"))
    pdl_enabled(False)
    graph.replay()
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
    # The ranks run later cases.
    pdl_enabled(pdl_default)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_two_ranks_merge_gvr_top16_values_and_ids(ranks, dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("SM 10.0, 10.3 and 10.7 GVR vocabulary selection")
    ranks.run(2, _check, partial(_check_gvr_candidates, dtype=dtype))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
