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

"""K3's model-owned KVP exchange and the sampler's independent group lifetime."""

import math
import os
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import ArchVersion, Platform, current_platform

from tokenspeed.runtime.distributed import comm_ops
from tokenspeed.runtime.distributed.comm_backend import registry
from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.attention.dcp import comm
from tokenspeed.runtime.utils.env import global_server_args_dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=3, suite="runtime-1gpu", exclusive_group="process-groups")

_TP8 = tuple(range(8))
_CDNA4 = ArchVersion(9, 5)
_CDNA5 = ArchVersion(12, 5)
needs_iris = pytest.mark.skipif(
    find_spec("iris") is None, reason="Iris is packaged for ROCm only"
)


@pytest.fixture
def backend(monkeypatch):
    backend = AutoBackend()
    monkeypatch.setattr(registry, "_global_backend", backend)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setitem(global_server_args_dict, "force_deterministic_rsag", False)
    monkeypatch.setitem(global_server_args_dict, "batch_invariant_collectives", False)
    return backend


class _CpuPeers:
    """CPU storage in place of the symmetric GPU heap."""

    ctx = torch
    device = torch.device("cpu")
    rank = 0

    def __init__(self, world_size):
        self.world_size = world_size
        self.group = dist.ProcessGroup(0, world_size)
        self.addresses = (0,) * world_size

    def finish_prepare(self):
        pass


def _platform(monkeypatch, arch, *, kvp_size=8, tp_size=8):
    from tokenspeed_kernel.ops.communication import iris

    platform = replace(current_platform(), vendor="amd", arch_version=arch)
    monkeypatch.setattr(Platform, "_instance", platform)
    monkeypatch.setattr(iris, "_platform", platform)
    local_size = 4 if arch == _CDNA5 else 8
    mapping = Mapping(
        rank=0,
        world_size=tp_size,
        attn_tp_size=tp_size,
        attn_kvp_size=kvp_size,
        moe_tp_size=tp_size,
        nprocs_per_node=local_size,
        nnodes=tp_size // local_size,
    )
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    return mapping


def _prepare_decode(group, nbytes):
    return comm.prepare_decode_exchange(
        group,
        90,
        value_heads=8 if current_platform().is_cdna5 else None,
        decode_rows=32,
        float_words=True,
        pull_bytes=nbytes,
        score_pull_bytes=0,
    )


def _map_peers(monkeypatch, backend, size):
    """Replace the process group and symmetric heap, not the preparation policy."""
    from tokenspeed_kernel.ops.communication import _iris

    peers = _CpuPeers(size)
    monkeypatch.setattr(backend, "_iris_maps_world", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        comm_ops.pg_manager, "get_process_group", lambda *a, **kw: peers.group
    )
    monkeypatch.setattr(_iris, "get_or_create_context", lambda *, heap_size: torch)
    monkeypatch.setattr(_iris, "IrisGroup", lambda ctx, group, rank, device: peers)


def _prepare_tp8(monkeypatch, backend, arch, *, hidden, latent, rows):
    """Build the real model and backend state without a GPU process group."""
    from tokenspeed.runtime.models.kimi_k3 import prepare_k3_all_reduce_buffers

    mapping = _platform(monkeypatch, arch)
    _map_peers(monkeypatch, backend, 8)
    states = {}
    assert prepare_k3_all_reduce_buffers(
        mapping=mapping,
        hidden_size=hidden,
        routed_hidden_size=latent,
        max_num_tokens=rows,
        states=states,
    )
    state = states[_TP8]
    assert backend.iris.state(_TP8, torch.bfloat16) is state.all_reduce
    assert state.all_reduce.producer.data.numel() == rows * (hidden + latent)
    return state


@needs_iris
@pytest.mark.parametrize("arch", [_CDNA4, _CDNA5])
@pytest.mark.parametrize("rows", [1024, 8192])
def test_sharded_heap_matches_live_buffers(monkeypatch, arch, rows):
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerBuffer,
        ProducerPull,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        IrisAllReduceShardedState,
    )

    class Heap:
        used = 0

        def empty(self, shape, *, dtype):
            size = math.prod(shape) * dtype.itemsize
            self.used += (size + 1023) // 1024 * 1024
            return torch.empty(shape, dtype=dtype, device="meta")

        zeros = empty

    _platform(monkeypatch, arch)
    peers = _CpuPeers(8)
    peers.ctx = Heap()
    pull = ProducerPull(ProducerBuffer(peers, rows * (3584 + 7168), torch.bfloat16))
    start = peers.ctx.used
    state = IrisAllReduceShardedState(pull, max_rows=rows)
    used = peers.ctx.used - start
    assert used == state.heap_bytes(rows, 8, torch.bfloat16)
    assert state.can_gather_moe_inputs(rows) == (arch == _CDNA4)
    if arch == _CDNA4:
        local, full = state.moe_input_views(rows)
        for shard, gathered in zip(local, full, strict=True):
            assert shard.numel() * 8 == gathered.numel()
    else:
        # Only the row output, DSA selections and their rendezvous flags
        # are live. No CDNA4 projection or packed expert inputs.
        live = (
            state.output,
            state.gather_flags,
            state.reduce_flags,
            state.topk_publish,
            state.topk_lens_publish,
            state.topk_gather_flags,
        )
        assert used == sum(
            (t.nbytes + 1023) // 1024 * 1024 for t in live if t is not pull.ready_flags
        )


@needs_iris
@pytest.mark.parametrize("arch", [_CDNA4, _CDNA5])
@pytest.mark.parametrize(
    "rows,tail_rows",
    [
        (128, 0),
        (129, 0),
        (135, 0),
        (136, 136),
        (8192, 8192),
        (8200, 8200),
        (16384, 16384),
    ],
)
def test_iris_preparation_sizes_the_tail_from_the_row_shard_knob(
    monkeypatch, backend, arch, rows, tail_rows
):
    from tokenspeed_kernel.ops.communication import iris_support

    monkeypatch.setattr(iris_support, "_settings", None)
    knob = "TOKENSPEED_KIMI_K3_MOE_ROW_SHARD_MIN_TOKENS"
    iris_support.bind_iris_settings([{knob: "129"} for _ in _TP8])
    # A local environment edit after world discovery must not resize the heap.
    monkeypatch.setenv(knob, "40")
    # Validate the allocated views without materializing a full TP8 heap.
    with torch.device("meta"):
        state = _prepare_tp8(
            monkeypatch, backend, arch, hidden=7168, latent=3584, rows=rows
        )
    if tail_rows:
        capacity = min(tail_rows, 8192) if arch == _CDNA5 else tail_rows
        assert state.sharded.output.shape == (capacity, 7168)
    else:
        assert state.sharded is None


@needs_iris
@pytest.mark.parametrize("arch", [_CDNA4, _CDNA5])
@pytest.mark.parametrize("hidden,latent", [(4096, 3584), (7168, 2048)])
def test_non_k3_widths_keep_ordinary_producers(
    monkeypatch, backend, arch, hidden, latent
):
    with torch.device("meta"):
        state = _prepare_tp8(
            monkeypatch, backend, arch, hidden=hidden, latent=latent, rows=256
        )
    assert state.lamport is None and state.sharded is None
    if hidden == 7168:
        assert state.attnres.max_rows == 16
    else:
        assert state.attnres is None


@needs_iris
def test_cdna5_k31_staging_and_producer_windows(monkeypatch, backend):
    state = _prepare_tp8(
        monkeypatch, backend, _CDNA5, hidden=7168, latent=3584, rows=3072
    )
    reduction = state.all_reduce
    assert reduction.staged_max_numel * torch.bfloat16.itemsize == 512 << 10
    assert reduction.producer_direct_max_numel == 3072 * (7168 + 3584)

    # Give each GPU transport distinct peer contributions. Keep the real
    # buffers, ownership checks, protocol selection and output allocations.
    one_shot, rccl_sum = 7, 21

    def lamport(peer_sum):
        def run(inputs, out):
            local = inputs.flatten()[: out.numel()].view_as(out)
            torch.add(local, peer_sum, out=out)

        return run

    def rccl(tensor, *, op, group):
        tensor.add_(rccl_sum)

    monkeypatch.setattr(reduction.lamport, "run", lamport(one_shot))
    monkeypatch.setattr(dist, "all_reduce", rccl)

    class DeviceTensor(torch.Tensor):
        is_cuda = True

    # 36 rows fit the staging window. The next row still fits the
    # mailbox, but only a producer can use it above that window.
    for rows, staged, direct in ((36, one_shot, one_shot), (37, rccl_sum, one_shot)):
        ordinary = torch.ones(rows, 7168, dtype=torch.bfloat16).as_subclass(
            DeviceTensor
        )
        assert comm_ops.all_reduce(ordinary, _TP8) is ordinary
        assert torch.all(ordinary == 1 + staged)
        shapes = ((rows, 7168),)
        assert comm_ops.can_acquire_all_reduce_outputs(shapes, ordinary, _TP8)
        (producer,) = comm_ops.acquire_all_reduce_outputs(shapes, ordinary, _TP8)
        assert reduction.owns_outputs((producer,))
        result = comm_ops.all_reduce(producer.fill_(1), _TP8)
        assert torch.all(result == 1 + direct)
        assert torch.all(producer == 1)

    # Paired BF16 rows fit the generic 2688 KiB mailbox through row 128.
    for rows, fits in ((128, True), (129, False), (136, False), (288, False)):
        shapes = ((rows, 3584), (rows, 7168))
        assert comm_ops.can_acquire_all_reduce_outputs(shapes, ordinary, _TP8) == fits
        pair = comm_ops.acquire_all_reduce_outputs(shapes, ordinary, _TP8)
        assert reduction.owns_outputs(pair) == fits
        first, second = comm_ops.all_reduce((pair[0].fill_(1), pair[1].fill_(2)), _TP8)
        peer_sum = one_shot if fits else rccl_sum
        assert torch.all(first == 1 + peer_sum)
        assert torch.all(second == 2 + peer_sum)

    # K3's finalized SiTU rows use its own mailboxes, not the generic one.
    def two_shot(numel):
        return reduction.producer.data[:numel] + 13

    monkeypatch.setattr(state.lamport, "run", lamport(11))
    monkeypatch.setattr(state, "_run_two_shot", two_shot)
    for rows, peer_sum in ((7, 11), (8, 13), (128, 13)):
        shapes = ((rows, 3584), (rows, 7168))
        pair = comm_ops.acquire_all_reduce_outputs(shapes, ordinary, _TP8)
        first, second = state.reduce_moe((pair[0].fill_(1), pair[1].fill_(2)))
        assert torch.all(first == 1 + peer_sum)
        assert torch.all(second == 2 + peer_sum)


@needs_iris
@pytest.mark.parametrize("size", [8, 16])
def test_cdna5_model_pull_group_limit(monkeypatch, backend, size):
    from tokenspeed.runtime.models.kimi_k3 import prepare_k3_all_reduce_buffers

    mapping = _platform(monkeypatch, _CDNA5, kvp_size=size, tp_size=size)
    _map_peers(monkeypatch, backend, size)
    group = mapping.attn.kvp_group
    states = {}
    comm.reserve_decode_exchange(group, pull_bytes=1024)
    # The draft needs more than the target. Both revisit the same state.
    for nbytes in (128, 1024):
        assert prepare_k3_all_reduce_buffers(
            mapping=mapping,
            hidden_size=7168,
            routed_hidden_size=3584,
            max_num_tokens=32,
            states=states,
            pull_exchange_max_bytes=nbytes,
        )
        assert backend.iris.state(group, torch.bfloat16) is states[group].all_reduce
    assert backend.claim_model_pull_exchange(group, 0) == 0
    assert _prepare_decode(group, 1024) == (size == 8)
    assert comm_ops.lends_exchange_input(1024, group) == (size == 8)
    if size == 8:
        assert states[group].pull_exchange.max_bytes == 1024
    else:
        assert states[group].pull_exchange is None
        _check_ordinary_query_gather(monkeypatch, group)


@needs_iris
@pytest.mark.parametrize("arch", [_CDNA4, _CDNA5])
def test_model_pull_owns_one_heap_budget_and_covers_the_draft(
    monkeypatch, backend, arch
):
    from tokenspeed_kernel.ops.communication import _iris
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import IrisPullExchange

    _platform(monkeypatch, arch)
    monkeypatch.setattr(_iris, "_context", None)
    monkeypatch.setattr(_iris, "_heap_size", None)
    monkeypatch.setattr(_iris, "_reserved", {})
    monkeypatch.setattr(_iris, "_spans_hosts", arch == _CDNA5)
    monkeypatch.setattr(_iris, "_unmapped_reason", None)
    target_bytes, draft_bytes = 128, 1024
    comm.reserve_decode_exchange(_TP8, pull_bytes=draft_bytes)
    nbytes = backend.claim_model_pull_exchange(_TP8, target_bytes)
    assert nbytes == draft_bytes
    # Exercise the actual heap sizing rule with a CPU stand-in for the driver.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(_iris.iris, "iris", lambda *, heap_size, **kwargs: heap_size)
    budget = _iris.MIN_HEAP_BYTES + IrisPullExchange.heap_bytes(nbytes, len(_TP8))
    assert _iris.get_or_create_context(heap_size=budget) == budget

    exchange = IrisPullExchange(_CpuPeers(8), nbytes)
    backend.iris.install_pull_exchange(_TP8, exchange)
    comm.reserve_decode_exchange(_TP8, pull_bytes=nbytes)
    for size in (target_bytes, draft_bytes, draft_bytes + 1, 0):
        fits = 0 < size <= draft_bytes
        assert _prepare_decode(_TP8, size) == fits
        assert comm_ops.lends_exchange_input(size, _TP8) == fits
        send = comm_ops.acquire_exchange_input(size, exchange.buffer, _TP8)
        assert (send.data_ptr() == exchange.buffer.data_ptr()) == fits
    assert backend.iris.pull_exchange(_TP8) is exchange


@needs_iris
@pytest.mark.parametrize("mapped", [True, False, None])
def test_cdna5_reuses_only_installed_reachable_pulls(monkeypatch, backend, mapped):
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import IrisPullExchange

    _platform(monkeypatch, _CDNA5)
    monkeypatch.setattr(backend, "_iris_maps_world", lambda: mapped)
    for size in (1, 2, 4, 8):
        group = tuple(range(size))
        comm.reserve_decode_exchange(group, pull_bytes=128)
        assert not _prepare_decode(group, 128)
        assert not comm_ops.lends_exchange_input(128, group)
    exchange = IrisPullExchange(_CpuPeers(8), 128)
    backend.iris.install_pull_exchange(_TP8, exchange)
    assert _prepare_decode(_TP8, 128) == (mapped is True)
    assert not comm.takes_group_value_weight(_TP8)
    send = comm_ops.acquire_exchange_input(128, exchange.buffer, _TP8)
    assert (send.data_ptr() == exchange.buffer.data_ptr()) == (mapped is True)
    assert not _prepare_decode(_TP8[:4], 128)


@needs_iris
def test_cdna5_distinct_kvp_group_keeps_ordinary_gather(monkeypatch, backend):
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import IrisPullExchange

    from tokenspeed.runtime.models.kimi_k3 import KimiLinearForCausalLM

    mapping = _platform(monkeypatch, _CDNA5, kvp_size=4)
    monkeypatch.setattr(backend, "_iris_maps_world", lambda: True)
    model = KimiLinearForCausalLM.__new__(KimiLinearForCausalLM)
    torch.nn.Module.__init__(model)
    model.mapping = mapping
    assert model._kvp_decode_exchange_bytes() == 0
    group = mapping.attn.kvp_group
    query = torch.arange(48, dtype=torch.uint8).view(3, 2, 8)
    comm.reserve_decode_exchange(group, pull_bytes=query.nbytes)
    # A TP-wide exchange installed for another consumer cannot serve KVP4.
    exchange = IrisPullExchange(_CpuPeers(8), query.nbytes)
    backend.iris.install_pull_exchange(mapping.attn.tp_group, exchange)
    assert comm_ops.lends_exchange_input(query.nbytes, _TP8)
    assert not _prepare_decode(group, query.nbytes)
    assert not comm_ops.lends_exchange_input(query.nbytes, group)
    assert backend.iris.pull_exchange(group) is None
    _check_ordinary_query_gather(monkeypatch, group)


def _check_ordinary_query_gather(monkeypatch, group):
    query = torch.arange(48, dtype=torch.uint8).view(3, 2, 8)

    def gather(output, input, *, group):
        output.view(len(group), *input.shape).copy_(
            torch.stack([input + rank for rank in group])
        )

    monkeypatch.setattr(
        comm_ops.pg_manager, "get_process_group", lambda backend, ranks, **kw: ranks
    )
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    assert torch.equal(
        comm.gather_query_heads_rank_major(query, group),
        torch.stack([query + rank for rank in group]),
    )


@needs_iris
def test_cdna5_decode_budget_and_record_ownership(monkeypatch, backend):
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import IrisPullExchange

    from tokenspeed.runtime.models.kimi_k31 import KimiK31SparseMLAAttention

    mapping = _platform(monkeypatch, _CDNA5)
    monkeypatch.setattr(backend, "_iris_maps_world", lambda: True)
    rows, heads, topk = 3, 12, 2048
    # The model sizes a score/query gather, not gfx950's split workspace.
    attn = KimiK31SparseMLAAttention.__new__(KimiK31SparseMLAAttention)
    torch.nn.Module.__init__(attn)
    attn.mapping = mapping
    attn.num_local_heads = heads
    attn.index_topk = topk
    attn.kv_lora_rank = 512
    attn.qk_rope_head_dim = 64
    capacity = attn.kvp_decode_exchange_bytes(32)
    assert capacity == 32 * (topk * 4 + heads * 576 * 2)
    exchange = IrisPullExchange(_CpuPeers(8), capacity)
    backend.iris.install_pull_exchange(_TP8, exchange)
    assert _prepare_decode(_TP8, capacity)
    # Ordinary decode partials pack into their own allocation. Even if the
    # shape fits the exchange, only a producer borrowing its input may pull.
    records = torch.empty((8, rows, heads, 257), dtype=torch.int32)
    lent = comm_ops.acquire_exchange_input(records.nbytes, records, _TP8)
    dtypes = dict(
        head_dim=512, partial_dtype=torch.bfloat16, output_dtype=torch.bfloat16
    )
    assert not exchange.can_combine_records(records, **dtypes)
    assert exchange.can_combine_records(
        lent.view(torch.int32).view_as(records), **dtypes
    )


@needs_iris
@pytest.mark.parametrize("degree", [2, 4, 8])
def test_lent_payload_layouts_and_last_use(monkeypatch, backend, degree):
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import IrisPullExchange

    _platform(monkeypatch, _CDNA5)
    monkeypatch.setattr(backend, "_iris_maps_world", lambda: True)
    group = _TP8[:degree]
    exchange = IrisPullExchange(_CpuPeers(degree), 4096)
    backend.iris.install_pull_exchange(group, exchange)

    def pull(output, words, source_offset):
        # Emulate the GPU transfer only; use distinct data on every peer.
        assert output.data_ptr() != exchange.buffer.data_ptr()
        local = exchange.buffer[source_offset : source_offset + words].view(torch.uint8)
        output.view(torch.uint8).view(degree, -1).copy_(
            torch.stack([local + rank for rank in group])
        )

    monkeypatch.setattr(exchange, "_pull", pull)
    query = torch.arange(48, dtype=torch.uint8).reshape(3, 2, 8)
    expected = torch.stack([query + rank for rank in group])
    heads = comm.gather_query_heads_rank_major(query, group)
    token_major = comm.gather_query_heads(query, group)
    rider = query.flatten(1)
    scores, gather = comm_ops.prepare_score_gather(
        (3, 4), torch.float32, query, group, rider
    )
    scores.fill_(1)
    gathered_scores, gathered_rider = gather()
    sent = comm_ops.acquire_exchange_input(16 * degree, query, group)
    sent.fill_(12)
    # Misalignment on one destination must not make this rank choose RCCL.
    received = torch.zeros(16 * degree + 1, dtype=torch.uint8)[1:]
    comm_ops.all_to_all_single(received, sent, group)
    assert torch.equal(received.view(degree, -1)[:, 0], torch.arange(degree) + 12)
    strided = torch.empty((degree * sent.numel(), 2), dtype=torch.uint8)[:, 1]
    comm_ops.all_gather_single(strided, sent, group)
    assert torch.equal(strided.view(degree, -1)[:, 0], torch.arange(degree) + 12)
    # The pull must finish reading the input before an overlapping write.
    comm_ops.all_to_all_single(sent, sent, group)
    assert torch.equal(sent.view(degree, -1)[:, 0], torch.arange(degree) + 12)
    # Earlier results must be independent of the overwritten borrowed input.
    assert torch.equal(heads, expected)
    assert torch.equal(token_major, expected.transpose(0, 1).flatten(1, 2))
    assert torch.equal(gathered_scores[0], torch.ones(3, 4))
    assert torch.equal(gathered_rider, expected.flatten(2))


def test_dspark_full_vocab_logits_keep_shard_order(monkeypatch):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.layers import logits_processor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    group = (4, 5)
    draft = DSpark.__new__(DSpark)
    draft._shares_dp_head = False
    draft.logits_processor = logits_processor.LogitsProcessor(
        config=PretrainedConfig(vocab_size=8),
        tp_rank=0,
        tp_size=2,
        tp_group=group,
        attn_tp_size=4,
        dp_lm_head_tp=False,
        do_argmax=False,
        logit_scale=2.0,
    )
    draft.lm_head = ParallelLMHead(
        8,
        2,
        params_dtype=torch.float32,
        padding_size=1,
        tp_rank=0,
        tp_size=2,
        tp_group=group,
    )
    weight = torch.tensor(
        [[0.0, 1], [4, 2], [2, 1], [1, 2], [4, 2], [1, 3], [1, 5], [1, 4]]
    )
    with torch.no_grad():
        draft.lm_head.weight.copy_(weight[:4])
    hidden = torch.eye(2).reshape(1, 2, 2)

    def gather(output, shard, ranks):
        assert ranks == group
        output.copy_(torch.cat((shard, 2 * weight[4:].T)))

    monkeypatch.setattr(logits_processor, "all_gather_single", gather)
    full = draft._block_base_logits(hidden, full_vocab=True)
    assert torch.equal(full[:, 0], 2 * weight.T)
    assert full[:, 0].argmax(dim=-1).tolist() == [1, 6]
    raw = draft._block_base_logits(hidden, full_vocab=False)
    assert torch.equal(raw[:, 0], weight[:4].T)


def test_verify_sync_uses_attention_not_lm_group(monkeypatch, backend):
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    mapping = Mapping(rank=7, world_size=8, attn_tp_size=4, lm_head_tp_size=2)
    group = mapping.attn.tp_group
    assert mapping.lm_head.tp_group != group
    monkeypatch.setattr(process_group_manager, "get_device_process_group", tuple)
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=1,
        max_req_pool_size=1,
        max_draft_tokens_per_req=6,
        device=torch.device("cpu"),
        tp_group=group,
        enable_tp_sync=True,
    )
    sampler = GreedySamplingBackend(config)
    primary = torch.tensor([1, 2, 3, 4, 5, 6, 6, 0, 1, 2, 3, 4, 5], dtype=torch.int32)

    def broadcast(tensor, src, group):
        assert group == mapping.attn.tp_group and src == group[0]
        tensor.copy_(primary)

    monkeypatch.setattr(dist, "broadcast", broadcast)
    candidates = torch.arange(6, dtype=torch.int32).view(1, 6)
    predicted, accepted = sampler.verify(
        LogitsProcessorOutput(
            next_token_logits=torch.zeros(6, 8),
            next_token_ids=torch.zeros(6, dtype=torch.int64),
        ),
        SamplingBatchInfo(
            req_pool_indices=torch.tensor([0]),
            point_proposal_ids=candidates[:, 1:].repeat(2, 1),
        ),
        candidates,
        tree=None,
    )
    assert torch.equal(predicted.flatten(), primary[:6])
    assert accepted.tolist() == [6]
    assert torch.equal(sampler._accept_index_buf, primary[7:])


@needs_iris
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") != "8" or "LOCAL_RANK" not in os.environ,
    reason="requires a dedicated TP8 torchrun launch",
)
@torch.no_grad()
def test_kvp_and_dspark_tp8(monkeypatch):
    """Run alone on one gfx950 host or two four-rank gfx1250 trays."""
    from tokenspeed_kernel.ops.communication.iris import discover_iris_world

    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.models.kimi_k3 import prepare_k3_all_reduce_buffers

    local = int(os.environ["LOCAL_WORLD_SIZE"])
    platform = current_platform()
    if not ((platform.is_cdna4 and local == 8) or (platform.is_cdna5 and local == 4)):
        pytest.skip("requires gfx950 TP8 or gfx1250 TP8 across two trays")
    gpu = int(os.environ["LOCAL_RANK"]) + int(
        os.environ.get("TOKENSPEED_TEST_BASE_GPU", 0)
    )
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        rank = dist.get_rank()
        mapping = Mapping(
            rank=rank,
            world_size=8,
            attn_tp_size=8,
            attn_kvp_size=8,
            moe_tp_size=8,
            nprocs_per_node=local,
            nnodes=8 // local,
        )
        monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
        process_group_manager.register_process_group("nccl", _TP8, dist.group.WORLD)
        backend = AutoBackend()
        monkeypatch.setattr(registry, "_global_backend", backend)
        assert discover_iris_world()
        states = {}
        pull_bytes = 32 * (2048 * 4 + 8 * 576 * 2)
        comm.reserve_decode_exchange(_TP8, pull_bytes=pull_bytes)
        assert prepare_k3_all_reduce_buffers(
            mapping=mapping,
            hidden_size=7168,
            routed_hidden_size=3584,
            max_num_tokens=3072,
            states=states,
            pull_exchange_max_bytes=pull_bytes // 2,
            word_max_rows=1024,
        )
        assert _prepare_decode(_TP8, pull_bytes)
        state = states[_TP8]
        assert backend.iris.pull_exchange(_TP8) is state.pull_exchange
        assert not _prepare_decode(_TP8, pull_bytes + 1)
        assert backend.prepare_word_max(_TP8, 1024)
        _exercise_tp8(state, rank, device)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _dspark_with_sampler(rows, width, vocab, device):
    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.models.dspark import VanillaMarkov
    from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools

    states = RuntimeStates(
        req_pool_size=rows,
        input_vocab_size=vocab,
        vocab_size=vocab,
        output_length=width,
        device=str(device),
    )
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    buffers = InputBuffers(
        max_bs=rows,
        max_num_tokens=rows * width,
        state_write_padding_pool_index=rows,
        device=str(device),
    )
    slots = torch.arange(rows, device=device)
    buffers.req_pool_indices_buf[:rows].copy_(slots)
    buffers.state_write_req_pool_indices_buf[:rows].copy_(slots)
    pools = SpeculativeSamplingPools(
        temperature=torch.ones(rows + 1, device=device),
        top_k=torch.ones(rows + 1, device=device, dtype=torch.int32),
        top_p=torch.ones(rows + 1, device=device),
        seed=torch.arange(rows + 1, device=device, dtype=torch.int64),
    )
    draft = DSpark.__new__(DSpark)
    draft.spec_num_tokens = width
    draft._samples_vocab_shard = False
    draft.draft_sampler = DraftProposalSampler(
        pools=pools,
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=width,
        sampling_stream="batch",
        vocab_map=None,
        device=device,
    )
    draft.markov_head = VanillaMarkov(vocab_size=vocab, markov_rank=512).to(
        device, torch.bfloat16
    )
    draft.markov_head.markov_w2.weight.zero_()
    return draft, states


@pytest.mark.skipif(not torch.cuda.is_available(), reason="draft sampling needs a GPU")
@torch.no_grad()
def test_dspark_records_gathered_proposals():
    """Check the draft half of the TP8 replay independently of the fabric."""
    rows, rounds, vocab = 3, 5, 16384
    device = torch.device("cuda")
    draft, proposals = _dspark_with_sampler(rows, rounds + 1, vocab, device)
    anchors = torch.arange(rows, device=device, dtype=torch.int32).view(rows, 1)
    tokens = torch.empty((rows, rounds + 1), device=device, dtype=torch.int32)
    hidden = torch.empty((rows, rounds, 64), device=device, dtype=torch.bfloat16)
    logits = hidden.new_zeros((rows, rounds, vocab))
    for offset in (11, 17):
        expected = anchors + torch.arange(rounds, device=device) * 2048 + offset
        logits.zero_().scatter_(2, expected.unsqueeze(-1), 1.0)
        draft.draft_sampler.prepare_round(torch.ones_like(anchors[:, 0]), num_extends=0)
        draft._sample_block(
            hidden, anchors, tokens, block_logits=logits.transpose(0, 1)
        )
        assert torch.equal(tokens[:, :1], anchors)
        assert torch.equal(tokens[:, 1:], expected)
        assert torch.equal(proposals.draft_sample_ids[:rows], tokens[:, 1:])
        assert torch.equal(proposals.draft_probs[:rows, :rounds], logits.float())


def _exercise_tp8(state, rank, device):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.layers.logits_processor import (
        LogitsProcessor,
        VocabParallelArgmax,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    rows, rounds, shard = 3, 5, 2048
    draft, proposals = _dspark_with_sampler(rows, rounds + 1, 8 * shard, device)
    draft.lm_head = ParallelLMHead(
        8 * shard,
        64,
        params_dtype=torch.bfloat16,
        tp_rank=rank,
        tp_size=8,
        tp_group=_TP8,
    ).to(device)
    draft.logits_processor = LogitsProcessor(
        config=PretrainedConfig(vocab_size=8 * shard),
        tp_rank=rank,
        tp_size=8,
        tp_group=_TP8,
        attn_tp_size=8,
        dp_lm_head_tp=False,
    )
    argmax = VocabParallelArgmax(_TP8, rank * shard)
    logits = torch.zeros((rows, shard), dtype=torch.bfloat16, device=device)
    anchors = torch.arange(rows, device=device, dtype=torch.int32).view(rows, 1)
    tokens = torch.empty((rows, rounds + 1), device=device, dtype=torch.int32)
    hidden = logits.new_zeros((rows, rounds, 64))
    hidden[:, :, :rounds].diagonal(dim1=1, dim2=2).fill_(1)
    accepted = torch.ones(rows, device=device, dtype=torch.int32)
    query = torch.empty((rows, 8, 576), device=device, dtype=torch.uint8)
    selection = torch.empty((8, 2048), device=device, dtype=torch.int32)
    lengths = torch.empty((8,), device=device, dtype=torch.int32)
    assert state.gather_prefill_topk(selection[:7], lengths[:7]) is None
    # Only the first rank needs a local copy back.
    received = torch.empty(8 * 16 + 1, device=device, dtype=torch.uint8)
    received = received[1:] if rank == 0 else received[:-1]
    destinations = torch.arange(8, device=device, dtype=torch.uint8).view(8, 1)
    # A borrowed BF16 record merges in the pull. Exercise DSA's ordinary
    # partials pack and exchange separately before graph capture.
    records = torch.empty((8, rows, 8, 257), dtype=torch.int32, device=device)
    projection = comm.ValueProjection(
        weight=torch.eye(512, 128, dtype=torch.bfloat16, device=device).repeat(8, 1, 1),
        gate=None,
        out=logits.new_empty((rows, 8 * 128)),
        group_weight=None,
    )

    def run():
        slots, lens = state.gather_prefill_topk(selection, lengths)
        scores, gather = comm_ops.prepare_score_gather(
            (rows, 2048), torch.float32, query, _TP8, query.flatten(1)
        )
        scores.copy_(selection[:rows])
        gathered, rider = gather()
        heads = (
            comm.gather_query_heads(query, _TP8)
            if current_platform().is_cdna5
            else comm.gather_query_heads_lent(query, _TP8)
        )
        send = comm_ops.acquire_exchange_input(received.nbytes, query, _TP8)
        send.view(8, 16).copy_(query.flatten()[:16] + destinations)
        comm_ops.all_to_all_single(received, send, _TP8)
        lent = comm_ops.acquire_exchange_input(records.nbytes, query, _TP8)
        packed = lent.view(torch.int32).view_as(records)
        packed.copy_(records)
        projected = comm.combine_project_attention_records(
            packed, group=_TP8, head_dim=512, projection=projection
        )
        winners = argmax(logits)
        draft.draft_sampler.prepare_round(accepted, num_extends=0)
        draft._sample_block(hidden, anchors, tokens)
        return slots, lens, gathered, rider, heads, projected, winners

    def fill(step):
        query.fill_(rank + step)
        selection.fill_(40000 + rank + step)
        selection[:, -1] = -1
        lengths.fill_(2047 - rank - step)
        records[..., :-1].view(torch.bfloat16).fill_(rank + step)
        records[..., -1].zero_()
        logits.zero_()
        # Equal winners in two vocabulary shards; the lower token must win.
        if rank in (2, 6):
            logits[:, 11 + step] = 1
        # The draft gathers its own logits and records a different point
        # proposal per position. Only the target above uses packed-word MAX.
        draft.lm_head.weight.zero_()
        if rank < rounds:
            draft.lm_head.weight[11 + step, rank] = 1

    fill(0)
    ordinary = comm.combine_project_attention_partials(
        torch.full((rows, 8 * 8, 512), rank, dtype=torch.bfloat16, device=device),
        torch.zeros((rows, 8 * 8), dtype=torch.float32, device=device),
        group=_TP8,
        rank=rank,
        projection=projection,
    )
    assert torch.all(ordinary == 3.5)
    assert int(state.pull_exchange.state[0]) == 0
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for step in range(1, 6):
        fill(step)
        before = int(state.pull_exchange.state[0]), int(state.word_max.calls[0])
        if step % 2:
            graph.replay()
            result = captured
        else:
            result = run()
        slots, lens, gathered, rider, heads, projected, winners = result
        assert int(state.pull_exchange.state[0]) == before[0] + 4
        assert int(state.word_max.calls[0]) == before[1] + 1
        peer = torch.arange(8, device=device) + step
        assert torch.all(
            slots[:, :-1].view(8, 8, -1) == (40000 + peer).short()[:, None, None]
        )
        assert torch.all(slots[:, -1] == -1)
        assert torch.all(lens.view(8, 8) == (2047 - peer)[:, None])
        assert torch.all(gathered[:, :, :-1] == (40000 + peer)[:, None, None])
        assert torch.all(gathered[:, :, -1] == -1)
        assert torch.all(rider == peer[:, None, None])
        assert torch.all(heads.view(rows, 8, -1) == peer[None, :, None])
        assert torch.all(received.view(8, -1) == peer[:, None] + rank)
        assert torch.all(projected == step + 3.5)
        assert torch.all(winners == 2 * shard + 11 + step)
        assert torch.equal(tokens[:, :1], anchors)
        expected = torch.arange(rounds, device=device) * shard + 11 + step
        assert torch.all(tokens[:, 1:] == expected)
        assert torch.equal(proposals.draft_sample_ids[:rows], tokens[:, 1:])
        probs = proposals.draft_probs[:rows, :rounds]
        assert torch.all(probs.sum(-1) == 1)
        assert torch.all(probs.argmax(-1) == expected)
