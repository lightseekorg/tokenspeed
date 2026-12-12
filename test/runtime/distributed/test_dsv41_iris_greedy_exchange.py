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

"""DSv4.1's greedy argmax and DSpark walk through Iris instead of RCCL (CDNA4).

Every rank computes the RCCL results first, then prepares the LM head group's
Iris word MAX and pull exchange as ``DeepseekV41ForCausalLM`` does at startup,
and checks that both ops give the same tokens bit for bit, launch no RCCL
kernel, and replay under a CUDA graph. Timings print with ``-s``.

The startup hook's wiring, sizing, no-op cases and target-then-draft reuse
are checked against a stub backend, without running a kernel.
"""

import os
import sys
import types
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, suite="runtime-4gpu", exclusive_group="process-groups")

# DSv4.1-Flash at TP4: 129280 / 4 columns a rank, 127 candidate tiles (odd).
_VOCAB = 129280
_MARKOV_RANK = 64
_BLOCK = 5
_WALK_ROWS = (1, 3, 16, 64)
_ARGMAX_ROWS = (1, 7, 96, 1536, 4096)
_MAX_REQUESTS = 256
# One more than LamportWordMax.MAX_ROWS: the backend must keep RCCL.
_ARGMAX_RCCL_ROWS = 4097


def _shard_heads(rank, degree, device):
    """Replicated bigram table, this rank's projection shard and head stub."""
    local = _VOCAB // degree
    generator = torch.Generator().manual_seed(7)
    # Multiples of 1/8 keep the bias exact in FP32, so the torch reference's
    # GEMM order cannot flip a near tie.
    embedding = torch.randint(-8, 9, (_VOCAB, _MARKOV_RANK), generator=generator) / 8
    projection = torch.randint(-8, 9, (_VOCAB, _MARKOV_RANK), generator=generator) / 8
    embedding = embedding.to(device=device, dtype=torch.bfloat16)
    projection = projection.to(device=device, dtype=torch.bfloat16)
    shard = SimpleNamespace(
        org_vocab_start_index=rank * local,
        num_org_elements=local,
        num_added_elements=0,
    )
    head = SimpleNamespace(
        weight=projection[rank * local : (rank + 1) * local].contiguous(),
        shard_indices=shard,
    )
    markov = SimpleNamespace(
        embedding=SimpleNamespace(weight=embedding), projection=head
    )
    return embedding, projection, markov, head


def _walk_inputs(rows, rank, degree, device):
    local = _VOCAB // degree
    generator = torch.Generator().manual_seed(100 + rows)
    base = torch.randn((rows, _BLOCK, _VOCAB), generator=generator) * 4
    anchors = torch.randint(0, _VOCAB, (rows,), generator=generator)
    base = base.to(device)
    return (
        base,
        base[:, :, rank * local : (rank + 1) * local].contiguous(),
        anchors.to(device=device, dtype=torch.int32),
    )


def _argmax_inputs(rows, rank, degree, device):
    local = _VOCAB // degree
    generator = torch.Generator().manual_seed(200 + rows)
    logits = torch.randn((rows, _VOCAB), generator=generator)
    # Cross-shard ties: the lowest token id must win, as torch.argmax picks.
    logits[0, 5] = logits[0, local + 5] = 1e4
    logits = logits.to(device)
    return logits, logits[:, rank * local : (rank + 1) * local].contiguous()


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


def _is_collective_library(name):
    lowered = name.lower()
    return "nccl" in lowered or "rccl" in lowered


def _time_us(fn, coordination, graphs, iters=200):
    """Mean microseconds per CUDA graph replay of ``fn``, the graph, its output.

    Every rank must capture: a rank timing eagerly against peers replaying
    would mismatch the collectives, so a capture failure on any rank fails
    all of them. The graph is also appended to ``graphs``, which the worker
    releases before process-group teardown.
    """
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    error = None
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        cuda_graph = torch.cuda.CUDAGraph()
        graphs.append(cuda_graph)
        with torch.cuda.graph(cuda_graph):
            out = fn()
    except Exception as exc:
        error = exc
    failed = torch.tensor([int(error is not None)])
    dist.all_reduce(failed, group=coordination)
    if error is not None:
        raise RuntimeError("CUDA graph capture failed") from error
    if int(failed):
        raise RuntimeError("CUDA graph capture failed on a peer rank")
    dist.barrier()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    for _ in range(iters):
        cuda_graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters, cuda_graph, out


def _replayed(cuda_graph, out):
    """Poison the graph's output, replay once and return what it wrote."""
    out.fill_(-1)
    cuda_graph.replay()
    torch.cuda.synchronize()
    return out


def _worker(rank, degree, rendezvous):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    from tokenspeed_kernel.numerics.torch.sampling import torch_dspark_block_greedy

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.logits_processor import VocabParallelArgmax
    from tokenspeed.runtime.models.deepseek_v41 import _prepare_iris_greedy_exchange
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        dspark_greedy_workspace,
        sample_dspark_block_greedy,
    )

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=degree,
        device_id=device,
        timeout=timedelta(seconds=300),
    )
    # Every captured graph, reset before teardown: process-group shutdown
    # blocks while a graph that captured RCCL collectives is alive, so a failed
    # check would otherwise hang the workers instead of reporting.
    graphs = []
    try:
        group = tuple(range(degree))
        coordination = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group("gloo", group, coordination)
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        local = _VOCAB // degree
        embedding, projection, markov, head = _shard_heads(rank, degree, device)
        candidates, partials = dspark_greedy_workspace(
            degree, _MAX_REQUESTS, local, device
        )
        argmax = VocabParallelArgmax(group, rank * local)

        def walk(local_base, anchors, out):
            return sample_dspark_block_greedy(
                local_base, anchors, markov, head, group, candidates, partials, out
            )

        # RCCL references, before the group has its Iris exchanges.
        walk_ref, walk_rccl_us, walk_rccl_kernels = {}, {}, set()
        for rows in _WALK_ROWS:
            base, local_base, anchors = _walk_inputs(rows, rank, degree, device)
            out = torch.empty((rows, _BLOCK), dtype=torch.int32, device=device)
            walk(local_base, anchors, out)
            expected = torch_dspark_block_greedy(base, anchors, embedding, projection)
            assert torch.equal(out.long(), expected), f"walk rows={rows} vs torch"
            walk_ref[rows] = out.clone()
            walk_rccl_kernels |= _kernel_names(
                lambda local_base=local_base, anchors=anchors, out=out: walk(
                    local_base, anchors, out
                )
            )
            walk_rccl_us[rows], graph, _ = _time_us(
                lambda local_base=local_base, anchors=anchors, out=out: walk(
                    local_base, anchors, out
                ),
                coordination,
                graphs,
            )
            replayed = _replayed(graph, out)
            assert torch.equal(replayed, walk_ref[rows]), f"walk rows={rows} replay"
        argmax_ref, argmax_rccl_us, argmax_rccl_kernels = {}, {}, set()
        for rows in (*_ARGMAX_ROWS, _ARGMAX_RCCL_ROWS):
            logits, local_logits = _argmax_inputs(rows, rank, degree, device)
            tokens = argmax(local_logits)
            assert torch.equal(tokens, torch.argmax(logits, dim=-1)), rows
            argmax_ref[rows] = tokens.clone()
            argmax_rccl_kernels |= _kernel_names(
                lambda local_logits=local_logits: argmax(local_logits)
            )
            argmax_rccl_us[rows], graph, tokens = _time_us(
                lambda local_logits=local_logits: argmax(local_logits),
                coordination,
                graphs,
            )
            replayed = _replayed(graph, tokens)
            assert torch.equal(replayed, argmax_ref[rows]), f"argmax rows={rows}"
        # The detector must see RCCL where it runs.
        assert any(map(_is_collective_library, walk_rccl_kernels))
        assert any(map(_is_collective_library, argmax_rccl_kernels))

        requests = _MAX_REQUESTS
        assert _prepare_iris_greedy_exchange(
            group,
            # Past the 1536 verify rows of c256: the word MAX's capacity.
            word_max_rows=max(_ARGMAX_ROWS),
            exchange_bytes=(requests + requests % 2)
            * candidates.shape[-1]
            * candidates.element_size(),
        )
        # The draft prepares the same group again; that reuses the target's.
        assert _prepare_iris_greedy_exchange(
            group, word_max_rows=requests, exchange_bytes=16
        )
        exchange = backend.iris._pull_exchanges[group]
        word_max = backend.iris._word_maxes[group]
        assert word_max.max_rows == max(_ARGMAX_ROWS)
        # The drafter's real workspace must fit the exchange, or its walk
        # silently keeps RCCL.
        assert partials.numel() * partials.element_size() <= exchange.max_bytes

        report = []
        for rows in _WALK_ROWS:
            _, local_base, anchors = _walk_inputs(rows, rank, degree, device)
            out = torch.empty((rows, _BLOCK), dtype=torch.int32, device=device)
            epoch = int(exchange.state[0])
            walk(local_base, anchors, out)
            torch.cuda.synchronize()
            assert int(exchange.state[0]) != epoch, f"walk rows={rows} skipped Iris"
            assert torch.equal(out, walk_ref[rows]), f"walk rows={rows} vs RCCL"
            kernels = _kernel_names(
                lambda local_base=local_base, anchors=anchors, out=out: walk(
                    local_base, anchors, out
                )
            )
            assert not any(map(_is_collective_library, kernels)), sorted(kernels)
            assert any("iris_pull_exchange" in name for name in kernels), kernels
            iris_us, graph, _ = _time_us(
                lambda local_base=local_base, anchors=anchors, out=out: walk(
                    local_base, anchors, out
                ),
                coordination,
                graphs,
            )
            replayed = _replayed(graph, out)
            assert torch.equal(replayed, walk_ref[rows]), f"walk rows={rows} replay"
            report.append(
                f"walk   rows={rows:5d} rccl={walk_rccl_us[rows]:8.1f}us "
                f"iris={iris_us:8.1f}us graph=True"
            )
        for rows in _ARGMAX_ROWS:
            _, local_logits = _argmax_inputs(rows, rank, degree, device)
            calls = int(word_max.calls[0])
            tokens = argmax(local_logits)
            torch.cuda.synchronize()
            assert int(word_max.calls[0]) != calls, f"argmax rows={rows} skipped Iris"
            assert torch.equal(tokens, argmax_ref[rows]), f"argmax rows={rows}"
            kernels = _kernel_names(
                lambda local_logits=local_logits: argmax(local_logits)
            )
            assert not any(map(_is_collective_library, kernels)), sorted(kernels)
            assert any("iris_lamport_word_max" in name for name in kernels), kernels
            iris_us, graph, tokens = _time_us(
                lambda local_logits=local_logits: argmax(local_logits),
                coordination,
                graphs,
            )
            replayed = _replayed(graph, tokens)
            assert torch.equal(replayed, argmax_ref[rows]), f"argmax rows={rows} graph"
            report.append(
                f"argmax rows={rows:5d} rccl={argmax_rccl_us[rows]:8.1f}us "
                f"iris={iris_us:8.1f}us graph=True"
            )
        # Above the word MAX's rows the backend keeps RCCL, still exact.
        _, local_logits = _argmax_inputs(_ARGMAX_RCCL_ROWS, rank, degree, device)
        calls = int(word_max.calls[0])
        tokens = argmax(local_logits)
        torch.cuda.synchronize()
        assert int(word_max.calls[0]) == calls, "argmax past capacity ran Iris"
        assert torch.equal(tokens, argmax_ref[_ARGMAX_RCCL_ROWS])
        if rank == 0:
            print("\n" + "\n".join(report), flush=True)
        dist.barrier()
    finally:
        for graph in graphs:
            graph.reset()
        dist.destroy_process_group()


@pytest.mark.parametrize("degree", [int(os.environ.get("TS_B5_DEGREE", "4"))])
def test_dsv41_greedy_exchanges_match_rccl_through_iris(tmp_path, degree):
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or torch.cuda.device_count() < degree:
        pytest.skip(f"requires {degree} GPUs")
    if not current_platform().is_cdna4:
        pytest.skip("the Iris word MAX and pull exchange run on CDNA4")
    mp.spawn(
        _worker,
        args=(degree, f"file://{tmp_path / 'rendezvous'}"),
        nprocs=degree,
        join=True,
    )


# Startup hook checks that run no kernel. DSv4.1-Flash at TP4 has 32320 local
# columns, so 127 candidate tiles; a DSpark verify step is 6 rows a request.
_TP4_LOCAL_VOCAB = 32320
_TP4_TILES = 127
_VERIFY_WIDTH = 6


def _platform(cdna4):
    return SimpleNamespace(is_cdna4=cdna4)


def _model_stub(lm_head, tp_group=(0, 1, 2, 3)):
    """A ``DeepseekV41ForCausalLM`` stand-in carrying what the hook reads."""
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM

    model = SimpleNamespace(
        model=None,
        monokernel=None,
        lm_head=lm_head,
        logits_processor=SimpleNamespace(tp_group=tp_group),
    )
    model._prepare_v41_greedy_exchanges = partial(
        DeepseekV41ForCausalLM._prepare_v41_greedy_exchanges, model
    )
    model.prepare_communication_runtime = partial(
        DeepseekV41ForCausalLM.prepare_communication_runtime, model
    )
    return model


def _vocab_parallel_head(local_vocab):
    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(head)
    head.num_embeddings_per_partition = local_vocab
    return head


def _server_args(monkeypatch, requests, graph_requests=None):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "max_num_seqs", requests)
    monkeypatch.setitem(
        global_server_args_dict,
        "max_cudagraph_capture_size",
        requests if graph_requests is None else graph_requests,
    )
    monkeypatch.setitem(
        global_server_args_dict, "speculative_num_draft_tokens", _VERIFY_WIDTH
    )
    monkeypatch.setitem(global_server_args_dict, "speculative_algorithm", "DSPARK")


@pytest.mark.parametrize("cdna4", [False, True])
def test_greedy_exchange_hook_skips_replicated_head(monkeypatch, cdna4):
    """Attention DP without --lm-head-tp keeps a ReplicatedLinear head."""
    from tokenspeed.runtime.models import deepseek_v41

    monkeypatch.setattr(deepseek_v41, "current_platform", lambda: _platform(cdna4))
    prepare = Mock(side_effect=AssertionError("must not prepare"))
    monkeypatch.setattr(deepseek_v41, "_prepare_iris_greedy_exchange", prepare)
    replicated = SimpleNamespace(weight=None)  # no num_embeddings_per_partition
    assert _model_stub(replicated).prepare_communication_runtime(4096) is False
    unsharded = _model_stub(replicated, tp_group=None)
    assert unsharded.prepare_communication_runtime(4096) is False


def test_greedy_exchange_hook_is_a_no_op_off_cdna4(monkeypatch):
    from tokenspeed.runtime.models import deepseek_v41

    monkeypatch.setattr(deepseek_v41, "current_platform", lambda: _platform(False))
    prepare = Mock(side_effect=AssertionError("must not prepare"))
    monkeypatch.setattr(deepseek_v41, "_prepare_iris_greedy_exchange", prepare)
    _server_args(monkeypatch, 32)
    head = _vocab_parallel_head(_TP4_LOCAL_VOCAB)
    assert _model_stub(head).prepare_communication_runtime(4096) is False
    # A single-rank head has nothing to exchange, on CDNA4 too.
    monkeypatch.setattr(deepseek_v41, "current_platform", lambda: _platform(True))
    assert _model_stub(head, tp_group=(0,)).prepare_communication_runtime(1) is False


@pytest.mark.parametrize(
    "requests, graph_requests", [(1, 1), (32, 32), (256, 256), (32, 64), (33, 1)]
)
def test_greedy_exchange_hook_sizes_tp4(monkeypatch, requests, graph_requests):
    from tokenspeed.runtime.models import deepseek_v41
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        dspark_greedy_workspace,
    )

    monkeypatch.setattr(deepseek_v41, "current_platform", lambda: _platform(True))
    prepare = Mock(return_value=True)
    monkeypatch.setattr(deepseek_v41, "_prepare_iris_greedy_exchange", prepare)
    _server_args(monkeypatch, requests, graph_requests)
    group = (0, 1, 2, 3)
    model = _model_stub(_vocab_parallel_head(_TP4_LOCAL_VOCAB), group)
    assert model.prepare_communication_runtime(4096) is True
    bound = max(requests, graph_requests)
    prepare.assert_called_once_with(
        group,
        word_max_rows=bound * _VERIFY_WIDTH,
        exchange_bytes=(bound + bound % 2) * _TP4_TILES * 8,
    )
    # The drafter's workspace (max_num_seqs rows, rounded up to even) fits.
    _, partials = dspark_greedy_workspace(4, requests, _TP4_LOCAL_VOCAB, "cpu")
    assert partials.shape[-1] == _TP4_TILES
    exchange_bytes = prepare.call_args.kwargs["exchange_bytes"]
    assert partials.numel() * partials.element_size() <= exchange_bytes


class _StubIris:
    """Records what the hook installs on one Iris backend."""

    def __init__(self):
        self.peers = SimpleNamespace(finish_prepare=Mock())
        self._word_maxes, self._pull_exchanges = {}, {}

    def state(self, group, dtype):
        return SimpleNamespace(peers=self.peers)

    def install_word_max(self, group, state):
        assert group not in self._word_maxes
        self._word_maxes[group] = state

    def install_pull_exchange(self, group, state):
        assert group not in self._pull_exchanges
        self._pull_exchanges[group] = state


def _stub_backend():
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

    backend = AutoBackend.__new__(AutoBackend)
    stub = _StubIris()
    backend.__dict__["_stub_iris"] = stub
    return backend, stub


def _stub_iris_kernels(monkeypatch):
    class _WordMax:
        MAX_ROWS = 4096

        def __init__(self, rows):
            self.max_rows = rows

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    package = "tokenspeed_kernel.ops.communication"
    module(
        f"{package}._iris.pull_exchange",
        IrisPullExchange=lambda peers, nbytes: SimpleNamespace(max_bytes=nbytes),
    )
    module(f"{package}._iris.word_max", LamportWordMax=_WordMax)
    module(
        f"{package}.iris",
        iris_lamport_word_max_supported=lambda world_size: True,
        prepare_iris_lamport_word_max=lambda all_reduce, rows: _WordMax(rows),
    )


def test_greedy_exchange_target_then_draft_through_model_runner(monkeypatch):
    """ModelRunner prepares the target, then the draft on the same group."""
    from tokenspeed.runtime.distributed import comm_backend
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.models import deepseek_v41

    monkeypatch.setattr(deepseek_v41, "current_platform", lambda: _platform(True))
    _stub_iris_kernels(monkeypatch)
    monkeypatch.setattr(AutoBackend, "iris", property(lambda self: self._stub_iris))
    monkeypatch.setattr(
        AutoBackend, "prepare_all_reduce_runtime", lambda self, group, dtype: True
    )
    backend, iris = _stub_backend()
    monkeypatch.setattr(comm_backend, "get_global_backend", lambda: backend)
    _server_args(monkeypatch, 32)
    group = (0, 1, 2, 3)

    def runner(model):
        return SimpleNamespace(
            expert_placement=None,
            prepare_dp_linear_communication=lambda max_num_tokens: False,
            model=model,
        )

    target = _model_stub(_vocab_parallel_head(_TP4_LOCAL_VOCAB), group)
    draft = _model_stub(_vocab_parallel_head(_TP4_LOCAL_VOCAB), group)
    assert ModelRunner.prepare_communication_runtime(runner(target), 4096)
    assert iris._word_maxes[group].max_rows == 32 * _VERIFY_WIDTH
    assert iris._pull_exchanges[group].max_bytes == 32 * _TP4_TILES * 8
    word_max, exchange = iris._word_maxes[group], iris._pull_exchanges[group]
    # The draft reuses the target's exchanges rather than installing again.
    assert ModelRunner.prepare_communication_runtime(runner(draft), 4096)
    assert iris._word_maxes[group] is word_max
    assert iris._pull_exchanges[group] is exchange
    # A request that outgrows them fails loudly.
    _server_args(monkeypatch, 64)
    with pytest.raises(RuntimeError, match="Cannot grow"):
        draft.prepare_communication_runtime(4096)
    # A replaced global backend gets its own exchanges.
    _server_args(monkeypatch, 32)
    fresh, fresh_iris = _stub_backend()
    monkeypatch.setattr(comm_backend, "get_global_backend", lambda: fresh)
    assert target.prepare_communication_runtime(4096)
    assert group in fresh_iris._word_maxes and group in fresh_iris._pull_exchanges
