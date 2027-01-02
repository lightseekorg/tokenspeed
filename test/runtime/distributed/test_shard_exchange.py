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

"""Prepared even shard exchanges (``prepare_shard_exchange``) on real GPUs.

``all_to_all_transpose`` / ``all_to_all_head_scatter`` with an even row split
and a prepared width run the backend's dedicated exchange; every other call
keeps the generic all-to-all. Both must move every bit unchanged: the
prepared path is compared with the NCCL backend on arbitrary bf16 bit
patterns (NaN payloads, infinities, signed zeros), eager and under CUDA
graph replay with new inputs.
"""

import gc
import sys
from datetime import timedelta
from functools import partial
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
    disabled_on_runners_reason="the prepared shard exchange is an NVIDIA NVLink path",
    exclusive_group="process-groups",
)

_HEADS_LOCAL = 3
_DIM = 64
_MAX_ROWS = 16


def _bits(rows: int, width: int, seed: int, device) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randint(-(2**15), 2**15, (rows, width), generator=generator)
    return raw.to(torch.int16).view(torch.bfloat16).to(device)


def _same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _worker(rank: int, degree: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import (
        all_to_all_head_scatter,
        all_to_all_transpose,
        prepare_shard_exchange,
    )
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.logits_processor import (
        prepare_logits_communication,
        prepare_logits_exchanges,
    )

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
        group = tuple(range(degree))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        backend = AutoBackend()
        set_global_backend(backend)
        width = _HEADS_LOCAL * _DIM
        channels = degree * width
        model = _head_model(group, channels, device)
        prepare_logits_exchanges(model, max_tokens=_MAX_ROWS)
        processor = model.logits_processor
        assert (
            processor._dist_argmax_state is processor._LOGITS_DIST_ARGMAX_UNINITIALIZED
        )
        # Startup prepares before KV sizing and again after sampling is wired.
        allocated = torch.cuda.memory_allocated(device)
        prepare_logits_communication(model, max_tokens=_MAX_ROWS)
        assert torch.cuda.memory_allocated(device) == allocated
        # A second layer of the same width shares the prepared exchange.
        assert prepare_shard_exchange(group, channels, _MAX_ROWS, torch.bfloat16)
        nccl = backend.nccl

        def round_trip(rows: list[int], seed: int) -> None:
            shard = _bits(sum(rows), width, seed + rank, device)
            own = all_to_all_transpose(shard, group, input_split_sizes=rows)
            _same_bits(own, all_to_all_transpose(shard, group, rows, backend=nccl))
            logits = model.logits_processor._finish_logits(
                shard,
                model.lm_head,
                None,
                rows,
                local_dp_rows=None,
                require_full_vocab=True,
                is_decode=False,
            )
            _same_bits(logits, own)
            saved_logits = logits.clone()
            heads = own.view(-1, degree * _HEADS_LOCAL, _DIM)
            back = all_to_all_head_scatter(heads, group, output_split_sizes=rows)
            _same_bits(back, all_to_all_head_scatter(heads, group, rows, backend=nccl))
            _same_bits(back.view(-1, width), shard)
            _same_bits(logits, saved_logits)

        # Even splits take the prepared exchange (the backend serves them) ...
        even = [5] * degree
        assert (
            backend.try_shard_exchange(
                _bits(5, channels, 1, device), group, inverse=False
            )
            is not None
        )
        round_trip(even, seed=10)
        round_trip([1] * degree, seed=20)
        round_trip([_MAX_ROWS] * degree, seed=30)
        # ... uneven splits, oversized splits and unprepared widths do not.
        round_trip([3] + [7] * (degree - 1), seed=40)
        round_trip([_MAX_ROWS + 1] * degree, seed=50)
        assert (
            backend.try_shard_exchange(
                _bits(5, channels + 2 * degree, 2, device), group, inverse=False
            )
            is None
        )

        # CUDA graph replay of the prepared exchange with new inputs.
        shard = torch.empty(sum(even), width, dtype=torch.bfloat16, device=device)
        shard.copy_(_bits(sum(even), width, 60 + rank, device))
        torch.cuda.synchronize()
        warm = all_to_all_transpose(shard, group, input_split_sizes=even)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = all_to_all_transpose(shard, group, input_split_sizes=even)
        for seed in (70, 80):
            shard.copy_(_bits(sum(even), width, seed + rank, device))
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            _same_bits(captured, all_to_all_transpose(shard, group, even, backend=nccl))
        del warm
        dist.barrier()
        # All ranks have finished replaying. Drop the graph before releasing
        # its workspace, with the process group still live.
        graph.reset()
        # Drop the registry's reference so the AutoBackend can be collected.
        set_global_backend(nccl)
        del backend
        gc.collect()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("degree", [2, 4])
def test_prepared_exchange_moves_every_bit(degree, tmp_path):
    if torch.cuda.device_count() < degree:
        pytest.skip(f"needs {degree} GPUs")
    rendezvous = f"file://{tmp_path / 'rendezvous'}"
    mp.spawn(_worker, args=(degree, rendezvous), nprocs=degree, join=True)


def _head_model(group, vocab, device):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    model = torch.nn.Module()
    model.lm_head = ParallelLMHead(
        vocab,
        1,
        params_dtype=torch.bfloat16,
        padding_size=1,
        tp_rank=group.index(dist.get_rank()),
        tp_size=len(group),
        tp_group=group,
    ).to(device)
    model.logits_processor = LogitsProcessor(
        PretrainedConfig(vocab_size=vocab),
        skip_all_gather=True,
        do_argmax=False,
        tp_rank=group.index(dist.get_rank()),
        tp_size=len(group),
        tp_group=group,
        attn_tp_size=1,
        dp_lm_head_tp=True,
    )
    return model


def _memory_worker(rank, rendezvous):
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import all_to_all_transpose
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.logits_processor import prepare_logits_communication
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    group = (0, 1)
    process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
    barrier_group = dist.new_group(backend="gloo")
    # NCCL keeps a barrier scalar outside the managed communication storage.
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    def ordinary_bytes():
        segments = [
            segment
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == rank and tuple(segment["segment_pool_id"]) == (0, 0)
        ]
        return tuple(
            sum(segment[key] for segment in segments)
            for key in ("total_size", "allocated_size")
        )

    baseline = ordinary_bytes()
    backend = AutoBackend()
    set_global_backend(backend)
    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
    register_workspace_region(partial(saver.named_region, "workspace"))
    with saver.named_region("runtime_states"):
        model = _head_model(group, 512, device)
        inputs = _bits(14, 256, 200 + rank, device)
    prepare_logits_communication(model, max_tokens=7)
    state = backend._shard_exchanges[group, 512]
    state.prepare_chunk_exchange(1)
    expected = {
        rows: all_to_all_transpose(
            inputs[: 2 * rows], group, [rows] * 2, backend=backend.nccl
        ).cpu()
        for rows in (1, 3, 7)
    }
    retained = [
        inputs,
        model.lm_head.weight,
        state.peers,
        state.control,
        state.output,
        state.chunk_peers,
        state.chunk_flag_peers,
        state.chunk_control,
    ]
    for cycle in range(3):
        snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
        # NCCL's barrier retains a device scalar in the ordinary allocator.
        dist.barrier(group=barrier_group)
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert ordinary_bytes() == baseline
        saver.resume(tag="weights")
        for tensor, address, contents in snapshots:
            assert tensor.data_ptr() == address
            _same_bits(tensor, contents.to(device))
        state.chunk_threshold_bytes = None if cycle == 0 else 1
        for rows in (1, 3, 7):
            actual = model.logits_processor._finish_logits(
                inputs[: 2 * rows],
                model.lm_head,
                None,
                [rows] * 2,
                local_dp_rows=None,
                require_full_vocab=True,
                is_decode=False,
            ).cpu()
            _same_bits(actual, expected[rows])
    dist.barrier()
    register_workspace_region(None)
    set_global_backend(backend.nccl)
    del state, backend
    gc.collect()
    dist.destroy_process_group()


def test_prepared_logits_exchange_survives_release_and_resume(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        mp.spawn(
            _memory_worker,
            args=(f"file://{tmp_path / 'memory-rendezvous'}",),
            nprocs=2,
            join=True,
        )


@torch.inference_mode()
def _decode_projection_worker(rank: int, degree: int, rendezvous: str) -> None:
    from types import SimpleNamespace

    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        prepare_logits_exchanges,
    )
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM
    from tokenspeed.runtime.models.deepseek_v41_dspark import (
        DeepseekV41ForCausalLMDSpark,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=degree,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    group = tuple(range(degree))
    process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
    barrier = dist.new_group(backend="gloo")
    process_group_manager.register_process_group(
        "gloo", group, barrier, name="lm_head_rows"
    )
    backend = AutoBackend()
    set_global_backend(backend)
    mapping = Mapping(
        rank=rank,
        world_size=degree,
        attn_tp_size=1,
        attn_dp_size=degree,
        lm_head_tp_size=degree,
    )
    global_server_args_dict.update(
        mapping=mapping,
        chunked_prefill_size=256,
        numerics="auto",
        disable_deepseek_v41_token_blacklist=False,
    )
    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
    register_workspace_region(partial(saver.named_region, "kernel_state"))
    gen = torch.Generator().manual_seed(902)
    vocab, width, max_rows = 37248, 128, 288
    config = SimpleNamespace(
        text_config=SimpleNamespace(
            model_type="deepseek_v41", vocab_size=vocab, hidden_size=width
        )
    )
    # Exact products keep the CPU reference independent of cuBLAS workspace allocation.
    weight = torch.randint(-4, 5, (vocab, width), generator=gen).bfloat16()
    target = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    draft = DeepseekV41ForCausalLMDSpark.__new__(DeepseekV41ForCausalLMDSpark)
    with (
        saver.named_region("runtime_states"),
        set_default_torch_dtype(torch.bfloat16),
        torch.device(device),
    ):
        for model in (target, draft):
            torch.nn.Module.__init__(model)
            model.mapping = mapping
            model.logits_processor = model.resolve_logits_processor(config)
        target.lm_head = target.resolve_lm_head(config, None, "")
        target.lm_head.weight.copy_(weight.chunk(degree)[rank])
        draft.lm_head = target.lm_head
        hidden = torch.empty(max_rows, width, dtype=torch.bfloat16)
        # A single misaligned owner must use the same collective as the others.
        offset = int(rank == 1)
        middle = torch.empty(123 * width + offset, dtype=hidden.dtype)[offset:].view(
            123, width
        )

    target.logits_processor.prepare_decode_projection(target.lm_head, max_rows)
    assert target.logits_processor._decode_projection is None
    gather_fabric_map()
    # An ineligible shard on just one rank must decline the entire group.
    original = target.lm_head.weight
    if rank == 1:
        with saver.named_region("runtime_states"):
            strided_weight = torch.nn.Parameter(
                original.T.contiguous().T, requires_grad=False
            )
        target.lm_head.weight = strided_weight
    target.logits_processor.prepare_decode_projection(target.lm_head, max_rows)
    assert target.logits_processor._decode_projection is None
    target.lm_head.weight = original

    for model, capacity in ((target, max_rows), (draft, 64)):
        prepare_logits_exchanges(model, max_tokens=max_rows)
        processor = model.logits_processor
        processor.prepare_decode_projection(model.lm_head, capacity)
        assert processor._decode_projection is not None
        assert processor._decode_projection.max_rows == capacity

    projection = target.logits_processor._decode_projection
    proposal = draft.logits_processor._decode_projection
    assert projection.receive.data_ptr() != proposal.receive.data_ptr()

    def project(model, states, counts=None):
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.DECODE,
            query_shard=None,
            all_decode_or_idle=True,
            global_num_tokens=counts if counts is not None else [len(states)] * degree,
        )
        return model.logits_processor._get_logits(
            states, model.lm_head, metadata, require_full_vocab=True
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    middle_graph = torch.cuda.CUDAGraph()
    large_graph = torch.cuda.CUDAGraph()
    fallback_graph = torch.cuda.CUDAGraph()
    counts = [n + 1 for n in group]
    with torch.cuda.stream(stream):
        hidden.zero_()
        middle.zero_()
        with saver.named_region("runtime_states"):
            torch.cuda.current_blas_handle()
        # The shard mask must acquire its own persistent storage during eager warmup.
        project(target, hidden[-65:])
        project(draft, hidden[:64])
        # Eager all-gather requires an aligned input, unlike the captured projection.
        project(target, hidden[: len(middle)])
        project(target, hidden)
        project(target, hidden[: counts[rank]], counts)
        project(draft, hidden[:65])
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            verified = project(target, hidden[-1:])
            proposed = project(draft, hidden[:64])
        # A layout change after preparation must keep all ranks in the same kernel.
        if rank == 1:
            target.lm_head.weight = strided_weight
        with saver.cuda_graph(middle_graph, pool=None, stream=stream, tag="cuda_graph"):
            padded = project(target, middle)
        target.lm_head.weight = original
        with saver.cuda_graph(large_graph, pool=None, stream=stream, tag="cuda_graph"):
            large = project(target, hidden)
        with saver.cuda_graph(
            fallback_graph, pool=None, stream=stream, tag="cuda_graph"
        ):
            uneven = project(target, hidden[: counts[rank]], counts)
            oversized = project(draft, hidden[:65])
    stream.synchronize()
    assert verified.data_ptr() == projection.receive.data_ptr()
    assert large.data_ptr() == verified.data_ptr()
    assert padded.data_ptr() == verified.data_ptr()
    assert proposed.data_ptr() == proposal.receive.data_ptr()
    assert uneven.data_ptr() != verified.data_ptr()
    assert oversized.data_ptr() != proposed.data_ptr()
    for _ in range(2):
        dist.barrier(group=barrier)
        torch.cuda.synchronize()
        gc.collect()
        saver.pause()
        try:
            torch.cuda.empty_cache()
            assert not any(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if s["device"] == rank and tuple(s["segment_pool_id"]) == (0, 0)
            )
        finally:
            saver.resume()
        sample = torch.randint(-4, 5, (max_rows, width), generator=gen).bfloat16()
        hidden.copy_(sample + rank)
        middle.copy_(hidden[: len(middle)])
        target.lm_head.weight.neg_()
        if rank == 1:
            strided_weight.copy_(original)
        weight.neg_()
        assert verified.data_ptr() == projection.receive.data_ptr()
        assert proposed.data_ptr() == proposal.receive.data_ptr()
        graph.replay()
        # Consume the borrowed rows before reusing them, with no host sync between replays.
        small = verified.clone()
        middle_graph.replay()
        uniform = padded.clone()
        large_graph.replay()
        fallback_graph.replay()
        for model, inputs in ((target, sample), (draft, sample[:64])):
            torch.testing.assert_close(
                model.logits_processor._decode_projection.inputs.cpu(),
                torch.cat([inputs + peer for peer in group]),
                rtol=0,
                atol=0,
            )
        expected = (sample + rank) @ weight.T
        torch.testing.assert_close(proposed.cpu(), expected[:64], rtol=0, atol=0)
        torch.testing.assert_close(oversized.cpu(), expected[:65], rtol=0, atol=0)
        expected[:, [0, 2]] = -torch.inf
        torch.testing.assert_close(
            uneven.cpu(), expected[: counts[rank]], rtol=0, atol=0
        )
        torch.testing.assert_close(small.cpu(), expected[-1:], rtol=0, atol=0)
        torch.testing.assert_close(
            uniform.cpu(), expected[: len(middle)], rtol=0, atol=0
        )
        torch.testing.assert_close(large.cpu(), expected, rtol=0, atol=0)
        # Mixed rounds have no exact row table. Include an idle owner.
        mixed = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                logits = target.logits_processor._get_logits(
                    hidden[:rank], target.lm_head, mixed, require_full_vocab=True
                )
            torch.cuda.current_stream().wait_stream(stream)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        torch.testing.assert_close(logits.cpu(), expected[:rank], rtol=0, atol=0)
        del logits
        del small, uniform, expected
    graph.reset()
    middle_graph.reset()
    large_graph.reset()
    fallback_graph.reset()
    del verified, proposed, padded, large, uneven, oversized
    projection.close()
    proposal.close()
    register_workspace_region(None)
    set_global_backend(backend.nccl)
    dist.destroy_process_group()


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_decode_projection_replay_after_resume(degree, tmp_path):
    if (
        torch.version.hip
        or torch.cuda.device_count() < degree
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
    ):
        pytest.skip(f"needs {degree} Blackwell GPUs")
    pytest.importorskip("cutlass.cute")
    saver = pytest.importorskip("torch_memory_saver")
    with saver.configure_subprocess():
        mp.spawn(
            _decode_projection_worker,
            args=(degree, f"file://{tmp_path / 'head-rendezvous'}"),
            nprocs=degree,
            join=True,
        )
