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
