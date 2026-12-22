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

"""K3's rank-local Iris storage across weights release, isolated from the heap."""

import math
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import ArchVersion, Platform, current_platform
from tokenspeed_kernel.workspace import register_workspace_region
from torch.utils._python_dispatch import TorchDispatchMode

register_cuda_ci(
    est_time=60, suite="runtime-1gpu", exclusive_gpu="checks managed GPU memory release"
)

pytestmark = pytest.mark.skipif(find_spec("iris") is None, reason="requires Iris")


class _PeerHeaps:
    """Stand in for eight peers on one device, outside the runtime allocator."""

    gpu_id = 0

    def __init__(self, heap_size, device):
        # Keep the simulated peer storage in a separate resident pool so it
        # cannot mask an ordinary rank-local allocation. Only rank zero needs
        # backing on CPU, where no kernels run.
        self.pool = torch.cuda.MemPool() if device.type == "cuda" else None
        scope = torch.cuda.use_mem_pool(self.pool) if self.pool else nullcontext()
        with scope:
            self.storage = torch.empty(
                (8 if self.pool else 1, heap_size), dtype=torch.uint8, device=device
            )
        self.offset = 0

    def get_heap_bases(self):
        return torch.tensor(
            [self.storage.data_ptr() + i * self.storage.stride(0) for i in range(8)],
            device=self.storage.device,
        )

    def empty(self, shape, *, dtype):
        size = math.prod(shape) * dtype.itemsize
        start = self.offset
        self.offset += (size + 1023) // 1024 * 1024
        return self.storage[0, start : start + size].view(dtype).view(shape)

    def zeros(self, shape, *, dtype):
        return self.empty(shape, dtype=dtype).zero_()


def _prepare(device):
    from tokenspeed_kernel.ops.communication import _iris
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        prepare_k3_communication,
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            _iris,
            "get_or_create_context",
            lambda heap_size: _PeerHeaps(heap_size, device),
        )
        patch.setattr(dist, "get_process_group_ranks", lambda group: list(range(8)))
        patch.setattr(dist, "get_rank", lambda: 0)
        patch.setattr(_iris.IrisGroup, "finish_prepare", lambda self: None)
        return prepare_k3_communication(
            group=dist.ProcessGroup(0, 8),
            rank_in_group=0,
            staged_max_numel=4096,
            producer_direct_max_numel=256 * (3584 + 7168),
            attnres_max_numel=16 * 7168,
            attnres_max_rows=16,
            enable_lamport=True,
            sharded_max_rows=256,
            dtype=torch.bfloat16,
            device=device,
            all_reduce=None,
            pull_exchange_max_bytes=128,
            word_max_rows=4,
            topk_merge_max_rows=4 if current_platform().is_cdna4 else 0,
        )


def _local_buffers(state):
    yield state.all_reduce.peers.bases
    yield state.pull_exchange.state
    yield state.word_max.calls
    yield state.lamport.epochs
    yield state.two_shot_epochs
    yield state.attnres.epochs
    yield state.attnres.lamport_epochs
    if current_platform().is_cdna5:
        yield state.all_reduce.lamport.epochs
    else:
        yield state.topk_merge.calls
        yield state.attnres.bank_epochs
        yield state._latent_fp8_sync
        yield state._latent_down_sync


@pytest.mark.parametrize("arch", [ArchVersion(9, 5), ArchVersion(12, 5)])
def test_k3_local_storage_ownership(monkeypatch, arch):
    """Record the storage retained from the workspace scope without a GPU."""
    managed = set()

    class Workspace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                managed.add(result.untyped_storage())
            return result

    platform = replace(current_platform(), vendor="amd", arch_version=arch)
    monkeypatch.setattr(Platform, "_instance", platform)
    register_workspace_region(Workspace)
    try:
        state = _prepare(torch.device("cpu", 0))
        assert state.all_reduce.peers.ctx.storage.untyped_storage() not in managed
        for tensor in _local_buffers(state):
            assert tensor.untyped_storage() in managed
        if platform.is_cdna4:
            assert (state._latent_fp8_sync[:-1] == -1).all()
            assert state._latent_fp8_sync[-1].item() == 0
    finally:
        register_workspace_region(None)


def _check_release():
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    device = torch.device("cuda", 0)
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(lambda: saver.named_region("workspace"))
    state = _prepare(device)
    # The row tail and prefill selection share the communication heap. Verify
    # their borrowed storage remains usable across every release.
    rows = state.sharded.output
    selections = state.sharded.topk_publish
    rows.fill_(3)
    selections.fill_(5)
    # Nonzero contents expose discarded storage even for initially zero counters.
    for tensor in _local_buffers(state):
        if (
            tensor is not state.all_reduce.peers.bases
            and tensor is not state.word_max.calls
        ):
            tensor.fill_(1)
    with saver.named_region("executor_inputs"):
        words = torch.zeros(4, device=device, dtype=torch.int64)
        result = torch.empty_like(words)

    def run():
        # Supply the absent peers' four 16-bit pieces in both stages. Rank
        # zero runs the real word MAX kernel, including its device call count.
        state.word_max.mailbox[:, 1:].zero_()
        state.word_max.mailbox[0, 1:, :, 0].fill_(7)
        state.word_max.mailbox[1, 1:, :, 0].fill_(8)
        state.word_max.run(words, result)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        run()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            run()
    stream.synchronize()
    for cycle in range(3):
        retained = [(t, t.data_ptr(), t.cpu()) for t in _local_buffers(state)]
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == device.index
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        saver.resume(tag="weights")
        assert torch.all(rows == 3)
        assert torch.all(selections == 5)
        for tensor, address, expected in retained:
            assert tensor.data_ptr() == address
            assert torch.equal(tensor.cpu(), expected)
        words.fill_(cycle * 5)
        graph.replay()
        assert result.tolist() == [max(7 + (cycle + 1) % 2, cycle * 5)] * 4
        assert state.word_max.calls.item() == cycle + 2
    register_workspace_region(None)


def test_k3_release_resume():
    if not torch.cuda.is_available() or not (
        current_platform().is_cdna4 or current_platform().is_cdna5
    ):
        pytest.skip("requires a gfx950 or gfx1250 GPU")
    if find_spec("torch_memory_saver") is None:
        pytest.skip("requires the ROCm memory saver")
    import torch_memory_saver

    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "test.runtime.distributed.test_iris_k3_memory_saver",
            ],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            timeout=180,
        )


if __name__ == "__main__":
    _check_release()
