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

"""The ordinary Iris all-reduce of a gfx950 TP4/TP8 group serves its whole
window, staged and producer-direct, and keeps nothing outside the
communication lifecycle across memory release and resume."""

import os
import sys
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tokenspeed.runtime.distributed.mapping import Mapping

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=120, suite="runtime-4gpu", exclusive_group="process-groups")

HIDDEN = 4096


def _ordinary_bytes(device: torch.device) -> int:
    """Bytes held by ordinary Torch allocator segments on ``device``."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _partials(rank: int, rows: int, device: torch.device) -> torch.Tensor:
    """Small integers, so every summation order gives the exact BF16 sum."""
    index = torch.arange(rows * HIDDEN, device=device).view(rows, HIDDEN)
    return ((index % 5 + 1) * (rank + 1)).to(torch.bfloat16)


def _check_window(
    rank: int, world_size: int, device: torch.device, release_cycles: int
) -> None:
    from tokenspeed_kernel.ops.communication.iris import iris_all_reduce_max_bytes
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_ops import prepare_all_reduce_runtime
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["force_deterministic_rsag"] = False
    saver = TorchMemorySaverAdapter.create(
        enable=release_cycles > 0, device=str(device)
    )
    # The executor registers the process's workspace region the same way.
    register_workspace_region(partial(saver.named_region, "workspace"))
    group = tuple(range(world_size))
    backend = AutoBackend()
    backend.configure(use_pynccl=True)
    groups = global_server_args_dict["mapping"].all_reduce_groups
    assert prepare_all_reduce_runtime(groups, torch.bfloat16, backend)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    # What the communication preparation keeps in ordinary segments, the Iris
    # heap among it; the window's reductions must not add to it.
    communication_bytes = _ordinary_bytes(device)

    window_rows = iris_all_reduce_max_bytes(world_size) // (HIDDEN * 2)
    sum_factor = world_size * (world_size + 1) // 2
    like = torch.empty(0, dtype=torch.bfloat16, device=device)

    def expected(rows: int) -> torch.Tensor:
        return _partials(0, rows, device) * sum_factor

    def staged(rows: int) -> torch.Tensor:
        return backend.all_reduce(_partials(rank, rows, device), group)

    def producer_direct(rows: int) -> torch.Tensor:
        shapes = ((rows, HIDDEN),)
        assert backend.can_acquire_all_reduce_outputs(shapes, like, group)
        (output,) = backend.acquire_all_reduce_outputs(shapes, like, group)
        output.copy_(_partials(rank, rows, device))
        return backend.all_reduce((output,), group)[0]

    # Decode verify rows and a prefill chunk up to the window stay on Iris.
    for rows in (192, window_rows):
        assert backend.iris.can_run(_partials(rank, rows, device), group)
        for reduce in (staged, producer_direct):
            torch.testing.assert_close(reduce(rows), expected(rows), atol=0, rtol=0)
    # One row past the window takes RCCL, exactly as well.
    assert not backend.iris.can_run(_partials(rank, window_rows + 1, device), group)
    assert not backend.can_acquire_all_reduce_outputs(
        ((window_rows + 1, HIDDEN),), like, group
    )
    torch.testing.assert_close(
        staged(window_rows + 1), expected(window_rows + 1), atol=0, rtol=0
    )

    # Inputs that outlive a release live where the runtime keeps its own.
    columns = window_rows * HIDDEN // (world_size * 64)
    with saver.named_region("runtime_states"):
        graph_input = torch.empty(
            (window_rows, HIDDEN), dtype=torch.bfloat16, device=device
        )
        local = torch.empty((64, columns), dtype=torch.bfloat16, device=device)
    local.fill_(rank + 1)
    # Graph replays reduce what the staged input holds at replay time.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = backend.all_reduce(graph_input, group)

    def replay() -> None:
        for factor in (2, 3):
            graph_input.copy_(_partials(rank, window_rows, device) * factor)
            graph.replay()
            torch.testing.assert_close(
                graph_output, expected(window_rows) * factor, atol=0, rtol=0
            )

    # A column all-gather borrows the producer buffer and keeps its own local
    # output, allocated on the first gather, after the workspace region exists.
    def gather() -> None:
        gathered = backend.all_gather(local, group, dim=-1).view(
            64, world_size, columns
        )
        for peer in range(world_size):
            assert torch.all(gathered[:, peer] == peer + 1)

    replay()
    gather()
    state = backend.iris.state(group, torch.bfloat16)
    retained = (
        state.producer.data,
        state.staged_two_shot.input,
        backend.iris.get_prepared_all_gather(group, torch.bfloat16).output,
        graph_input,
    )
    addresses = [tensor.data_ptr() for tensor in retained]

    for cycle in range(release_cycles):
        torch.cuda.synchronize(device)
        dist.barrier()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        released = _ordinary_bytes(device)
        assert released == communication_bytes, (cycle, released, communication_bytes)
        saver.resume(tag="weights")
        assert [tensor.data_ptr() for tensor in retained] == addresses
        replay()
        for reduce in (staged, producer_direct):
            torch.testing.assert_close(
                reduce(window_rows), expected(window_rows), atol=0, rtol=0
            )
        gather()
    torch.cuda.synchronize(device)
    register_workspace_region(None)


def _worker(rank: int, world_size: int, rendezvous: str, release_cycles: int) -> None:
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    mapping = Mapping(rank=rank, world_size=world_size, attn_tp_size=world_size)
    pg_manager.init_distributed(
        mapping, distributed_init_method=rendezvous, backend="nccl", device_id=device
    )
    pg_manager.init_process_group(tuple(range(world_size)))
    global_server_args_dict["mapping"] = mapping
    try:
        _check_window(rank, world_size, device, release_cycles)
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _require(world_size: int) -> None:
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("the 16 MiB window is measured on gfx950")
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")


def _spawn(tmp_path, world_size: int, release_cycles: int) -> None:
    mp.spawn(
        _worker,
        args=(world_size, f"file://{tmp_path / 'rendezvous'}", release_cycles),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.skipif(torch.version.hip is None, reason="Iris runs on AMD")
@pytest.mark.parametrize("world_size", [4, 8])
def test_ordinary_all_reduce_serves_the_window(tmp_path, world_size):
    _require(world_size)
    _spawn(tmp_path, world_size, release_cycles=0)


@pytest.mark.skipif(torch.version.hip is None, reason="Iris runs on AMD")
@pytest.mark.parametrize("world_size", [4, 8])
def test_window_keeps_no_ordinary_memory_across_release(tmp_path, world_size):
    _require(world_size)
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        _spawn(tmp_path, world_size, release_cycles=3)
