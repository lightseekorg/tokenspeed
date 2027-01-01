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

"""CPU checks for managed versus resident native allocation scopes."""

import gc
import os
import subprocess
import sys
import weakref
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace
from unittest.mock import sentinel

import numpy as np
import pytest
import torch

from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
from tokenspeed.runtime.utils import torch_memory_saver_adapter as adapter

register_cuda_ci(est_time=30, suite="runtime-1gpu", exclusive_group="process-groups")


class CpuMemorySaver:
    """Stand in for the unavailable CUDA allocator, retaining region semantics."""

    def __init__(self, allocations):
        self.active = False
        self.tag = None
        self.cpu_backup = False
        self.allocations = allocations
        self.snapshots = {}
        self.nccl_resident = True
        self.pending_work = False

    def synchronize(self):
        self.pending_work = False

    def suspend_nccl(self):
        self.nccl_resident = False

    def resume_nccl(self):
        self.nccl_resident = True

    @contextmanager
    def region(self, *, tag, enable_cpu_backup):
        assert not self.active
        self.active = True
        self.tag = tag
        self.cpu_backup = enable_cpu_backup
        try:
            yield
        finally:
            assert self.active
            self.active = False
            self.tag = None

    @contextmanager
    def disable(self):
        # The real CUDA allocator rejects disable() outside an active region.
        assert self.active
        self.active = False
        try:
            yield
        finally:
            self.active = True

    def allocate(self, value):
        tensor = torch.tensor([value], dtype=torch.int32)
        self.allocations.append(
            (self.tag if self.active else None, tensor, self.active and self.cpu_backup)
        )
        return tensor

    def pause(self, *, tag):
        assert not self.pending_work, "unmapped storage before pending work completed"
        for allocation_tag, tensor, cpu_backup in self.allocations:
            if allocation_tag == tag:
                if cpu_backup:
                    self.snapshots[tensor.data_ptr()] = tensor.clone()
                tensor.zero_()

    def resume(self, *, tag):
        for allocation_tag, tensor, cpu_backup in self.allocations:
            if allocation_tag == tag and cpu_backup:
                tensor.copy_(self.snapshots.pop(tensor.data_ptr()))


def _set_adapter_build(monkeypatch, backend):
    # The adapter only checks presence. Driver probes must see the real build.
    version = SimpleNamespace(
        cuda=sentinel.cuda_build if backend == "cuda" else None,
        hip=sentinel.hip_build if backend == "hip" else None,
    )
    monkeypatch.setattr(
        adapter, "torch", SimpleNamespace(version=version, cuda=torch.cuda)
    )


@pytest.fixture(params=["cuda", "hip"])
def memory(monkeypatch, request):
    _set_adapter_build(monkeypatch, request.param)
    monkeypatch.setattr(adapter, "_non_expandable_allocation", nullcontext)
    allocations = []
    saver = CpuMemorySaver(allocations)
    monkeypatch.setattr(adapter, "_primary_memory_saver", saver, raising=False)
    monkeypatch.setattr(
        adapter,
        "_buffer_memory_savers",
        {
            "persistent_buffers": CpuMemorySaver(allocations),
            "kv_persistent_buffers": CpuMemorySaver(allocations),
        },
        raising=False,
    )
    return saver


@pytest.fixture
def buffers(memory):
    return adapter._buffer_memory_savers["persistent_buffers"]


def test_native_storage_initializes_after_weight_region_and_survives_discard(memory):
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    communication = []
    with saver.region(tag="weights", enable_cpu_backup=False):
        weight = memory.allocate(5)
        adapter.initialize_communication(
            lambda: communication.append(memory.allocate(7))
        )
        assert communication == []
        derived_weight = memory.allocate(11)
    saver.pause(tag="weights")
    assert weight.item() == derived_weight.item() == 0
    assert communication[0].item() == 7


def test_multiple_preparations_finish_before_region_returns(memory):
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    outputs = []
    with saver.region(tag="weights", enable_cpu_backup=False):
        for value in (3, 5, 7):
            adapter.initialize_communication(
                lambda value=value: outputs.append(memory.allocate(value))
            )
        assert outputs == []
    saver.pause(tag="weights")
    assert [tensor.item() for tensor in outputs] == [3, 5, 7]


def test_kv_persistent_region_isolates_from_discardable_and_survives_weights_sleep(
    memory,
):
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    kv_pool = adapter._buffer_memory_savers["kv_persistent_buffers"]
    assert kv_pool is not memory
    assert kv_pool is not adapter._buffer_memory_savers["persistent_buffers"]
    with saver.region(tag="kv_cache", enable_cpu_backup=False):
        discardable_kv = memory.allocate(13)
    with saver.kv_persistent_region():
        seq_table = kv_pool.allocate(42)
    # Weights-only sleep leaves kv_persistent_region intact.
    saver.pause(tag="weights")
    assert seq_table.item() == 42
    saver.resume(tag="weights")
    assert seq_table.item() == 42
    # Full/KV sleep discards primary discardable KV while backing up kv_persistent_region.
    saver.pause(tag="kv_cache")
    assert discardable_kv.item() == seq_table.item() == 0
    saver.resume(tag="kv_cache")
    assert discardable_kv.item() == 0
    assert seq_table.item() == 42


def test_failed_weight_load_does_not_initialize_communication(memory):
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    outputs = []
    with pytest.raises(RuntimeError, match="load failed"):
        with saver.region(tag="weights", enable_cpu_backup=False):
            adapter.initialize_communication(
                lambda: outputs.append(memory.allocate(13))
            )
            raise RuntimeError("load failed")
    assert outputs == []
    adapter.initialize_communication(lambda: outputs.append(memory.allocate(17)))
    assert outputs[0].item() == 17


def test_preparation_failure_fails_loading_after_managed_scope_exits(memory):
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")

    def fail():
        assert not memory.active
        raise RuntimeError("native preparation failed")

    with pytest.raises(RuntimeError, match="native preparation failed"):
        with saver.region(tag="weights", enable_cpu_backup=False):
            adapter.initialize_communication(fail)
    assert not memory.active


def test_disabled_adapter_initializes_communication_immediately(memory):
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device="cuda")
    outputs = []
    with saver.region(tag="weights", enable_cpu_backup=False):
        adapter.initialize_communication(lambda: outputs.append(memory.allocate(23)))
        assert outputs[0].item() == 23
    memory.pause(tag="weights")
    assert outputs[0].item() == 23


def test_enabled_gpu_saver_refuses_a_cpu_torch_build(monkeypatch):
    _set_adapter_build(monkeypatch, "cpu")
    with pytest.raises(RuntimeError, match="requires a CUDA or ROCm PyTorch build"):
        adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_disabled_adapter_can_run_without_optional_packages(monkeypatch, device):
    monkeypatch.setitem(sys.modules, "torch_memory_saver", None)
    monkeypatch.setitem(sys.modules, "torch_npu_memory_saver", None)
    monkeypatch.setitem(
        sys.modules, "tokenspeed.runtime.utils.ascend_memory_saver_adapter", None
    )
    with adapter.TorchMemorySaverAdapter.create(enable=False, device=device).region():
        pass


def test_enabled_npu_saver_reports_its_missing_optional_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu_memory_saver", None)
    monkeypatch.delitem(
        sys.modules,
        "tokenspeed.runtime.utils.ascend_memory_saver_adapter",
        raising=False,
    )
    with pytest.raises(
        ModuleNotFoundError, match="pip install tokenspeed-torch-memory-saver-npu"
    ):
        adapter.TorchMemorySaverAdapter.create(enable=True, device="npu")


def test_graph_rng_storage_survives_sleep_before_graph_replay(
    memory, buffers, monkeypatch
):
    class CudaGraph:
        """Replace unavailable CUDA capture, retaining its RNG Tensor owners."""

        def __init__(self):
            self.seed = None
            self.offset = None

        def register_generator_state(self, generator):
            self.seed = buffers.allocate(17)
            self.offset = buffers.allocate(29)

    @contextmanager
    def capture(**kwargs):
        assert not buffers.active
        yield

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "default_generators", (object(),))
    monkeypatch.setattr(memory, "cuda_graph", capture, raising=False)
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    graph = CudaGraph()
    with saver.cuda_graph(graph, pool=None, stream=None, tag="cuda_graph"):
        temporary = memory.allocate(41)
    tensors = (graph.seed, graph.offset)
    addresses = [tensor.data_ptr() for tensor in tensors]
    for _ in range(3):
        saver.pause(tag="weights")
        assert all(tensor.item() == 0 for tensor in tensors)
        saver.resume(tag="weights")
        assert [tensor.data_ptr() for tensor in tensors] == addresses
        assert [tensor.item() for tensor in tensors] == [17, 29]
        assert temporary.item() == 41


def test_capture_segment_uses_thread_local_mode_and_preserves_rng_storage(
    memory, buffers, monkeypatch
):
    """Managed segment capture passes capture_error_mode and backs up RNG."""

    class CudaGraph:
        """Replace unavailable CUDA capture, retaining its RNG Tensor owners."""

        def __init__(self):
            self.seed = None
            self.offset = None

        def register_generator_state(self, generator):
            self.seed = buffers.allocate(17)
            self.offset = buffers.allocate(29)

    observed_modes = []

    @contextmanager
    def capture(**kwargs):
        assert not buffers.active
        observed_modes.append(kwargs["capture_error_mode"])
        yield

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "default_generators", (object(),))
    monkeypatch.setattr(memory, "cuda_graph", capture, raising=False)
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    graph = CudaGraph()
    with saver.capture_segment(
        graph,
        pool=None,
        stream=None,
        tag="cuda_graph",
        capture_error_mode="thread_local",
    ):
        temporary = memory.allocate(41)
    assert observed_modes == ["thread_local"]
    tensors = (graph.seed, graph.offset)
    addresses = [tensor.data_ptr() for tensor in tensors]
    saver.pause(tag="weights")
    assert all(tensor.item() == 0 for tensor in tensors)
    saver.resume(tag="weights")
    assert [tensor.data_ptr() for tensor in tensors] == addresses
    assert [tensor.item() for tensor in tensors] == [17, 29]
    assert temporary.item() == 41


@pytest.mark.parametrize(
    "name",
    [
        "executor_inputs",
        "runtime_states",
        "attention_state",
        "cache_layout",
        "cache_transfer",
        "workspace",
        "kernel_state",
    ],
)
def test_named_buffers_preserve_contents_and_addresses_across_discard(
    memory, buffers, name
):
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    nested_saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.region(tag="weights", enable_cpu_backup=False):
        weight = memory.allocate(5)
    with saver.region(tag="kv_cache", enable_cpu_backup=False):
        kv = memory.allocate(19)
    with saver.named_region(name):
        constant = buffers.allocate(7)
        nested_name = "workspace" if name != "workspace" else "attention_state"
        with nested_saver.named_region(nested_name):
            index = buffers.allocate(11)
    addresses = (constant.data_ptr(), index.data_ptr())

    saver.pause(tag="kv_cache")
    assert kv.item() == 0
    assert (weight.item(), constant.item(), index.item()) == (5, 7, 11)
    for _ in range(2):
        saver.pause(tag="weights")
        assert weight.item() == constant.item() == index.item() == 0
        saver.resume(tag="weights")
        assert weight.item() == 0
        assert (constant.item(), index.item()) == (7, 11)
        assert (constant.data_ptr(), index.data_ptr()) == addresses


def test_named_buffer_scope_is_restored_after_failure(memory, buffers):
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with pytest.raises(RuntimeError, match="allocation failed"):
        with saver.named_region("executor_inputs"):
            with saver.named_region("workspace"):
                raise RuntimeError("allocation failed")
    with saver.named_region("runtime_states"):
        constant = buffers.allocate(13)
    saver.pause(tag="weights")
    saver.resume(tag="weights")
    assert constant.item() == 13


@pytest.mark.parametrize(
    "name",
    [
        "executor_inputs",
        "runtime_states",
        "attention_state",
        "cache_layout",
        "cache_transfer",
        "workspace",
        "kernel_state",
    ],
)
def test_disabled_named_region_leaves_allocations_resident(memory, buffers, name):
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device="cuda")
    with saver.named_region(name):
        constant = buffers.allocate(17)
    memory.pause(tag="weights")
    assert constant.item() == 17


@pytest.mark.parametrize("enabled", [True, False])
def test_unknown_named_region_is_rejected(memory, enabled):
    saver = adapter.TorchMemorySaverAdapter.create(enable=enabled, device="cuda")
    with pytest.raises(KeyError, match="unknown_owner"):
        with saver.named_region("unknown_owner"):
            pytest.fail("unknown region entered its allocation scope")


def _segment_pool(tensor: torch.Tensor) -> tuple[int, int]:
    address = tensor.data_ptr()
    for segment in torch.cuda.memory_snapshot():
        if segment["address"] <= address < segment["address"] + segment["total_size"]:
            return tuple(segment["segment_pool_id"])
    raise AssertionError("tensor outside every allocator segment")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA allocator")
def test_disabled_kernel_state_keeps_out_of_transient_segments():
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device="cuda")
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    transient = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    del transient
    with saver.named_region("kernel_state"):
        state = torch.zeros(12 << 20, dtype=torch.uint8, device="cuda")
        with saver.named_region("kernel_state"):
            nested = torch.zeros(12 << 20, dtype=torch.uint8, device="cuda")
    torch.cuda.empty_cache()
    assert _segment_pool(nested) == _segment_pool(state)
    assert _segment_pool(state) != (0, 0)
    # The freed transient segment is released; only the state's stay.
    assert torch.cuda.memory_reserved() - reserved <= 24 << 20


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA allocator")
@pytest.mark.parametrize(
    "name",
    [
        "executor_inputs",
        "runtime_states",
        "attention_state",
        "cache_layout",
        "cache_transfer",
        "workspace",
    ],
)
def test_disabled_named_regions_keep_the_default_pool_and_its_release(name):
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device="cuda")
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    with saver.named_region(name):
        buffer = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    assert _segment_pool(buffer) == (0, 0)
    del buffer
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() == reserved


def test_disabled_kernel_state_is_unmanaged_without_cuda(monkeypatch):
    def no_cuda(*args, **kwargs):
        raise AssertionError("queried CUDA on a build without it")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("is_current_stream_capturing", "current_device", "MemPool"):
        monkeypatch.setattr(torch.cuda, name, no_cuda)
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device="npu")
    with saver.named_region("kernel_state"):
        state = torch.zeros(4)
    assert state.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA allocator")
def test_disabled_kernel_state_pools_again_after_a_failed_scope():
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device="cuda")
    with pytest.raises(RuntimeError, match="allocation failed"):
        with saver.named_region("kernel_state"):
            raise RuntimeError("allocation failed")
    assert adapter._active_buffer_pool.get() is None
    with saver.named_region("kernel_state"):
        state = torch.zeros(12 << 20, dtype=torch.uint8, device="cuda")
    assert _segment_pool(state) != (0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA allocator")
def test_disabled_kernel_state_around_graph_capture():
    saver = adapter.TorchMemorySaverAdapter.create(enable=False, device="cuda")
    with saver.named_region("kernel_state"):
        state = torch.zeros(1024, dtype=torch.float32, device="cuda")
    source = torch.arange(1024, dtype=torch.float32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with saver.named_region("kernel_state"):
            scratch = source * 2
        state.add_(scratch)
    with saver.named_region("kernel_state"):
        later = torch.zeros(1024, dtype=torch.float32, device="cuda")
    # The capture owns what it allocates; state before and after it keeps its pool.
    assert _segment_pool(scratch) == tuple(graph.pool())
    assert _segment_pool(state) == _segment_pool(later) != (0, 0)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(state, source * 4)
    assert torch.count_nonzero(later).item() == 0


@pytest.mark.parametrize("nccl_suspendable", [False, True])
def test_gpu_graph_region_routes_to_its_pool(memory, nccl_suspendable):
    from tokenspeed.runtime.engine.memory_occupation import memory_regions

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.region(tag="weights", enable_cpu_backup=False):
        weight = memory.allocate(5)
    with saver.region(tag="cuda_graph", enable_cpu_backup=False):
        scratch = memory.allocate(7)
    regions = memory_regions(
        memory,
        saver,
        graph_tag="cuda_graph",
        nccl_suspendable=nccl_suspendable,
        synchronize_kv_before_registration=False,
    )
    assert list(regions) == ["kv_cache", "weights", "cuda_graph"] + (
        ["nccl"] if nccl_suspendable else []
    )
    memory.pending_work = True
    regions["cuda_graph"].release()
    regions["cuda_graph"].resume()
    assert (weight.item(), scratch.item()) == (5, 0)
    if nccl_suspendable:
        regions["nccl"].release()
        assert not memory.nccl_resident
        regions["nccl"].resume()
        assert memory.nccl_resident


@pytest.mark.parametrize("enabled", [True, False])
def test_host_transfer_lane_metadata_survives_sleep_and_later_growth(
    memory, buffers, monkeypatch, enabled
):
    from tokenspeed.runtime.cache.transfer import lanes

    class Workspace:
        """CPU-backed stand-in for device allocations at the kernel boundary."""

        def __init__(self):
            self.bindings = None
            self.rows = None
            self.capacity = 0

        def load_block_transfers(self, transfers, *, geometry):
            return len(transfers), ()

        def prepare_backend(self, *args, **kwargs):
            if self.bindings is None:
                self.bindings = buffers.allocate(17)
            return SimpleNamespace(uses_device_tables=True)

        def commit_block_transfers(self, count, device, *, non_blocking):
            if count > self.capacity:
                self.rows = buffers.allocate(count)
                self.capacity = count

    class Event:
        def record(self, stream):
            pass

        def query(self):
            return True

    monkeypatch.setattr(lanes, "HostTransferWorkspace", Workspace)
    monkeypatch.setattr(
        lanes,
        "device_module",
        SimpleNamespace(stream=lambda stream: nullcontext(), Event=Event),
    )
    saver = adapter.TorchMemorySaverAdapter.create(enable=enabled, device="cuda")
    lane = lanes.HostTransferLane(saver)
    for count in (1, 257):
        assert (
            lane._stage(
                [(0, 1, 1)] * count,
                device_buffers=(SimpleNamespace(device="cuda"),),
                host_buffer=object(),
                geometry=object(),
                stream=object(),
                backend="auto",
            )
            == count
        )
        tensors = (lane.workspace.bindings, lane.workspace.rows)
        pointers = [tensor.data_ptr() for tensor in tensors]
        expected = [tensor.clone() for tensor in tensors]
        for tensor in tensors:
            allocation = next(row for row in buffers.allocations if row[1] is tensor)
            assert allocation[0] == ("weights" if enabled else None)
            assert allocation[2] is enabled
        buffers.pause(tag="weights")
        if enabled:
            assert all(tensor.item() == 0 for tensor in tensors)
        buffers.resume(tag="weights")
        assert [tensor.data_ptr() for tensor in tensors] == pointers
        for tensor, reference in zip(tensors, expected):
            torch.testing.assert_close(tensor, reference, rtol=0, atol=0)


def _ordinary_cuda_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _check_managed_metadata_on_cuda():
    """Check managed allocations, retained views and zero ordinary bytes on CUDA."""
    from tokenspeed.runtime.execution.forward_step import prepare_capture_metadata
    from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
        build_managed_cache_metadata,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
        CacheFieldSpec,
        pack,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    layout = pack(
        (
            (
                group,
                (CacheFieldSpec("layer.0.kv", "layer.0.kv", (8, 1, 32), "bfloat16"),),
            ),
        ),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={group.group_id: 1},
        alignment=256,
        max_padding_fraction=0.25,
    )
    arena = CacheArena(
        layout.bind(2), "cuda", cache_group_specs=(group,), enable_memory_saver=True
    )
    table = arena._zero_field_tables[group.group_id][1]
    address = table.data_ptr()
    expected = table.cpu()
    segments = [
        segment
        for segment in torch.cuda.memory_snapshot()
        if segment["address"] <= address < segment["address"] + segment["total_size"]
    ]
    assert len(segments) == 1
    assert tuple(segments[0]["segment_pool_id"]) != (0, 0)

    class ModelMetadata:
        """Replace model-specific metadata; its CUDA allocations stay native."""

        def __init__(self):
            self.tensor = None

        def init_forward_metadata_capture_cuda_graph(self, batch_size, *args, **kwargs):
            self.tensor = torch.full(
                (batch_size,), batch_size, dtype=torch.int32, device="cuda"
            )

    saver = arena.memory_saver_adapter
    target, draft = ModelMetadata(), ModelMetadata()
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.moe.source_rows import MoESourceRows
    from tokenspeed.runtime.utils.env import global_server_args_dict

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(global_server_args_dict, "enable_memory_saver", True)
        rows = MoESourceRows(
            Mapping(rank=0, world_size=1), device="cuda", max_rows_per_rank=8
        )
    rows.publish((5,))
    counts = rows.source_token_counts
    retained = [(table, address, expected), (counts, counts.data_ptr(), counts.cpu())]
    # Keep views across growth and transitions between direct uploads and
    # expansion of windows with reclaimed prefixes.
    for count, host_tables, first_col in (
        (1, False, 0),
        (257, True, 0),
        (3, False, 7),
        (3, False, 0),
    ):
        columns = first_col + 2
        arrays = np.ones((count, 2), dtype=np.int32)
        spans = np.tile(np.array([first_col, columns], dtype=np.int32), (count, 1))
        forward_op = SimpleNamespace(
            block_table_windows=lambda arrays=arrays, columns=columns: {
                group.group_id: (arrays, columns)
            },
            block_table_spans=lambda spans=spans: {group.group_id: spans},
        )
        metadata = build_managed_cache_metadata(
            forward_op,
            memory_saver_adapter=saver,
            device="cuda",
            contract=arena.runtime_contract,
            num_requests=count,
            validate_page_ids=True,
            host_tables=host_tables,
            compact_group_ids=frozenset(),
        )
        packed = dict(metadata.tables(active_forward_op=forward_op))
        with saver.named_region("executor_inputs"):
            indices = torch.arange(count, dtype=torch.int32, device="cuda")
            lengths = torch.ones(count, dtype=torch.int32, device="cuda")
        prepare_capture_metadata(
            target,
            draft,
            memory_saver_adapter=saver,
            batch_size=count,
            req_pool_indices=indices,
            seq_lens=lengths,
            block_tables=packed,
            num_tokens=count,
            cuda_graph_variant="default",
        )
        # Keep old views alive as backends do between forwards and captures.
        retained.extend(
            (tensor, tensor.data_ptr(), tensor.cpu())
            for tensor in (
                packed[group.group_id],
                target.tensor,
                draft.tensor,
                indices,
                lengths,
            )
        )
        _check_weights_release_and_resume(saver, retained)

    # Compact decode block-table updates keep persistent tables and dirty spans
    # in attention_state with zero ordinary CUDA allocator occupancy on sleep.
    from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
        update_windowed_page_table,
    )

    with saver.named_region("attention_state"):
        windowed_dest = torch.zeros((4, 64), dtype=torch.int32, device="cuda")
        windowed_spans = torch.zeros((4, 2), dtype=torch.int32, device="cuda")
    dest_ptr = windowed_dest.data_ptr()
    spans_ptr = windowed_spans.data_ptr()
    for step_idx, (count, first_col) in enumerate(((2, 10), (4, 40), (2, 0))):
        page_id = (step_idx % 2) + 1
        win_np = np.full((count, 2), page_id, dtype=np.int32)
        spans_np = np.tile(
            np.array([first_col, first_col + 2], dtype=np.int32), (count, 1)
        )
        compact_op = SimpleNamespace(
            block_table_windows=lambda w=win_np, c=first_col + 2: {
                group.group_id: (w, c)
            },
            block_table_spans=lambda s=spans_np: {group.group_id: s},
        )
        compact_meta = build_managed_cache_metadata(
            compact_op,
            memory_saver_adapter=saver,
            device="cuda",
            contract=arena.runtime_contract,
            num_requests=count,
            validate_page_ids=True,
            host_tables=False,
            compact_group_ids=frozenset({group.group_id}),
        )
        cw = compact_meta.tables(active_forward_op=compact_op).compact_windows[
            group.group_id
        ]
        update_windowed_page_table(
            cw.windows,
            cw.first_cols,
            windowed_dest[:count],
            windowed_spans[:count],
            count,
        )
        torch.cuda.synchronize()
        step_retained = list(retained) + [
            (windowed_dest, dest_ptr, windowed_dest.cpu()),
            (windowed_spans, spans_ptr, windowed_spans.cpu()),
        ]
        _check_weights_release_and_resume(saver, step_retained)
    assert (windowed_dest[:2, 10:12] == 0).all()
    assert (windowed_dest[:2, 40:42] == 0).all()
    assert (windowed_dest[:2, :2] == 1).all()

    from tokenspeed_kernel.ops.attention.kda import (
        build_kda_prefill_plan,
        kda_paged_prefill,
        refresh_kda_prefill_plan,
    )
    from tokenspeed_kernel.ops.attention.kda.cute_dsl import cutedsl_kda_supported

    if cutedsl_kda_supported():
        # Exercise lazy compilation, both CuTe routes and handoffs, including
        # growth, with two layers sharing a retained plan as captured
        # prefill graphs hold it.
        for tokens, heads, sequences in (
            (32, 12, 1),
            (257, 96, 1),
            (384, 96, 3),
            (128, 12, 1),
        ):
            host_bounds = torch.arange(sequences + 1, dtype=torch.int64) * (
                tokens // sequences
            )
            with saver.named_region("runtime_states"):
                packed = torch.full(
                    (1, tokens, 3, heads, 128), 0.1, device="cuda", dtype=torch.bfloat16
                )
                gate = torch.zeros(
                    (1, tokens, heads, 128), device="cuda", dtype=torch.bfloat16
                )
                beta = torch.zeros(
                    (1, tokens, heads), device="cuda", dtype=torch.bfloat16
                )
                decay = torch.zeros(heads, device="cuda")
                bias = torch.zeros(heads, 128, device="cuda")
                state = torch.zeros(sequences, heads, 128, 128, device="cuda")
                bounds = host_bounds.to("cuda")
            with saver.named_region("attention_state"):
                plan = build_kda_prefill_plan(bounds, heads=heads, layers=2)

            def forward():
                refresh_kda_prefill_plan(bounds, plan)
                results = [
                    kda_paged_prefill(
                        *packed.unbind(2),
                        gate,
                        beta,
                        decay,
                        bias,
                        initial_state=state,
                        cu_seqlens=bounds,
                        cu_seqlens_cpu=host_bounds,
                        capacity=None,
                        plan=plan,
                        plan_layer=layer,
                        lower_bound=-5.0,
                        solution="cutedsl_kda",
                        recurrent_layout="v_major",
                    )
                    for layer in range(2)
                ]
                return [(r.out.cpu(), r.final_state.cpu()) for r in results]

            expected = forward()
            pointers = [packed.data_ptr(), plan.flags.data_ptr()]
            for _ in range(2):
                torch.cuda.synchronize()
                saver.pause(tag="weights")
                torch.cuda.empty_cache()
                ordinary_bytes = sum(
                    segment["total_size"]
                    for segment in torch.cuda.memory_snapshot()
                    if segment["device"] == torch.cuda.current_device()
                    and tuple(segment["segment_pool_id"]) == (0, 0)
                )
                assert ordinary_bytes == 0, ordinary_bytes
                saver.resume(tag="weights")
                assert [packed.data_ptr(), plan.flags.data_ptr()] == pointers
                for (out, final), (ref_out, ref_final) in zip(forward(), expected):
                    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
                    torch.testing.assert_close(final, ref_final, rtol=0, atol=0)


def _check_weights_release_and_resume(saver, snapshots):
    for _ in range(3):
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary_bytes = _ordinary_cuda_bytes()
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume(tag="weights")
        for tensor, pointer, reference in snapshots:
            assert tensor.data_ptr() == pointer
            torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


@torch.inference_mode()
def _check_fused_nvfp4_routing_on_cuda():
    from tokenspeed_kernel.thirdparty.cute_dsl.fused_nvfp4_routing import (
        fused_nvfp4_routing,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import allocate_routing_slot

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    stream = torch.cuda.Stream()
    with saver.named_region("executor_inputs"):
        x = torch.randn(320, 2560, device="cuda", dtype=torch.bfloat16)
        logits = torch.randn(320, 512, device="cuda", dtype=torch.bfloat16)
        scale = torch.tensor([32.0], device="cuda")
    inputs = [
        (tensor, tensor.data_ptr(), tensor.cpu()) for tensor in (x, logits, scale)
    ]

    def route(rows):
        # Eager buffers are temporary. Under capture they belong to the graph
        # allocator, whose discarded pages the first replay must fully refill.
        packed = x.new_empty((rows, 1280), dtype=torch.uint8)
        scales = x.new_empty((rows, 160), dtype=torch.uint8)
        ids = x.new_empty((rows, 10), dtype=torch.int32)
        weights = logits.new_empty((rows, 10))
        slot = allocate_routing_slot(ids, weights, num_experts=512, tile_n=32)
        fused_nvfp4_routing(
            logits[:rows],
            x[:rows],
            scale,
            packed=packed,
            scales=scales,
            ids=ids,
            weights=weights,
            routing=slot,
            enable_pdl=True,
        )
        # Compare defined data only. All expanded-map entries are live; the
        # unused tail of each physical tile or CTA allocation is unspecified.
        return (
            packed,
            scales,
            ids,
            weights,
            slot.expanded_idx_to_permuted_idx,
            slot.num_tokens_per_expert,
            slot.total_num_padded_tokens,
        )

    stream.wait_stream(torch.cuda.current_stream())
    graphs = []
    with torch.cuda.stream(stream):
        for rows in (128, 320):
            expected = [t.cpu() for t in route(rows)]
            assert expected[2].min() >= 0 and expected[2].max() < 512
            assert expected[4].unique().numel() == rows * 10
            graph = torch.cuda.CUDAGraph()
            with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
                outputs = route(rows)
            graphs.append((graph, outputs, [t.data_ptr() for t in outputs], expected))
            torch.cuda.synchronize()
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
            saver.resume()
            for tensor, pointer, reference in inputs:
                assert tensor.data_ptr() == pointer
                torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
            for replay, actual, pointers, reference in graphs:
                replay.replay()
                assert [t.data_ptr() for t in actual] == pointers
                for tensor, want in zip(actual, reference):
                    torch.testing.assert_close(tensor.cpu(), want, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires SM107 cluster routing and CUDA VMM",
)
def test_fused_nvfp4_routing_survives_repeated_memory_release():
    _run_with_cuda_memory_saver(_check_fused_nvfp4_routing_on_cuda, timeout=300)


def _check_v41_prefill_graph_inputs_on_cuda():
    from test.runtime import test_deepseek_v41_cache as cache
    from test.runtime.test_deepseek_v41_model import _ctx

    from tokenspeed_kernel.ops.attention import dsv41

    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
        DeepseekV41AttentionBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import (
        DeepseekV41Config,
    )

    recipe = cache._recipe("cuda")
    pool = cache._pool(recipe, "cuda", enable_memory_saver=True)
    saver = pool.arena.memory_saver_adapter
    config = recipe.attn_config
    with saver.named_region("attention_state"):
        backend = DeepseekV41AttentionBackend(
            config, config.component(DeepseekV41Config)
        )
        backend.set_cache_pool(pool)
        tables = cache._tables("cuda")
    pool.swa(0).zero_()
    for rows, prefix in ((4, 2), (64, 32)):
        with saver.named_region("attention_state"):
            meta = cache._extend(
                backend, tables, [rows], [prefix], [0], [rows + prefix]
            )
        ctx = _ctx(backend, rows, ForwardMode.EXTEND)
        capture = BreakableCapture(memory_saver_adapter=saver)
        with active_forward(ctx), capture:
            backend.prepare_prefill_stage(ctx, rows, decoder=True)
            current = backend.prefill_stage.swa_current
            current.fill_(rows)
        current.fill_(-1)
        backend.prepare_prefill_stage(ctx, 64, decoder=False)
        stage = backend.prefill_stage
        assert stage.prefix.shape[0] == prefix
        stage.prefix.fill_(rows)
        plan = backend._swa_query_plan(
            meta.positions, meta.request_indices, ctx.forward_mode, query_shard=None
        )
        layout = backend._prefill_layout(plan, -1, ctx.forward_mode)
        tensors = (
            stage.rows,
            stage.pairs.active,
            stage.prefix,
            stage.descriptor,
            plan.prefix_slots,
            layout.batches[0].swa_indices,
            current,
        )
        _check_weights_release_and_resume(
            saver, [(t, t.data_ptr(), t.cpu()) for t in tensors]
        )
        torch.testing.assert_close(stage.positions[:rows], meta.positions)
        dsv41.snapshot_swa_prefix(pool.swa(0), stage.descriptor, backend.swa_format)
        assert torch.count_nonzero(stage.prefix) == 0
        with active_forward(ctx):
            capture.replay()
        assert torch.all(current == rows)

    # The 64-row graph still owns its workspace when the smaller graph captures.
    with saver.named_region("attention_state"):
        cache._extend(backend, tables, [4], [0], [0], [4])
    ctx = _ctx(backend, 4, ForwardMode.EXTEND)
    smaller = BreakableCapture(pool=capture.pool, memory_saver_adapter=saver)
    with active_forward(ctx):
        with smaller:
            backend.prepare_prefill_stage(ctx, 4, decoder=True)
            small = backend.prefill_stage.swa_current
            small.fill_(4)
        smaller.replay()
    assert small.data_ptr() == current.data_ptr()
    assert torch.all(current[:4] == 4) and torch.all(current[4:] == 64)


def _run_with_cuda_memory_saver(check, *, timeout=90):
    memory_saver = pytest.importorskip("torch_memory_saver")
    # Preload hooks must be installed before CUDA initializes in the child.
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"from test.runtime.test_torch_memory_saver_adapter import "
                f"{check.__name__}; {check.__name__}()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=timeout,
        )


@torch.inference_mode()
def _check_native_tp_shared_tail_on_cuda():
    from tokenspeed_kernel.ops.activation.triton import add3
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection
    from tokenspeed_kernel.ops.layernorm import rmsnorm

    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("executor_inputs"):
        weight = torch.randn(7168, 3584, device="cuda", dtype=torch.bfloat16) * 0.01
        latent = torch.randn(59, 3584, device="cuda", dtype=torch.bfloat16)
        norm_weight = torch.ones(3584, device="cuda", dtype=torch.bfloat16)
        prefix = torch.randn(59, 7168, device="cuda", dtype=torch.bfloat16)
        shared = torch.randn_like(prefix)
    inputs = [
        (value, value.data_ptr(), value.cpu())
        for value in (weight, latent, norm_weight, prefix, shared)
    ]
    main, aux = torch.cuda.Stream(), torch.cuda.Stream()
    fork = StreamFork(aux)

    def tail(rows, *, overlap):
        with fork.scope(enable=True, overlap=overlap):
            with fork.branch_after_main():
                # A one-device stand-in for RS's fresh output allocation.
                reduced = shared[:rows].clone()
            normalized = rmsnorm(latent[:rows], norm_weight, 1e-6)
            projected = kimi3_latent_projection(normalized, weight)
        return add3(prefix[:rows], projected, reduced)

    main.wait_stream(torch.cuda.current_stream())

    def capture_and_check():
        with torch.cuda.stream(main):
            for rows in (57, 59):
                expected = tail(rows, overlap=False).cpu()
                graph = torch.cuda.CUDAGraph()
                with saver.cuda_graph(graph, pool=None, stream=main, tag="cuda_graph"):
                    output = tail(rows, overlap=True)
                graph.replay()
                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                torch.cuda.synchronize()
                graph.reset()

    for _ in range(3):
        capture_and_check()
        # DeviceHandle retires graphs before releasing native TP communication.
        torch._C._cuda_clearCublasWorkspaces()
        saver.pause()
        torch.cuda.empty_cache()
        ordinary_bytes = _ordinary_cuda_bytes()
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume()
        for value, pointer, reference in inputs:
            assert value.data_ptr() == pointer
            torch.testing.assert_close(value.cpu(), reference, rtol=0, atol=0)
    capture_and_check()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA VMM",
)
def test_native_tp_shared_tail_survives_repeated_memory_release():
    _run_with_cuda_memory_saver(_check_native_tp_shared_tail_on_cuda, timeout=180)


@torch.inference_mode()
def _check_mxfp8_routed_experts(weights_region, released_weights):
    from test.runtime.layers.test_moe_mxfp8_experts_amd import (
        EXPERTS,
        HIDDEN,
        TOP_K,
        _checkpoint,
        _layer,
        _load_experts,
    )

    from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype

    tensors, _ = _checkpoint(torch.Generator().manual_seed(56))
    with (
        weights_region,
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = _layer(tp_rank=0, tp_size=1, ep_rank=0, ep_size=1)
        _load_experts(layer, tensors, ep_rank=0, ep_size=1)
    assert layer.plan["apply_kernel_name"] == "gluon_mxfp8_precomputed_moe_apply"

    pointers = [tensor.data_ptr() for tensor in layer.parameters()]
    generator = torch.Generator().manual_seed(57)
    x = torch.randn((1025, HIDDEN), generator=generator).bfloat16()
    ids = torch.rand((1025, EXPERTS), generator=generator).topk(TOP_K, dim=1).indices
    weights = torch.rand((1025, TOP_K), generator=generator)

    def run(rows):
        return (
            layer(
                hidden_states=x[:rows].cuda(),
                topk_output=StandardTopKOutput(
                    weights[:rows].cuda(),
                    ids[:rows].to(device="cuda", dtype=torch.int32),
                    None,
                ),
                num_global_tokens=rows,
                max_num_tokens_per_gpu=rows,
                routing_staged=False,
            )
            .view(torch.int16)
            .cpu()
        )

    expected = {}
    for rows in (1023, 1024, 1025):
        expected[rows] = run(rows)
        torch.cuda.synchronize()
        with released_weights():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary_bytes = _ordinary_cuda_bytes()
            assert ordinary_bytes == 0, ordinary_bytes
        assert [tensor.data_ptr() for tensor in layer.parameters()] == pointers
        for active_rows, partial in expected.items():
            assert run(active_rows).equal(partial)


def _check_mxfp8_routed_experts_on_gfx950():
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")

    @contextmanager
    def released_weights():
        saver.pause(tag="weights")
        try:
            yield
        finally:
            saver.resume(tag="weights")

    _check_mxfp8_routed_experts(
        saver.region(tag="weights", enable_cpu_backup=True), released_weights
    )


def test_mxfp8_routed_experts_release_and_resume_on_gfx950():
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("The MXFP8 apply requires gfx950")
    try:
        _run_with_cuda_memory_saver(_check_mxfp8_routed_experts_on_gfx950, timeout=300)
    except RuntimeError as error:
        if "torch_memory_saver: could not detect CUDA runtime" not in str(error):
            raise
        # Known limitation: the torch_memory_saver preload hooks detect only the
        # CUDA runtime. The private-pool test below checks placement on gfx950.
        pytest.skip("requires ROCm torch_memory_saver hooks; the preload requires CUDA")


def _check_mxfp8_routed_experts_placement_on_gfx950():
    pool = torch.cuda.MemPool()
    _check_mxfp8_routed_experts(torch.cuda.use_mem_pool(pool), nullcontext)


def test_mxfp8_routed_experts_leave_no_ordinary_segments_on_gfx950():
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("The MXFP8 apply requires gfx950")
    # Private pools test allocation placement without the native unmap hooks.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from test.runtime.test_torch_memory_saver_adapter import "
            "_check_mxfp8_routed_experts_placement_on_gfx950; "
            "_check_mxfp8_routed_experts_placement_on_gfx950()",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=300,
    )


def _check_retained_gdn_on_cuda(backend="triton"):
    from test.runtime.test_gdn_deferred_state import case, conv, fold, refresh, run

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    reference = case(False, enable_memory_saver=True)
    retained = case(
        False,
        history_capacity=9,
        gdn_verify_backend=backend,
        enable_memory_saver=True,
        preallocate_workspace=False,
    )
    with saver.named_region("attention_state"):
        slots = torch.tensor([1, 8], device="cuda", dtype=torch.int32)
        frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
        stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
        accepted = torch.tensor([2, 1], device="cuda", dtype=torch.int32)

    # The first eager metadata refresh allocates the retained workspace.
    for _ in range(3):
        for _ in range(2):
            refresh(reference, [1, 8])
            refresh(retained, [1, 8], execution_slots=[2, 1])
            expected = run(reference, slots, frontier, stopped, accepted).cpu()
            actual = run(retained, slots, frontier, stopped, accepted).cpu()
            torch.testing.assert_close(actual, expected, atol=8e-4, rtol=2e-2)
            frontier.index_add_(0, slots.long(), accepted)
        # Both slots still own accepted history for the next verify. At least
        # two records per slot and the whole seeded convolution ring are live.
        history = retained.backend._retained_history
        tensors = (
            *(
                (
                    history.state if history.state is not None else retained.state[5:7],
                    history.keys,
                    history.updates,
                    history.gates,
                    history.output,
                    history.bases,
                )
                if backend.startswith("flashinfer")
                else (history.records[:, 1:3, :2],)
            ),
            history.ring[:, 1:3],
            history.slot_state[1:3],
            history.decode_slots,
            *retained.backend._verify_base_cache.values(),
            *retained.backend._verify_grid_cache.values(),
        )
        # Unused record and output lanes may contain arbitrary floating-point bits.
        # Preserve their bit patterns across unmap/remap, including NaNs.
        tensors = [tensor.view(torch.uint8) for tensor in tensors]
        _check_weights_release_and_resume(
            saver, [(tensor, tensor.data_ptr(), tensor.cpu()) for tensor in tensors]
        )

    fold(retained, (5, 2), (6, 1))
    torch.testing.assert_close(
        retained.state[5:7], reference.state[5:7], atol=1e-3, rtol=2e-2
    )
    torch.testing.assert_close(
        conv(retained)[5:7], conv(reference)[5:7], atol=0, rtol=0
    )

    # The subprocess owns these pools. Some Torch builds abort during
    # interpreter shutdown when they destroy preload-backed MemPools.
    os._exit(0)


def test_retained_gdn_workspace_survives_weights_release():
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or not current_platform().is_hopper_plus:
        pytest.skip("requires NVIDIA SM90+ with CUDA VMM memory-saver hooks")
    pytest.importorskip("cutlass")
    _run_with_cuda_memory_saver(_check_retained_gdn_on_cuda, timeout=300)


def _check_fi_gdn_on_cuda():
    _check_retained_gdn_on_cuda("flashinfer")


def test_flashinfer_retained_gdn_survives_weights_release():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires NVIDIA SM107")
    _run_with_cuda_memory_saver(_check_fi_gdn_on_cuda, timeout=300)


def _check_compact_qsa_pages_on_cuda():
    """Restore a target and draft page from the same compact FlatKV arena."""
    from test.runtime.test_flat_kv_cache import _qwen4_exp_recipe

    from tokenspeed.runtime.layers.attention.kv_cache.factory import create_cache_arena
    from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
        qsa_compressed_field,
    )

    target_only = os.environ["TOKENSPEED_QWEN4_EXP_QSA_TARGET_FP8_INDEX"] == "1"
    recipe = _qwen4_exp_recipe(
        flat=True,
        device="cuda",
        kv_dtype=torch.bfloat16,
        state_layers=7,
        draft_num_kv_heads=1,
    )
    arena = create_cache_arena(
        recipe.setup().spec,
        device="cuda",
        enable_memory_saver=True,
        backup_device_kv=True,
    )
    pages = [arena.field(qsa_compressed_field(layer))[0] for layer in (7, 9)]
    assert pages[0].dtype == torch.float8_e4m3fn
    assert pages[1].dtype == (torch.bfloat16 if target_only else torch.float8_e4m3fn)
    addresses = [page.data_ptr() for page in pages]
    saver = arena.memory_saver_adapter

    def check_selection(page):
        from tokenspeed_kernel.ops.attention.qsa import qwen4_exp_qsa_block_topk
        from tokenspeed_kernel.platform import current_platform

        if not current_platform().is_blackwell:
            return
        # Exercise lazy CuTe compilation and the temporary FP8 Q storage.
        ids = qwen4_exp_qsa_block_topk(
            torch.ones((8, 4, 128), device="cuda", dtype=torch.bfloat16),
            page.view(64, 1, 128),
            torch.zeros((1, 12), device="cuda", dtype=torch.int32),
            torch.zeros(8, device="cuda", dtype=torch.int32),
            torch.full((8,), 641, device="cuda", dtype=torch.int32),
            page_size=64,
            block_topk=512,
            queries_per_request=8,
            enable_pdl=False,
            solution="cute_dsl",
            override=None,
            path="stream",
            max_partial_bytes=0,
            max_logits_bytes=0,
        )
        assert ((ids >= 0) & (ids < 641)).all()
        assert (ids.sort(dim=1).values.diff(dim=1) > 0).all()

    for value in (1.25, -2.5, 3.0):
        pages[0].copy_(torch.full(pages[0].shape, value))
        pages[1].copy_(torch.full(pages[1].shape, -value))
        check_selection(pages[0])
        expected = [page.view(torch.uint8).cpu() for page in pages]
        torch.cuda.synchronize()
        saver.pause(tag="kv_cache")
        saver.pause(tag="weights")
        try:
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
        finally:
            saver.resume(tag="weights")
            saver.resume(tag="kv_cache")
        assert [page.data_ptr() for page in pages] == addresses
        check_selection(pages[1])
        for page, data in zip(pages, expected, strict=True):
            torch.testing.assert_close(page.view(torch.uint8).cpu(), data)
    torch.cuda.synchronize()
    os._exit(0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.parametrize("target_only", [False, True])
def test_compact_qsa_pages_survive_repeated_release(monkeypatch, target_only):
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_FP8_INDEX", str(int(not target_only)))
    monkeypatch.setenv(
        "TOKENSPEED_QWEN4_EXP_QSA_TARGET_FP8_INDEX", str(int(target_only))
    )
    _run_with_cuda_memory_saver(_check_compact_qsa_pages_on_cuda)


def _check_paged_gdn_on_cuda():
    _check_retained_gdn_on_cuda("flashinfer_paged")


def test_flashinfer_paged_retained_gdn_survives_weights_release():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires NVIDIA SM107")
    _run_with_cuda_memory_saver(_check_paged_gdn_on_cuda, timeout=300)


def _check_qwen_flat_kv_on_cuda():
    """Check restored KV contents and addresses through repeated releases.

    Run in the memory-saver subprocess and check that ordinary CUDA allocator
    occupancy reaches zero on each release. After the final CUDA sync, use
    ``os._exit`` to avoid tearing down preload-backed memory pools.
    """
    from tempfile import TemporaryDirectory
    from test.runtime.test_qwen_flat_kv import build_qwen_cache, qwen_gdn_config

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    with TemporaryDirectory() as model_dir:
        build = build_qwen_cache(
            model_dir,
            qwen_gdn_config(full_attention_interval=4),
            device="cuda",
            kv_dtype="mxfp8",
            speculative_algorithm=None,
            enable_memory_saver=True,
        )
    pool = build.token_to_kv_pool
    router = build.attn_backend.full_attn_backend
    saver = pool.arena.memory_saver_adapter
    layer = PagedAttention(
        4, 128, 128**-0.5, 1, layer_id=3, rotary_emb=None, qk_norm=None
    )
    group_id = pool.history_group_by_layer()[layer.layer_id]
    with saver.named_region("attention_state"):
        router.init_cuda_graph_state(1)
        lengths = torch.tensor([1], dtype=torch.int32, device="cuda")
        requests = torch.tensor([0], dtype=torch.int32, device="cuda")
        block_tables = {group_id: torch.tensor([[2]], dtype=torch.int32, device="cuda")}
        k = torch.full((1, 1, 128), 2, dtype=torch.bfloat16, device="cuda")
        v = -k
        page_size = router.group_view(group_id, 1).kernel_page_size
        scratch = tuple(
            torch.empty((page_size, 1, 128), dtype=k.dtype, device=k.device)
            for _ in range(2)
        )

    arena_views = (
        *pool.get_kv_buffer(layer.layer_id),
        *pool.get_kv_scale_buffer(layer.layer_id),
        *pool.get_state_buffers(0),
    )
    addresses = tuple(tensor.data_ptr() for tensor in arena_views)

    def store_and_read():
        router.refresh_decode_metadata(
            1,
            1,
            requests,
            lengths,
            forward_mode=ForwardMode.DECODE,
            block_tables=block_tables,
        )
        group = router.group_view(group_id, 1)
        pool.set_kv_buffer(layer, router.decode_window_locations(), k, v)
        k_pages, v_pages, read_table = pool.dequant_kv_view(
            layer.layer_id,
            group.page_table[:, :1],
            lengths,
            1,
            -1,
            page_size,
            scratch=scratch,
        )
        torch.testing.assert_close(k_pages[read_table.item(), :1], k, atol=0, rtol=0)
        torch.testing.assert_close(v_pages[read_table.item(), :1], v, atol=0, rtol=0)
        return group.page_table

    for _ in range(3):
        page_table = store_and_read()
        expected = page_table.cpu()
        table_address = page_table.data_ptr()
        torch.cuda.synchronize()
        saver.pause(tag="kv_cache")
        saver.pause(tag="weights")
        try:
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
        finally:
            saver.resume(tag="weights")
            saver.resume(tag="kv_cache")
        assert page_table.data_ptr() == table_address
        torch.testing.assert_close(page_table.cpu(), expected, atol=0, rtol=0)
        assert tuple(tensor.data_ptr() for tensor in arena_views) == addresses
    store_and_read()
    torch.cuda.synchronize()
    os._exit(0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_qwen_flat_kv_survives_repeated_release():
    _run_with_cuda_memory_saver(_check_qwen_flat_kv_on_cuda)


@torch.inference_mode()
def _check_ple_device_lookup_on_cuda():
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.ple_lookup import PLELookup

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    source = torch.arange(256).view(64, 4).float().to(torch.float8_e4m3fn)
    with saver.region(tag="weights", enable_cpu_backup=True), torch.device("cuda"):
        lookup = PLELookup(
            Mapping(rank=0, world_size=1),
            vocab_size=64,
            ngram_heads=2,
            head_dim=4,
            storage_dtype=source.dtype,
            output_dtype=torch.bfloat16,
            offload=False,
            table_layout="global_sharded",
            enable_hot_cache=False,
            prefix="",
        )
        lookup.load_shard(source, 0, 1, prescanned=False)
    lookup.load_scale(torch.tensor(0.25))
    with saver.named_region("executor_inputs"):
        ids = torch.arange(48, device="cuda").view(-1, 2)

    def run(tokens):
        layout = lookup.make_layout(None, tokens)
        return lookup.finish(lookup.start(ids[:tokens], layout))

    run(1)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
        output = run(1)

    weight = lookup.ngram_embedding.weight.view(torch.uint8)
    for tokens in (1, 24, 3):
        ids.add_(1)
        expected = (source.float()[ids.cpu()] * 0.25).bfloat16().flatten(-2)
        torch.testing.assert_close(run(tokens).cpu(), expected[:tokens], rtol=0, atol=0)
        snapshots = [(t, t.data_ptr(), t.cpu()) for t in (weight, ids)]
        _assert_sleep_cycle_zero_ordinary_bytes(saver, snapshots)
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected[:1], rtol=0, atol=0)
        torch.testing.assert_close(run(tokens).cpu(), expected[:tokens], rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_ple_device_lookup_survives_repeated_release():
    _run_with_cuda_memory_saver(_check_ple_device_lookup_on_cuda)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_managed_metadata_survives_sleep_and_growth_with_zero_ordinary_bytes():
    _run_with_cuda_memory_saver(_check_managed_metadata_on_cuda)


def _check_eplb_storage_on_cuda():
    from test.runtime.moe.test_expert_location_updater import (
        _moves,
        _placement,
        _single_layer_updater,
    )

    from tokenspeed_kernel.ops.moe import EplbDispatch
    from tokenspeed_kernel.ops.moe._deep_gemm.mega_moe_stage import (
        stage_mxfp4_mega_moe_inputs,
    )

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    banks = []
    with saver.named_region("runtime_states"):
        hidden = torch.zeros((2, 128), device="cuda", dtype=torch.bfloat16)
        logical = torch.zeros((2, 1), device="cuda", dtype=torch.int32)
        scores = torch.ones_like(logical, dtype=torch.float32)
        ids = torch.empty_like(logical, dtype=torch.int64)
        outputs = (
            torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
            torch.empty_like(logical),
            ids,
            torch.empty_like(scores),
        )
        for n in (6, 3):
            slots = torch.tensor([*range(n), 0], device="cuda")
            p = _placement(slots[None, :], 0, (0,), local_rows=True, windowed=True)
            p.reserve_load_rows(2)
            p.load_rows.mark_local(2, 1)
            p.load_rows.recording_enabled.fill_(True)
            weights = slots.to(torch.uint8)[:, None]
            dispatch = EplbDispatch(
                p.logical_to_all_physical_map[0],
                p.logical_to_all_physical_map_num_valid[0],
                p.physical_load[0],
                p.load_rows.recording_enabled,
            )
            banks.append(
                (
                    p,
                    _single_layer_updater(p, [weights]),
                    weights,
                    (dispatch, p.load_rows.rows(2)),
                )
            )
        addresses = [
            (p.rank_dispatch_map().data_ptr(), w.data_ptr()) for p, _, w, _ in banks
        ]

    for _ in range(2):
        for p, updater, _, _ in banks:
            old = p.physical_to_logical_map_cpu
            new = old.flip((1,))
            p.physical_load[0, 1] += 5
            updater.apply([0], new, _moves(old, new, p))
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert _ordinary_cuda_bytes() == 0
        saver.resume(tag="weights")
        for (p, _, weights, routing), pointers in zip(banks, addresses, strict=True):
            row = p.physical_to_logical_map_cpu[0]
            assert (p.rank_dispatch_map().data_ptr(), weights.data_ptr()) == pointers
            assert torch.equal(weights.flatten().cpu(), row)
            stage_mxfp4_mega_moe_inputs(
                hidden, scores, logical, *outputs, None, None, None, routing
            )
            assert weights[ids].count_nonzero().item() == 0
            snap = p.snapshot_load()
            expected = torch.zeros(p.num_logical_experts, dtype=torch.int64)
            expected[row[-2]] = 5  # Slot 1 before the reversal.
            expected[0] += 1  # Only the first replay row was live.
            assert snap.physical_count[0, 1] >= 5
            assert torch.equal(snap.logical_count[0], expected)


def _check_prefill_count_weights_on_cuda():
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.deepinfer import DeepInferSamplingBackend
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    config = SamplingBackendConfig(
        max_bs=2,
        max_req_pool_size=3,
        vocab_size=512,
        device="cuda",
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        enable_packed_verify=False,
    )
    params = [SamplingParams(seed=3), SamplingParams(seed=4)]
    for backend_type in (
        DeepInferSamplingBackend,
        SonicSamplingBackend,
    ):
        with saver.named_region("runtime_states"):
            backend = backend_type(config)
        weights = backend._sample_count_weights
        address = weights.data_ptr()
        for lengths in ([4, 8], [8, 4]):
            backend.set_prefill_chunks([0, 0], lengths, [8, 8])
            backend.prepare_step([10, 11], [1, 3], params)
            torch.cuda.synchronize()
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
            saver.resume(tag="weights")
            assert weights.data_ptr() == address
            assert weights.tolist() == [int(n == 8) for n in lengths]


@torch.inference_mode()
def _check_requested_token_id_logprobs_on_cuda():
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.types import ForwardLogprobs, InputLogprobPlan
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    vocab, rows, width = 4096, 6, 8
    # Dyadic operands: the fp32 logits are exact on either device.
    weight_cpu = (torch.arange(vocab * width).reshape(vocab, width) % 31 - 15) / 16
    hidden_cpu = (torch.arange(rows * width).reshape(rows, width) % 13 - 6) / 8
    with saver.region(tag="weights", enable_cpu_backup=True):
        weight = weight_cpu.to("cuda")
    address = weight.data_ptr()
    expected = torch.log_softmax(hidden_cpu @ weight_cpu.T, dim=-1)
    processor = LogitsProcessor(
        config=SimpleNamespace(model_type="test", vocab_size=vocab),
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )
    # Just enough of an executor to stage the plan as a forward does.
    executor = object.__new__(ModelExecutor)
    executor.device = "cuda"
    executor.runtime_states = SimpleNamespace(vocab_size=vocab)
    executor.config = SimpleNamespace(input_logprob_chunk_tokens=4)
    with saver.named_region("runtime_states"):
        executor.input_buffers = SimpleNamespace(
            shifted_prefill_ids_buf=torch.arange(rows, dtype=torch.int32, device="cuda")
        )
        executor.nan_guard = NanGuard(max_bs=1, device="cuda")

    def forward(lists):
        plan = InputLogprobPlan(
            row_starts=(0,),
            counts=(rows,),
            position_starts=(0,),
            token_id_counts=tuple(len(ids) for ids in lists),
            token_ids=np.array(sum(lists, []), dtype="<i4").tobytes(),
        )
        out = processor(
            input_ids=None,
            hidden_states=hidden_cpu.cuda(),
            lm_head=SimpleNamespace(weight=weight),
            logits_metadata=LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                query_shard=None,
                gather_ids=torch.tensor([rows - 1], device="cuda"),
                input_logprob_rows=executor._input_logprob_rows(plan, 1, rows, None),
            ),
        )
        return ForwardLogprobs.of(out).to_host().input_token_ids_logprobs

    # A few ids at every row, then every id at every other row.
    sparse = [[row, 7] for row in range(rows)]
    dense = [list(range(vocab)) if row % 2 else [] for row in range(rows)]
    for _ in range(2):
        for lists in (sparse, dense):
            values = forward(lists)
            torch.cuda.synchronize()
            # DeviceHandle.empty_cache releases the eager GEMM's workspace.
            torch._C._cuda_clearCublasWorkspaces()
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
            saver.resume(tag="weights")
            assert weight.data_ptr() == address
            torch.testing.assert_close(
                values, torch.cat([expected[r, ids] for r, ids in enumerate(lists)])
            )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_requested_token_id_logprobs_leave_nothing_after_release():
    _run_with_cuda_memory_saver(_check_requested_token_id_logprobs_on_cuda)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA VMM",
)
def test_two_eplb_banks_survive_repeated_memory_release():
    _run_with_cuda_memory_saver(_check_eplb_storage_on_cuda)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_v41_prefill_graph_inputs_survive_sleep_and_growth():
    _run_with_cuda_memory_saver(_check_v41_prefill_graph_inputs_on_cuda, timeout=180)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_prefill_count_weights_survive_release_and_resume():
    _run_with_cuda_memory_saver(_check_prefill_count_weights_on_cuda)


@torch.inference_mode()
def _check_k31_qkv_gate_indexer_on_cuda():
    from test.runtime.test_kimi_k31 import _indexer_attention

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.region(tag="weights", enable_cpu_backup=True):
        attention = _indexer_attention(index_topk=2048)
        attention.prepare_indexer_projections()
        packed = attention.qkv_gate_indexer_weight
        for part in attention.input_projection_parts():
            part.normal_()
        attention.prepare_indexer_projections()
    expected = torch.cat([p.cpu() for p in attention.input_projection_parts()])
    _check_weights_release_and_resume(saver, [(packed, packed.data_ptr(), expected)])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_k31_qkv_gate_indexer_survives_reload_and_memory_release():
    _run_with_cuda_memory_saver(_check_k31_qkv_gate_indexer_on_cuda)


@torch.inference_mode()
def _check_packed_mhc_weights_on_cuda():
    from test.runtime.test_deepseek_v41_model import (
        _capture_mhc_step,
        _packed_mhc_layer_case,
    )

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.region(tag="weights", enable_cpu_backup=True):
        layer, forward = _packed_mhc_layer_case(16, None, ForwardMode.DECODE, True)
        layer.prepare_decode_mhc_weights()
    graph, output = _capture_mhc_step(forward, saver)
    assert {"hc_attn_packed_weight", "hc_ffn_packed_weight"}.isdisjoint(
        layer.state_dict()
    )
    expected = output.cpu()
    # Each captured join must read its own buffer, including after reload and sleep.
    for weight in (layer.hc_attn_packed_weight, layer.hc_ffn_packed_weight):
        weight.zero_()
        graph.replay()
        assert not torch.equal(output.cpu(), expected)
        layer.prepare_decode_mhc_weights()
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert _ordinary_cuda_bytes() == 0
        saver.resume(tag="weights")
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def test_packed_mhc_weights_survive_repeated_memory_release():
    from test.runtime.test_deepseek_v41_model import _require_packed_mhc

    _require_packed_mhc()
    _run_with_cuda_memory_saver(_check_packed_mhc_weights_on_cuda, timeout=180)


@torch.inference_mode()
def _check_shifted_mhc_weights_on_cuda():
    from tokenspeed.runtime.models import deepseek_v41

    def prepare_terms(weight):
        # Stand-in for the gfx950 kernel: same shape and dtype, any platform.
        high = weight.bfloat16()
        return torch.stack([high, (weight - high.float()).bfloat16()])

    deepseek_v41.prepare_mhc_shifted_weight = prepare_terms
    DeepseekV41DecoderLayer = deepseek_v41.DeepseekV41DecoderLayer
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.region(tag="weights", enable_cpu_backup=True):
        layer = SimpleNamespace(
            ffn_norm=SimpleNamespace(weight=torch.empty(1, dtype=torch.bfloat16)),
            hc_attn_fn=torch.randn(24, 4 * 5120, device="cuda") * 0.01,
            hc_ffn_fn=torch.randn(24, 4 * 5120, device="cuda") * 0.01,
            hc_attn_shifted_weight=None,
            hc_ffn_shifted_weight=None,
        )
        DeepseekV41DecoderLayer.prepare_shifted_mhc_weights(layer)
    assert layer.hc_attn_shifted_weight is not None
    assert layer.hc_ffn_shifted_weight is not None
    buffers = (layer.hc_attn_shifted_weight, layer.hc_ffn_shifted_weight)
    snapshots = [(b, b.data_ptr(), b.cpu()) for b in buffers]
    for _ in range(2):
        # A weight update refreshes the buffers in place.
        DeepseekV41DecoderLayer.prepare_shifted_mhc_weights(layer)
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert _ordinary_cuda_bytes() == 0
        saver.resume(tag="weights")
        for tensor, pointer, reference in snapshots:
            assert tensor.data_ptr() == pointer
            torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


def test_shifted_mhc_weights_survive_repeated_memory_release():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires CUDA; torch_memory_saver does not detect ROCm")
    _run_with_cuda_memory_saver(_check_shifted_mhc_weights_on_cuda, timeout=180)


@torch.inference_mode()
def _check_dsv41_fused_joint_q_and_compressor_on_cuda():
    from test.runtime.test_deepseek_v41_fused_decode import (
        _index_source_attention,
        _load_decode_projections,
        _load_indexer_q_projection,
    )

    from tokenspeed_kernel.platform import pdl_enabled

    previous_pdl = pdl_enabled()
    pdl_enabled(True)
    try:
        saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
        with saver.region(tag="weights", enable_cpu_backup=True):
            attn = _index_source_attention(seed=4810)
            _load_decode_projections(attn, seed=4811)
            _load_indexer_q_projection(attn, seed=4812, scale_exp=123)
            attn.prepare_fused_decode()
            attn.prepare_joint_compressor()
        assert attn.wq_b.weight.data_ptr() == attn.fused_q_weight.data_ptr()
        assert attn.wo_a.weight.data_ptr() == attn.fused_wo_a_weight.data_ptr()
        index_rows = attn.fused_joint_q_weight[attn.wq_b.weight.shape[0] :]
        assert attn.indexer.wq_b.weight.data_ptr() == index_rows.data_ptr()
        buffers = (
            attn.wq_b.weight,
            attn.wo_a.weight,
            attn.indexer.wq_b.weight,
            attn.fused_joint_q_weight,
            attn.fused_joint_q_scales,
            attn.fused_q_weight,
            attn.fused_wo_a_weight,
            attn.joint_compressor_weight,
        )
        assert all(b is not None for b in buffers)
        assert attn.fused_q_weight.data_ptr() == attn.fused_joint_q_weight.data_ptr()
        assert {
            "fused_joint_q_weight",
            "fused_joint_q_scales",
            "joint_compressor_weight",
        }.isdisjoint(attn.state_dict())
        snapshots = [(b, b.data_ptr(), b.cpu().clone()) for b in buffers]
        for _ in range(2):
            attn.prepare_fused_decode()
            attn.prepare_joint_compressor()
            torch.cuda.synchronize()
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
            saver.resume(tag="weights")
            for tensor, pointer, reference in snapshots:
                assert tensor.data_ptr() == pointer
                if tensor.dtype == torch.float8_e4m3fn:
                    torch.testing.assert_close(
                        tensor.cpu().view(torch.uint8),
                        reference.view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
                else:
                    torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
    finally:
        pdl_enabled(previous_pdl)


def test_dsv41_fused_joint_q_and_compressor_survive_repeated_memory_release():
    """Verify V4.1 fused joint Q and joint compressor survive weights sleep."""
    from tokenspeed_kernel.ops.attention.dsv41.flash_mla import (
        is_flash_mla_fused_decode_available,
    )
    from tokenspeed_kernel.platform import current_platform

    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or not current_platform().is_blackwell
        or not is_flash_mla_fused_decode_available()
    ):
        pytest.skip("requires Blackwell CUDA with fused FlashMLA and memory saver")
    _run_with_cuda_memory_saver(
        _check_dsv41_fused_joint_q_and_compressor_on_cuda, timeout=180
    )


@torch.inference_mode()
def _check_gdn_prefill_state_pages_on_cuda():
    from tokenspeed_kernel.ops.attention.gdn import (
        GdnStateCheckpoints,
        gdn_chunk_prefill,
        warmup_gdn_prefill_checkpoints,
    )
    from tokenspeed_kernel.ops.attention.gdn.triton import prepare_prefill_state_inputs

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    rubin = torch.cuda.get_device_capability() == (10, 7)
    heads, dim = 2, 128
    # On Rubin 4224 tokens fit the indexed copy budget for up to two rows
    # and split into three equal sequences aligned to 64-token checkpoints.
    tokens = 4224 if rubin else 192
    if rubin:
        warmup_gdn_prefill_checkpoints(
            torch.bfloat16,
            device="cuda",
            max_tokens=tokens,
            head_dim=dim,
            value_head_dim=dim,
            num_q_heads=heads,
            num_v_heads=heads,
            qk_l2norm=True,
            num_householder=1,
            decay_lower_bound=None,
        )
    with saver.region(tag="kv_cache"):
        conv = torch.zeros(4, 3 * heads * dim, 3, device="cuda", dtype=torch.bfloat16)
        states = torch.zeros(4, heads, dim, dim, device="cuda", dtype=torch.bfloat16)
    with saver.named_region("executor_inputs"):
        q = torch.full(
            (1, tokens, heads, dim), 0.125, device="cuda", dtype=torch.bfloat16
        )
        gate = torch.full((1, tokens, heads), -0.1, device="cuda")
        beta = torch.full_like(gate, 0.5)

    stream = torch.cuda.Stream()
    for live_rows, rows in ((1, 1), (3, 3), (1, 2 if rubin else 3)):
        with saver.named_region("attention_state"):
            source = torch.full((rows,), -1, dtype=torch.int32, device="cuda")
            source[:live_rows].zero_()
            destination = torch.arange(1, rows + 1, dtype=torch.int32, device="cuda")
            destination[live_rows:].fill_(-1)
            offsets = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
            offsets.clamp_max_(live_rows).mul_(tokens // live_rows)

        def scan(dtype):
            initial, _ = prepare_prefill_state_inputs(
                conv, states, source, destination, dtype=dtype
            )
            checkpoints = None
            if dtype is not None:
                checkpoints = GdnStateCheckpoints(
                    64,
                    initial.new_empty((tokens // 64, heads, dim, dim)),
                    offsets // 64,
                )
            return gdn_chunk_prefill(
                q,
                q,
                q,
                gate,
                beta,
                scale=dim**-0.5,
                initial_state=initial,
                cu_seqlens=offsets,
                qk_l2norm=True,
                output_final_state=True,
                output_h=False,
                state_checkpoints=checkpoints,
                solution="flashinfer" if dtype is not None else None,
                num_householder=1,
                decay_lower_bound=None,
            )

        def run_scans():
            paged = scan(None)
            if not rubin:
                return paged.out, states
            dense = scan(torch.float32)
            return paged.out, states, dense.out, dense.final_state

        expected = tuple(t.cpu() for t in run_scans())
        graph = torch.cuda.CUDAGraph()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            outputs = run_scans()
        tensors = (source, destination, offsets)
        references = [(tensor.data_ptr(), tensor.cpu()) for tensor in tensors]
        for _ in range(2):
            torch.cuda.synchronize()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            for tensor, (address, reference) in zip(tensors, references, strict=True):
                assert tensor.data_ptr() == address
                torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
            graph.replay()
            torch.testing.assert_close(
                tuple(t.cpu() for t in outputs), expected, rtol=0, atol=0
            )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_gdn_prefill_state_pages_survive_sleep_with_zero_ordinary_bytes():
    from tokenspeed_kernel.ops.attention.gdn import (
        gdn_chunk_prefill_supports_state_pages,
    )

    if not gdn_chunk_prefill_supports_state_pages(
        torch.bfloat16,
        state_dtype=torch.bfloat16,
        head_dim=128,
        value_head_dim=128,
        num_q_heads=2,
        num_v_heads=2,
        qk_l2norm=True,
        state_checkpoints=False,
        num_householder=1,
        decay_lower_bound=None,
    ):
        pytest.skip("requires a GDN prefill scan with indexed state")
    _run_with_cuda_memory_saver(_check_gdn_prefill_state_pages_on_cuda)


def _check_gdp_prefill_chunk_plans_on_cuda():
    from tokenspeed_kernel.ops.attention.gdn import gdn_chunk_prefill

    from tokenspeed.runtime.layers.attention.backends.state.mamba import (
        MambaAttnBackend,
    )

    # What DeviceHandle.release_weights calls (test_device_handle covers that
    # call); this backend holds no cache pool.
    backend = MambaAttnBackend.__new__(MambaAttnBackend)
    backend._init_pool_binding()
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    heads, key_dim, value_dim, n = 2, 128, 64, 3
    with saver.named_region("executor_inputs"):
        q = torch.full(
            (1, 96, heads, key_dim), 0.125, device="cuda", dtype=torch.bfloat16
        )
        k = torch.full(
            (1, 96, heads, n, key_dim), 0.0625, device="cuda", dtype=torch.bfloat16
        )
        v = torch.full(
            (1, 96, heads, n, value_dim), 0.25, device="cuda", dtype=torch.bfloat16
        )
        gate = torch.full((1, 96, heads), -0.1, device="cuda")
        beta = torch.full((1, 96, heads, n), 0.5, device="cuda")
    with saver.named_region("attention_state"):
        offsets = torch.tensor([0, 40, 96], dtype=torch.int32, device="cuda")
        state = torch.zeros(2, heads, value_dim, key_dim, device="cuda")

    def forward():
        # Two GDP layers over the same offsets share one chunk plan.
        return [
            gdn_chunk_prefill(
                q,
                k,
                v,
                gate,
                beta,
                scale=key_dim**-0.5,
                initial_state=state,
                cu_seqlens=offsets,
                qk_l2norm=True,
                output_final_state=False,
                num_householder=n,
                decay_lower_bound=None,
            ).out.cpu()
            for _ in range(2)
        ]

    expected = forward()
    torch.testing.assert_close(expected[1], expected[0], rtol=0, atol=0)
    address = offsets.data_ptr()
    for _ in range(2):
        torch.cuda.synchronize()
        backend.release_forward_caches()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary_bytes = _ordinary_cuda_bytes()
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume(tag="weights")
        assert offsets.data_ptr() == address
        for actual, reference in zip(forward(), expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_gdp_prefill_chunk_plans_leave_zero_ordinary_bytes_after_release():
    _run_with_cuda_memory_saver(_check_gdp_prefill_chunk_plans_on_cuda)


def _check_gated_residual_workspace_on_cuda():
    rows = (
        (1, 33, 192, 576) if torch.cuda.get_device_capability() == (10, 7) else (1, 33)
    )
    _check_gated_residual_workspace(2048, 256, rows)


def _check_wide_gated_residual_workspace_on_cuda():
    _check_gated_residual_workspace(2560, 320, (289, 352, 447))


@torch.inference_mode()
def _check_gated_residual_workspace(h, r, row_counts):
    from tokenspeed_kernel.numerics.torch.residual import torch_hyperconnection_mix
    from tokenspeed_kernel.ops.residual import select_gated_residual_mix_kernel

    from tokenspeed.runtime.layers.hyperconnection import (
        GatedResidualSimple,
        HyperConnectionConfig,
        register_workspace_region,
    )

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(saver)
    g = 4
    with saver.region(tag="weights", enable_cpu_backup=True), torch.device("cuda"):
        mixer = GatedResidualSimple(
            HyperConnectionConfig(hc_count=g, hidden_size=h, hc_lowrank=r)
        ).to(dtype=torch.bfloat16)
        mixer.process_weights_after_loading(mixer)
    with saver.named_region("executor_inputs"):
        normalized = torch.randn(
            max(row_counts), g * h, device="cuda", dtype=torch.bfloat16
        )
    down, up = mixer.mix_inject_proj.weight, mixer.input_mix_weight_up.weight
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = []

    for rows in row_counts:
        inputs = normalized[:rows]
        with torch.cuda.stream(stream):
            selected, _ = select_gated_residual_mix_kernel(
                inputs,
                down,
                up,
                g,
                h,
                r,
                weights_independent=True,
                override=None,
                solution=None,
            )
            assert selected.name == "cute_fused_hyperconnection_mix"
            mixer.mix(inputs, normalized=inputs)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            mixed, (_, _, inject) = mixer.mix(inputs, normalized=inputs)
        graphs.append(graph)
        tensors = (inputs, down, up, mixed, inject)
        addresses = tuple(tensor.data_ptr() for tensor in tensors)
        for _ in range(2):
            torch.cuda.synchronize()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            ordinary_bytes = _ordinary_cuda_bytes()
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            assert tuple(tensor.data_ptr() for tensor in tensors) == addresses

            inputs.mul_(-0.5)
            graph.replay()
            torch.cuda.synchronize()
            expected = torch_hyperconnection_mix(
                inputs.cpu(), down.cpu(), up.cpu(), g, h, r, r + g, 1.0, True
            )
            for actual, reference in zip((mixed, inject), expected, strict=True):
                torch.testing.assert_close(
                    actual.cpu().double(), reference, atol=0.004, rtol=0.01
                )


def test_gated_residual_workspace_survives_sleep_and_lazy_allocation():
    from tokenspeed_kernel.ops.residual.cute_fused import supports_fused_hc

    if not torch.cuda.is_available() or not supports_fused_hc(torch.device("cuda")):
        pytest.skip("requires supported Blackwell and CuTe DSL")
    _run_with_cuda_memory_saver(_check_gated_residual_workspace_on_cuda)


def test_wide_gated_residual_graph_workspaces_survive_sleep():
    from tokenspeed_kernel.ops.residual.cute_fused import supports_fused_hc

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires SM107")
    if not supports_fused_hc(torch.device("cuda")):
        pytest.skip("requires CuTe DSL and sufficient resident clusters")
    _run_with_cuda_memory_saver(
        _check_wide_gated_residual_workspace_on_cuda, timeout=180
    )


@torch.inference_mode()
def _check_fp4_qsa_workspace_on_cuda(*, inline_scales: bool, kernel_name: str):
    from test.runtime.test_fp4_kv_pool import HEAD_DIM, HEADS, PAGE, _make_pool

    from tokenspeed_kernel.ops.attention.prologue import gqa_prologue
    from tokenspeed_kernel.ops.attention.qsa import (
        QSASparseMetadata,
        qsa_sparse_attention,
        select_qsa_sparse_attention_kernel,
    )
    from tokenspeed_kernel.ops.attention.qsa.triton import qwen4_exp_qsa_selected_slots
    from tokenspeed_kernel.workspace import capture_session

    from tokenspeed.runtime.configs.model_config import AttentionArch
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.eagle import AcceptedPrefixPublisher
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.qsa.metadata import QSALayout, QSASelection
    from tokenspeed.runtime.layers.attention.registry import create_paged_router
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    pool = _make_pool(inline_scales=inline_scales, enable_memory_saver=True)
    saver = pool.arena.memory_saver_adapter
    component = MHAConfig(
        backend_name="qsa",
        num_attention_heads=24,
        num_kv_heads=HEADS,
        head_dim=HEAD_DIM,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.float4_e2m1fn_x2,
        kv_cache_quant_method="none",
        kernel_page_size=PAGE,
        context_len=PAGE,
        max_bs=257,
        max_resident_requests=257,
        is_draft=True,
        components=(component,),
    )
    router = create_paged_router(config, AttentionArch.MHA, backend_name="qsa")
    router.set_cache_pool(pool)
    backend = router.leaves["full_attention"]
    layer = PagedAttention(
        num_heads=24,
        num_kv_heads=HEADS,
        head_dim=HEAD_DIM,
        scaling=1 / 16,
        layer_id=1,
        rotary_emb=None,
        qk_norm=None,
    )
    device = torch.device("cuda", torch.cuda.current_device())
    atom_page = pool.atom_pages_per_block(
        "full_attention", PAGE, write_slot_dtype=torch.int32
    )
    page_start = atom_page * PAGE
    for page_id in (atom_page, 2 * atom_page):
        page = torch.randn((PAGE, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        page_slots = torch.arange(
            page_id * PAGE, (page_id + 1) * PAGE, dtype=torch.int32, device=device
        )
        pool.set_kv_buffer(layer, page_slots, page, page)
        if page_id == atom_page:
            first_row = page[0].flatten().cpu()
        del page, page_slots
    k, v = pool.get_kv_buffer(layer.layer_id)
    k_sf, v_sf = pool.get_kv_scale_buffer(layer.layer_id)
    graphs = []
    retained = [(cache, cache.data_ptr(), cache.cpu()) for cache in (k, v)]
    unity_gates = []
    previous_capacity = 0
    stream = torch.cuda.Stream()
    use_prims = kernel_name == "flashinfer_prims_qsa_sparse_attention"
    for rows in (1, 257):
        with saver.named_region("executor_inputs"):
            q = torch.randn((rows, 24, HEAD_DIM), dtype=torch.bfloat16, device=device)
            projected_kv = q.new_zeros((rows, HEADS * HEAD_DIM))
            projected_kv[0].copy_(first_row)
            write_slots = torch.tensor([page_start], dtype=torch.int32, device=device)
            request_ids = torch.arange(rows, dtype=torch.int32, device=device)
            page_table = ((1 + request_ids % 2) * atom_page).view(rows, 1)
            # Draft step zero attends one accepted row per request, with
            # different causal tails and cache pages in the larger batch.
            verify_width = 3
            verify_positions = torch.arange(
                PAGE - verify_width, PAGE, dtype=torch.int64, device=device
            ).repeat(rows)
            verify_requests = request_ids.repeat_interleave(verify_width)
            complete_blocks = ((verify_positions + 1) // 4).to(torch.int32)
            block_ids = torch.arange(512, dtype=torch.int32, device=device)
            blocks = torch.where(
                block_ids[None, :] < complete_blocks[:, None], block_ids[None, :], -1
            )
            verify_slots = qwen4_exp_qsa_selected_slots(
                blocks,
                complete_blocks,
                verify_positions,
                verify_requests,
                page_table,
                PAGE,
                4,
                512 * 4,
                enable_pdl=False,
            )
            accepted_columns = (request_ids + 1) % verify_width
            gather_ids = (request_ids * verify_width + accepted_columns).to(torch.int64)
            positions = (PAGE - verify_width + accepted_columns).to(torch.int64)
            seq_lens = (positions + 1).to(torch.int32)
            slots = verify_slots.index_select(0, gather_ids)
            selection = QSASelection(verify_slots, blocks, 4)
            layout = QSALayout(
                seq_lens=seq_lens,
                logical_positions=verify_positions,
                request_indices=verify_requests,
                qsa_locs=write_slots,
                recent_locs=write_slots,
                complete_blocks=complete_blocks,
                queries_per_request=verify_width,
                qsa_page_table=page_table,
                full_page_table=page_table,
                full_kernel_page_size=PAGE,
                reset_draft_tags=None,
            )
            ctx = ForwardContext(
                attn_backend=router,
                token_to_kv_pool=pool,
                bs=rows,
                num_extends=0,
                input_num_tokens=rows * verify_width,
                forward_mode=ForwardMode.DECODE,
                output_layout=ForwardOutputLayout(0, 0, rows, 1),
                gather_ids=gather_ids,
                draft_narrowing=AcceptedPrefixPublisher(router, seq_lens),
            )
            metadata = QSASparseMetadata(
                torch.where(
                    block_ids[None, :] < (seq_lens[:, None] // 4),
                    block_ids[None, :],
                    -1,
                ),
                page_table,
                request_ids,
                positions,
                tuple(range(rows + 1)),
                PAGE,
                4,
                backend._qsa_workspace,
                seq_lens=seq_lens,
            )
        kwargs = dict(
            max_seqlen_q=1,
            k_scale=k_sf,
            v_scale=v_sf,
            sparse_metadata=metadata,
            override=None,
            solution=None,
        )
        kernel = select_qsa_sparse_attention_kernel(q, k, v, slots, **kwargs)
        assert kernel.name == kernel_name
        write_target = pool.kv_write_target(layer.layer_id, write_slots, None)

        def forward():
            router.sparse_topk.qsa_selection = selection
            router.sparse_topk.qsa_metadata = layout
            prepared = gqa_prologue(
                q,
                projected_kv,
                projected_kv,
                norm=None,
                rotary=None,
                cache=write_target,
                query_dtype=q.dtype,
                return_kv=False,
                solution="triton",
                override=None,
            )
            output = backend.forward_decode(
                prepared.q,
                None,
                None,
                layer,
                write_slots,
                pool,
                rows,
                topk_indices=slots,
                ctx=ctx,
            ).view_as(q)
            router.sparse_topk.clear_qsa()
            return output

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = qsa_sparse_attention(
                q,
                k,
                v,
                slots,
                scale=layer.scaling,
                metadata_capacity_rows=None,
                **kwargs,
            )
            expected = expected.cpu()
            torch.testing.assert_close(forward().cpu(), expected, atol=0, rtol=0)
        runner = metadata.workspace.runners[device] if use_prims else None
        if runner is not None:
            assert runner._workspace.numel() > previous_capacity
            previous_capacity = runner._workspace.numel()
        graph = torch.cuda.CUDAGraph()
        with capture_session(graph), saver.cuda_graph(
            graph, pool=None, stream=stream, tag="cuda_graph"
        ):
            captured = forward()
        graphs.append((graph, captured, expected))
        tensors = [
            q,
            projected_kv,
            write_slots,
            slots,
            blocks,
            page_table,
            verify_requests,
            verify_positions,
            gather_ids,
        ]
        if runner is not None:
            plan = next(
                plan
                for plan in runner._captured_plans.values()
                if plan.qo_indptr.numel() == rows + 1
            )
            tensors.extend((plan.qo_indptr, runner._workspace))
        else:
            gate = metadata.workspace.unity_gates[device]
            assert gate.numel() > previous_capacity
            previous_capacity = gate.numel()
            unity_gates.append((weakref.ref(gate), gate.data_ptr()))
            del gate
            # Clearing after growth leaves both allocations owned by the graphs.
            if len(unity_gates) == 2:
                metadata.workspace.clear()
        retained.extend((tensor, tensor.data_ptr(), tensor.cpu()) for tensor in tensors)

        for _ in range(2):
            torch.cuda.synchronize()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            for tensor, address, contents in retained:
                assert tensor.data_ptr() == address
                torch.testing.assert_close(tensor.cpu(), contents, atol=0, rtol=0)
            for gate_ref, address in unity_gates:
                gate = gate_ref()
                assert gate is not None and gate.data_ptr() == address
                torch.testing.assert_close(
                    gate.cpu(),
                    torch.full_like(gate, 64.0, device="cpu"),
                    atol=0,
                    rtol=0,
                )
                del gate
            for recorded, output, reference in graphs:
                recorded.replay()
                torch.testing.assert_close(output.cpu(), reference, atol=0, rtol=0)


def _check_separate_fp4_prims_qsa_workspace_on_cuda():
    _check_fp4_qsa_workspace_on_cuda(
        inline_scales=False, kernel_name="flashinfer_prims_qsa_sparse_attention"
    )


def _check_inline_fp4_prims_qsa_workspace_on_cuda():
    _check_fp4_qsa_workspace_on_cuda(
        inline_scales=True, kernel_name="flashinfer_prims_qsa_sparse_attention"
    )


@pytest.mark.parametrize(
    "check",
    [
        _check_separate_fp4_prims_qsa_workspace_on_cuda,
        _check_inline_fp4_prims_qsa_workspace_on_cuda,
    ],
    ids=["separate", "inline"],
)
def test_fp4_prims_qsa_workspace_survives_sleep_and_growth(check):
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    if not torch.cuda.is_available() or current_platform().arch_version not in (
        ArchVersion(10, 0),
        ArchVersion(10, 3),
    ):
        pytest.skip("requires SM100 or SM103 with CUDA VMM memory-saver hooks")
    _run_with_cuda_memory_saver(check, timeout=300)


def _check_flashinfer_qsa_on_cuda():
    _check_fp4_qsa_workspace_on_cuda(
        inline_scales=True, kernel_name="flashinfer_sparse_qsa_sparse_attention"
    )


def test_flashinfer_fp4_qsa_survives_sleep_and_growth():
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    if not torch.cuda.is_available() or current_platform().arch_version != ArchVersion(
        9, 0
    ):
        pytest.skip("requires SM90 with CUDA VMM memory-saver hooks")
    flashinfer_sparse = pytest.importorskip("flashinfer.sparse")
    if not hasattr(flashinfer_sparse, "qsa_sparse_paged_attention"):
        pytest.skip("flashinfer.sparse.qsa_sparse_paged_attention unavailable")
    _run_with_cuda_memory_saver(_check_flashinfer_qsa_on_cuda, timeout=300)


@torch.inference_mode()
def _check_bf16_prims_qsa_workspace_on_cuda():
    from test.runtime.cache_pool_test_utils import make_qsa_pool_for_layers

    from tokenspeed_kernel.numerics.torch.attention.qsa import (
        torch_qsa_selected_attention,
    )
    from tokenspeed_kernel.ops.attention.qsa.triton import qwen4_exp_qsa_selected_slots
    from tokenspeed_kernel.workspace import capture_session

    from tokenspeed.runtime.configs.model_config import AttentionArch
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.eagle import AcceptedPrefixPublisher
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.qsa.metadata import QSALayout, QSASelection
    from tokenspeed.runtime.layers.attention.registry import create_paged_router
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    page_size, head_dim, q_heads = 256, 256, 12
    pool = make_qsa_pool_for_layers(
        device="cuda",
        layer_ids=(0,),
        field_layer_offset=0,
        num_layers=1,
        num_lcm_blocks=3,
        kv_head_dim=head_dim,
        enable_memory_saver=True,
    )
    saver = pool.arena.memory_saver_adapter
    component = MHAConfig(
        backend_name="qsa",
        num_attention_heads=q_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kernel_page_size=page_size,
        context_len=page_size,
        max_bs=257,
        max_resident_requests=257,
        is_draft=True,
        components=(component,),
    )
    router = create_paged_router(config, AttentionArch.MHA, backend_name="qsa")
    router.set_cache_pool(pool)
    backend = router.leaves["full_attention"]
    layer = PagedAttention(
        num_heads=q_heads,
        num_kv_heads=1,
        head_dim=head_dim,
        scaling=head_dim**-0.5,
        layer_id=0,
        rotary_emb=None,
        qk_norm=None,
    )
    torch.manual_seed(42)
    k, v = pool.get_kv_buffer(0)
    k[page_size:].normal_()
    v[page_size:].normal_()
    graphs = []
    retained = []
    previous_capacity = 0
    stream = torch.cuda.Stream()
    for rows in (1, 257):
        with saver.named_region("executor_inputs"):
            q = torch.randn(rows, q_heads, head_dim, device="cuda", dtype=k.dtype)
            requests = torch.arange(rows, device=q.device, dtype=torch.int32)
            page_table = (1 + requests % 2).view(rows, 1)
            verify_width, block_size, block_topk = 3, 4, 64
            first = page_size - verify_width
            positions = torch.arange(first, page_size, device=q.device).repeat(rows)
            verify_requests = requests.repeat_interleave(verify_width)
            complete = ((positions + 1) // block_size).to(torch.int32)
            block_ids = torch.arange(block_topk, device=q.device, dtype=torch.int32)
            blocks = torch.where(block_ids < complete[:, None], block_ids, -1)
            verify_slots = qwen4_exp_qsa_selected_slots(
                blocks,
                complete,
                positions,
                verify_requests,
                page_table,
                page_size,
                block_size,
                block_topk * block_size,
                enable_pdl=False,
            )
            accepted = (requests + 1) % verify_width
            gather_ids = (requests * verify_width + accepted).long()
            accepted_positions = (first + accepted).long()
            seq_lens = (accepted_positions + 1).to(torch.int32)
            slots = verify_slots.index_select(0, gather_ids)
            write_slots = requests[:1]
            selection = QSASelection(verify_slots, blocks, block_size)
            layout = QSALayout(
                seq_lens=seq_lens,
                logical_positions=positions,
                request_indices=verify_requests,
                qsa_locs=write_slots,
                recent_locs=write_slots,
                complete_blocks=complete,
                queries_per_request=verify_width,
                qsa_page_table=page_table,
                full_page_table=page_table,
                full_kernel_page_size=page_size,
                reset_draft_tags=None,
            )
            ctx = ForwardContext(
                attn_backend=router,
                token_to_kv_pool=pool,
                bs=rows,
                num_extends=0,
                input_num_tokens=rows * verify_width,
                forward_mode=ForwardMode.DECODE,
                output_layout=ForwardOutputLayout(0, 0, rows, 1),
                gather_ids=gather_ids,
                draft_narrowing=AcceptedPrefixPublisher(router, seq_lens),
            )

        def forward():
            router.sparse_topk.qsa_selection = selection
            router.sparse_topk.qsa_metadata = layout
            return backend.forward_decode(
                q,
                None,
                None,
                layer,
                write_slots,
                pool,
                rows,
                topk_indices=slots,
                ctx=ctx,
            ).view_as(q)

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            before = forward().cpu()
            # A real plan proves that draft step zero selected PrimTS.
            runner = backend._qsa_workspace.runners[q.device]
            # Keep the first gather live so the second eager forward uses
            # different addresses while hitting the same plan geometry.
            previous_rows = router.sparse_topk.qsa_draft_rows
            router.sparse_topk.clear_qsa()
            gather_ids.copy_(requests * verify_width + (accepted + 1) % verify_width)
            seq_lens.copy_(positions.index_select(0, gather_ids) + 1)
            slots.copy_(verify_slots.index_select(0, gather_ids))
            expected = forward().cpu()
            reference = torch_qsa_selected_attention(
                q[:1].cpu(),
                k.cpu(),
                v.cpu(),
                slots[:1].cpu(),
                layer.scaling,
                1.0,
                1.0,
            )
            router.sparse_topk.clear_qsa()
            del previous_rows
        assert not torch.equal(before, expected)
        torch.testing.assert_close(expected[:1], reference, atol=4e-3, rtol=1e-2)
        assert runner._workspace.numel() > previous_capacity
        previous_capacity = runner._workspace.numel()
        graph = torch.cuda.CUDAGraph()
        with capture_session(graph), saver.cuda_graph(
            graph, pool=None, stream=stream, tag="cuda_graph"
        ):
            captured = forward()
            router.sparse_topk.clear_qsa()
        graphs.append((graph, captured, expected))
        plan = next(
            plan
            for plan in runner._captured_plans.values()
            if plan.qo_indptr.numel() == rows + 1
        )
        retained.extend(
            (
                q,
                slots,
                blocks,
                page_table,
                gather_ids,
                verify_requests,
                positions,
                plan.qo_indptr,
                runner._workspace,
            )
        )
        for _ in range(2):
            torch.cuda.synchronize()
            snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            for tensor, address, contents in snapshots:
                assert tensor.data_ptr() == address
                torch.testing.assert_close(tensor.cpu(), contents, atol=0, rtol=0)
            for recorded, output, reference in graphs:
                recorded.replay()
                torch.testing.assert_close(output.cpu(), reference, atol=0, rtol=0)


def test_bf16_prims_draft_workspace_survives_sleep_and_growth():
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    if not torch.cuda.is_available() or current_platform().arch_version not in (
        ArchVersion(10, 0),
        ArchVersion(10, 3),
    ):
        pytest.skip("requires SM100 or SM103 with CUDA VMM memory-saver hooks")
    _run_with_cuda_memory_saver(_check_bf16_prims_qsa_workspace_on_cuda, timeout=300)


def _check_megamoe_buffers_on_cuda():
    import gc
    import tempfile

    import torch.distributed as dist
    from tokenspeed_kernel.thirdparty.flashinfer import kimi_mega_moe

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.moe import utils as moe_utils
    from tokenspeed.runtime.layers.moe.expert import MoELayer
    from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.utils.env import global_server_args_dict

    torch.cuda.set_device(0)
    moe_utils.MOE_BACKEND = moe_utils.MoeBackend.MEGA_MOE
    moe_utils.ALL2ALL_BACKEND = moe_utils.All2AllBackend.NONE
    global_server_args_dict.update(
        enable_memory_saver=True,
        mapping=Mapping(rank=0, world_size=1),
    )
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group(
            "nccl",
            init_method=f"file://{tmp}/group",
            rank=0,
            world_size=1,
            device_id=torch.device("cuda", 0),
        )
        process_group_manager.init_process_group((0,))
        with torch.device("cuda"), saver.region(tag="weights", enable_cpu_backup=True):
            experts = MoELayer(
                top_k=16,
                num_experts=896,
                hidden_size=3584,
                intermediate_size=3072,
                quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
                layer_index=0,
                activation="situ",
                activation_situ_beta=4.0,
                activation_situ_linear_beta=25.0,
                routing_mode="precomputed_topk",
                internal_activation_dtype_override="fp8",
                input_dtype=torch.bfloat16,
            )
            with torch.no_grad():
                experts.w13_weight.fill_(0x11)
                experts.w2_weight.fill_(0x11)
                experts.w13_weight_scale.fill_(124)
                experts.w2_weight_scale.fill_(124)
            experts.process_weights_after_loading(experts)

        for rows in (128, 256, 128):
            with saver.named_region("runtime_states"):
                x = torch.full((rows, 3584), 0.01, device="cuda", dtype=torch.bfloat16)
            buffers = experts.input_buffers(rows, rows)
            ids, scores = buffers[2:]
            ids.copy_(torch.arange(16, device="cuda", dtype=torch.int32).expand_as(ids))
            scores.fill_(1 / 16)
            routing = StandardTopKOutput(scores, ids, None)
            expected = experts(x, routing, rows, rows, routing_staged=False).cpu()
            assert torch.isfinite(expected).all() and expected.abs().sum() > 0
            pointers = tuple(t.data_ptr() for t in (x, *buffers))
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
                prepared = experts.prepare_mega_moe_inputs(x, ids, scores, rows)
                output = experts(
                    x,
                    routing,
                    rows,
                    rows,
                    routing_prepared=prepared,
                    routing_staged=False,
                )
            graph.replay()
            torch.cuda.synchronize()
            for _ in range(2):
                saver.pause(tag="weights")
                torch.cuda.empty_cache()
                ordinary_bytes = sum(
                    segment["total_size"]
                    for segment in torch.cuda.memory_snapshot()
                    if segment["device"] == 0
                    and tuple(segment["segment_pool_id"]) == (0, 0)
                )
                assert ordinary_bytes == 0, ordinary_bytes
                saver.resume(tag="weights")
                assert tuple(t.data_ptr() for t in (x, *buffers)) == pointers
                graph.replay()
                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
            graph.reset()
            del output, graph, routing, ids, scores, buffers, x
        del experts
        for runner in kimi_mega_moe._runners.values():
            for workspace in runner.workspaces.values():
                workspace.destroy()
        kimi_mega_moe._runners.clear()
        gc.collect()
        torch.cuda.empty_cache()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires the FlashInfer Kimi MegaMoE CUDA backend",
)
def test_megamoe_buffers_survive_sleep_with_zero_ordinary_bytes():
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_torch_memory_saver_adapter import "
                "_check_megamoe_buffers_on_cuda; _check_megamoe_buffers_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )


def _check_checkpoint_metadata_on_cuda():
    """Retain real checkpoint consumers through growth and repeated sleep/wake."""
    from test.runtime.test_gdn_state_checkpoint_in_forward import (
        _checkpointing_state_backend,
    )

    from tokenspeed.runtime.layers.attention.backends.state.checkpoint import (
        in_forward_state_checkpoints,
    )

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    retained = []
    consumers = []
    scans = []
    with saver.named_region("attention_state"):
        backend = _checkpointing_state_backend(spec_tokens=1, device="cuda")
    for offsets in ([256, 0, 128], [0, 0], [0, 64, 0, 64, 0, 64, 0, 64, 0], [64]):
        count = len(offsets)
        host_offsets = torch.tensor(offsets, dtype=torch.int32)
        lengths = torch.full((count,), 512, dtype=torch.int32)
        # This is the same region as ForwardStepRunner._init_forward_metadata
        # and prefill graph construction, including the fresh packed upload.
        with saver.named_region("attention_state"):
            base = torch.arange(count * 3, dtype=torch.int32, device="cuda").view(
                count, 3
            )
            tables = {"state0": base, "state1": base + 100}
            if not any(offsets):
                tables = {group: table[:, :2] for group, table in tables.items()}
            checkpoints = in_forward_state_checkpoints(
                host_offsets, lengths, count, tables, tuple(tables)
            )
            if checkpoints is not None:
                scan, scan_rows = backend._scan_state_checkpoints(checkpoints, lengths)
                scan.states.copy_(
                    torch.arange(
                        scan.states.numel(), dtype=torch.float32, device="cuda"
                    ).reshape_as(scan.states)
                )
                scans.append((scan, scan_rows, scan.states[scan_rows].cpu()))
        tensors = list(tables.values())
        if checkpoints is None:
            assert not any(offsets)
        else:
            rows = [row for row, offset in enumerate(offsets) if offset]
            positions = [row * 512 + offsets[row] for row in rows]
            consumers.append((checkpoints, tables, rows, positions))
            tensors.extend(
                (
                    checkpoints.device_rows,
                    checkpoints.device_offsets,
                    checkpoints.token_index,
                    *checkpoints.blocks_by_group.values(),
                )
            )
            tensors.extend((scan.cu_starts, scan_rows, scan.states))
        retained.extend((tensor, tensor.data_ptr(), tensor.cpu()) for tensor in tensors)
        # Keep the older dataclasses and shared-storage views alive, as captured
        # and last-forward metadata can remain live across release and growth.
        for _ in range(3):
            torch.cuda.synchronize()
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume(tag="weights")
            for tensor, pointer, expected in retained:
                assert tensor.data_ptr() == pointer
                torch.testing.assert_close(tensor.cpu(), expected, rtol=0, atol=0)
            with saver.named_region("attention_state"):
                for scan, scan_rows, expected in scans:
                    torch.testing.assert_close(
                        scan.states[scan_rows].cpu(), expected, rtol=0, atol=0
                    )
                for checkpoints, tables, rows, positions in consumers:
                    actual_positions = (
                        checkpoints.device_rows * 512 + checkpoints.device_offsets
                    )
                    assert actual_positions.cpu().tolist() == positions
                    for table in tables.values():
                        actual_blocks = table[checkpoints.device_rows, 2]
                        expected_blocks = table.cpu()[rows, 2]
                        torch.testing.assert_close(
                            actual_blocks.cpu(), expected_blocks, rtol=0, atol=0
                        )


def _check_zeroed_kernel_state_on_cuda():
    """Eager split-K state and a capture arena survive repeated sleep/wake."""
    from functools import partial

    import tokenspeed_kernel.workspace as workspace

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # What ModelExecutor registers before warmup and capture.
    workspace.set_zeroed_state_region(partial(saver.named_region, "workspace"))
    with saver.named_region("executor_inputs"):
        out = torch.zeros(64, dtype=torch.int32, device="cuda")

    def launch() -> torch.Tensor:
        # A split-K launch: count an arrival, then leave the state zeroed.
        state = workspace.zeroed_state(64, dtype=torch.int32, device=out.device)
        state.add_(1)
        out.add_(state)
        state.sub_(1)
        return state

    eager_state = launch()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with workspace.capture_session(graph), saver.cuda_graph(
            graph, pool=None, stream=stream, tag="cuda_graph"
        ):
            captured_state = launch()
    torch.cuda.current_stream().wait_stream(stream)
    retained = [(t, t.data_ptr()) for t in (eager_state, captured_state)]
    for cycle in range(3):
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume(tag="weights")
        for tensor, pointer in retained:
            assert tensor.data_ptr() == pointer
            assert not tensor.any()
        out.zero_()
        launch()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.all(out == 2)
        # A split-K shape first seen after a release allocates its state
        # lazily; it joins the region and survives the next cycle.
        lazy_state = workspace.zeroed_state(
            128 + cycle, dtype=torch.int32, device=out.device
        )
        assert not lazy_state.any()
        retained.append((lazy_state, lazy_state.data_ptr()))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_zeroed_kernel_state_survives_sleep_with_zero_ordinary_bytes():
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_torch_memory_saver_adapter import "
                "_check_zeroed_kernel_state_on_cuda; "
                "_check_zeroed_kernel_state_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_checkpoint_metadata_survives_sleep_and_growth_with_zero_ordinary_bytes():
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_torch_memory_saver_adapter import "
                "_check_checkpoint_metadata_on_cuda; _check_checkpoint_metadata_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )


@pytest.mark.parametrize("with_draft", [False, True])
def test_capture_metadata_survives_sleep_for_target_and_draft(
    memory, buffers, with_draft
):
    from tokenspeed.runtime.execution.forward_step import prepare_capture_metadata

    class CpuAttentionMetadata:
        """Replace GPU metadata construction, retaining the allocated Tensor owner."""

        def __init__(self):
            self.tensor = None

        def init_forward_metadata_capture_cuda_graph(self, batch_size, *args, **kwargs):
            self.tensor = buffers.allocate(batch_size)

    target = CpuAttentionMetadata()
    draft = CpuAttentionMetadata() if with_draft else None
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    prepare_capture_metadata(
        target,
        draft,
        memory_saver_adapter=saver,
        batch_size=2,
        req_pool_indices=torch.arange(2),
        seq_lens=torch.ones(2, dtype=torch.int32),
        block_tables={},
        num_tokens=2,
        cuda_graph_variant="default",
    )
    tensors = [target.tensor]
    if draft is not None:
        tensors.append(draft.tensor)
    addresses = [tensor.data_ptr() for tensor in tensors]
    for _ in range(2):
        saver.pause(tag="weights")
        assert all(tensor.item() == 0 for tensor in tensors)
        saver.resume(tag="weights")
        assert [tensor.data_ptr() for tensor in tensors] == addresses
        assert all(tensor.item() == 2 for tensor in tensors)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("host_tables", [True, False])
def test_forward_cache_tables_use_restorable_pool_when_retained_between_rounds(
    memory, buffers, monkeypatch, enabled, host_tables
):
    from tokenspeed.runtime.layers.attention.backends import cache_metadata
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
        CacheRuntimeContract,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

    tensors = []

    def pack(op, device, **kwargs):
        # Replace only GPU packing; metadata validation, shared-storage views
        # and pool dispatch stay real.
        tensor = buffers.allocate(len(op.request_ids))
        tensors.append(tensor)
        return SimpleNamespace(
            tables={"full": tensor.expand(len(op.request_ids), 1)},
            tables_cpu=(
                {"full": tensor.expand(len(op.request_ids), 1).clone()}
                if kwargs["host_tables"]
                else {}
            ),
            spans={"full": np.array([[0, 1]] * len(op.request_ids), dtype=np.int32)},
            compact_windows={},
        )

    monkeypatch.setattr(cache_metadata, "packed_block_tables_from_forward_op", pack)
    group = CacheGroupSpec(
        group_id="full",
        attn_kind="full_history",
        rows_per_page=1,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    saver = adapter.TorchMemorySaverAdapter.create(enable=enabled, device="cuda")
    contract = CacheRuntimeContract(
        prefix_granularity=1,
        num_lcm_blocks=4,
        token_capacity=4,
        group_specs=(group,),
        group_page_counts={"full": 5},
        group_packing={"full": 1},
    )
    for count in (1, 3):
        op = SimpleNamespace(request_ids=list(range(count)))
        metadata = cache_metadata.build_managed_cache_metadata(
            op,
            memory_saver_adapter=saver,
            device="cpu",
            contract=contract,
            num_requests=count,
            validate_page_ids=True,
            host_tables=host_tables,
            compact_group_ids=frozenset(),
        )
        table = metadata.tables(active_forward_op=op)["full"]
        tensor = tensors[-1]
        address = tensor.data_ptr()
        allocation = next(row for row in buffers.allocations if row[1] is tensor)
        assert allocation[0] == ("weights" if enabled else None)
        saver.pause(tag="weights")
        assert tensor.item() == (0 if enabled else count)
        saver.resume(tag="weights")
        assert tensor.data_ptr() == address
        assert tensor.item() == count
        assert table.data_ptr() == address
        assert table.tolist() == [[count]] * count
        if host_tables:
            assert (
                metadata.tables_cpu(active_forward_op=op)["full"].tolist()
                == [[count]] * count
            )


def _check_sampled_drafting_on_cuda(layout: str):
    """Check the recorded draft q and the sampler's scratch survive a weights release.

    The drafter is the real one and binds through its own
    ``bind_sampling_backend``: base DFLASH allocating the dense ``draft_probs``
    rows plus the shared sampler's scratch, or DFlash2 allocating its sparse
    ``future_draft_q`` or its point walk's private buffers. Use the greedy
    sampler's one-hot pools for every layout so binding requires no external
    sampling libraries.

    Args:
        layout: ``dense-q`` binds base DFLASH; ``dflash2-sparse-q`` and
            ``dflash2-point-ids`` bind DFlash2.
    """
    from test.runtime.test_mha_query_dtype import _backend as make_target_backend

    from tokenspeed_kernel.ops.sampling import sample_synthetic_targets

    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend

    sparse = layout == "dflash2-sparse-q"
    point = layout == "dflash2-point-ids"

    class TestVerifier(GreedySamplingBackend):
        def reads_sparse_draft_q(self) -> bool:
            return sparse

    vocab, pool, width, max_bs, top_k = 64, 6, 4, 4, 3
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.memory_saver_adapter = saver
    # The target backend is bound before sampled drafting during real init.
    executor.attn_backend = make_target_backend(torch.bfloat16)

    with saver.named_region("runtime_states"):
        executor.runtime_states = RuntimeStates(
            req_pool_size=pool,
            input_vocab_size=vocab,
            vocab_size=vocab,
            output_length=width,
            device="cuda",
        )
        buffers = InputBuffers(
            max_bs=max_bs,
            max_num_tokens=max_bs * width,
            state_write_padding_pool_index=pool,
            device="cuda",
        )
        executor.sampling_backend = TestVerifier(
            SamplingBackendConfig(
                synthetic_acceptance_length=None,
                sampling_stream="per-request",
                logprob_order="torch",
                enable_packed_verify=False,
                max_bs=max_bs,
                max_req_pool_size=pool,
                max_draft_tokens_per_req=width,
                vocab_size=vocab,
                device="cuda",
                # Allocates the sampler's vocabulary-shard scratch.
                tp_group=(0, 1),
                enable_tp_sync=False,
            )
        )
        shard_scratch = [
            executor.sampling_backend._vocab_shard_staged.fill_(1),
            executor.sampling_backend._vocab_shard_landing.fill_(2),
            executor.sampling_backend._vocab_shard_ids.fill_(3),
            executor.sampling_backend._vocab_shard_values.fill_(4),
        ]

    drafter_cls = DFlash2 if sparse or point else DFlash
    drafter = drafter_cls.__new__(drafter_cls)
    drafter._shares_dp_head = False
    BaseDrafter.__init__(
        drafter,
        spec_num_tokens=width,
        runtime_states=executor.runtime_states,
        input_buffers=buffers,
    )
    drafter._adaptive_enabled = False
    # wire_target binds the target's head and processor; DFLASH has no head
    # of its own, and the pairing check only reads the verifier.
    drafter.logits_processor = LogitsProcessor(
        SimpleNamespace(vocab_size=vocab),
        do_argmax=True,
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    if sparse or point:
        drafter.selector_top_k = top_k
        drafter.device, drafter.draft_vocab_size = torch.device("cuda"), vocab
        # No decode monokernels: the bind keeps the regular target projection.
        drafter.model = SimpleNamespace(monokernel_state=None)
    executor.drafter = drafter
    executor._samples_from_vocab_shard = False
    executor._init_sampled_drafting(
        SimpleNamespace(
            enable_adaptive_verify=False,
            spec_draft_tree=False,
            prefill_only=False,
            spec_algo="DFLASH",
        ),
        width,
    )
    sampler = executor.drafter.draft_sampler
    states = executor.runtime_states
    # Sampling the dense rows needs whole-vocabulary logits, so the bind turns
    # the fused argmax off; the DFlash2 walk reads its selector's top-K instead.
    assert drafter.logits_processor.do_argmax is (sparse or point)
    if sparse:
        # DFlash2 records no dense rows; its walk writes the sparse tables.
        assert states.draft_probs is None and sampler is None
        draft_q = states.future_draft_q
        assert draft_q is executor.drafter._draft_q
        retained = [draft_q.q, draft_q.q_ids, draft_q.slot, draft_q.pos]
        positions, pools = drafter._walk_positions, drafter._walk_pools
        assert positions is not None and pools is not None
        with saver.named_region("runtime_states"):
            slots = torch.tensor([2, 1], dtype=torch.int64, device="cuda")
            buffers.req_pool_indices_buf[:2].copy_(slots)
            buffers.state_write_req_pool_indices_buf[:2].copy_(slots)
            buffers.seq_lens_buf[:2].copy_(
                torch.tensor([16, 20], dtype=torch.int32, device="cuda")
            )
            states.valid_cache_lengths[slots] = torch.tensor(
                [10, 14], dtype=torch.int32, device="cuda"
            )
            accept_lengths = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
            candidate_ids = torch.rand((2, width - 1, vocab), device="cuda")
            candidate_ids = candidate_ids.argsort(dim=-1)[..., :top_k].contiguous()
            scores = torch.randn((2, width - 1, top_k, top_k), device="cuda")
            anchors = torch.tensor([5, 9], dtype=torch.int64, device="cuda")
            window = torch.full((2, width), -1, dtype=torch.int32, device="cuda")
        drafter._prepare_proposal_sampling(accept_lengths, num_extends=1)
        assert positions[slots].tolist() == [16, 15]
        drafter._walk(candidate_ids, scores, anchors, window, step=None)
        proposed = window.cpu()
        assert (proposed >= 0).all()
        torch.testing.assert_close(
            draft_q.q[slots].sum(-1), torch.ones_like(draft_q.q[slots, :, 0])
        )
        assert torch.equal(draft_q.q_ids[slots], candidate_ids)
        retained.extend(
            [
                positions,
                *(pools.temperature, pools.top_k, pools.top_p, pools.seed),
                *(states.draft_sample_ids, candidate_ids, scores, anchors, window),
            ]
        )
    elif point:
        # The point walk reads its row indices and pools on every round.
        assert states.point_proposals and states.draft_probs is None
        with saver.named_region("runtime_states"):
            # Distinct candidates per step, and one lattice of edges per row.
            candidate_ids = torch.rand((max_bs, width - 1, vocab), device="cuda")
            candidate_ids = candidate_ids.argsort(dim=-1)[..., :top_k].contiguous()
            scores = torch.randn((max_bs, width - 1, top_k, top_k), device="cuda")
            anchors = torch.arange(max_bs, device="cuda")
            window = torch.full((max_bs, width), -1, dtype=torch.int32, device="cuda")
        drafter._walk(candidate_ids, scores, anchors, window, step=None)
        proposed = window.cpu()
        assert (proposed >= 0).all()
        draft_q, pools = drafter._draft_q, drafter._walk_pools
        retained = [
            *(draft_q.q, draft_q.q_ids, draft_q.slot, draft_q.pos),
            *(pools.temperature, pools.top_k, pools.top_p, pools.seed),
            drafter._point_rows,
            *(states.draft_sample_ids, candidate_ids, scores, anchors, window),
        ]
    else:
        assert states.draft_probs is not None and sampler is not None
        retained = [states.draft_probs, sampler._gumbel_out]
        with saver.named_region("runtime_states"):
            logits = torch.randn((max_bs, vocab), device="cuda")
            slots = torch.arange(1, max_bs + 1, device="cuda")
            buffers.req_pool_indices_buf[:max_bs].copy_(slots)
            buffers.state_write_req_pool_indices_buf[:max_bs].copy_(slots)
            synthetic_probs = logits.softmax(-1)[:, None, :].expand(-1, width, -1)
            synthetic_lengths = torch.full(
                (max_bs,), width, device="cuda", dtype=torch.int32
            )
            synthetic_frontiers = torch.zeros(
                pool + 1, device="cuda", dtype=torch.int32
            )
        synthetic_tokens = sample_synthetic_targets(
            synthetic_probs,
            synthetic_lengths,
            slots,
            sampler._pools.seed,
            synthetic_frontiers,
        ).cpu()
        sampled = sampler.propose(logits, step=0).cpu()
        workspace = sampler._sample_workspace
        retained.extend(
            [
                logits,
                workspace.partial_stats,
                workspace.partial_ids,
                workspace.normalizers,
                synthetic_probs,
                synthetic_lengths,
                synthetic_frontiers,
            ]
        )
        # Persistent contents, not just addresses: a recorded row must come back.
        states.draft_probs[3, 1, :] = torch.arange(vocab, device="cuda") / vocab
    retained.extend(shard_scratch)
    snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
    for _ in range(3):
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume(tag="weights")
        for tensor, pointer, reference in snapshots:
            assert tensor.data_ptr() == pointer
            torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)
        if point or sparse:
            window.fill_(-1)
            drafter._walk(candidate_ids, scores, anchors, window, step=None)
            assert torch.equal(window.cpu(), proposed)
        if layout == "dense-q":
            torch.testing.assert_close(sampler.propose(logits, step=0).cpu(), sampled)
            for rows in (1, 3, max_bs):
                torch.testing.assert_close(
                    sample_synthetic_targets(
                        synthetic_probs[:rows],
                        synthetic_lengths[:rows],
                        slots[:rows],
                        sampler._pools.seed,
                        synthetic_frontiers,
                    ).cpu(),
                    synthetic_tokens[:rows],
                    rtol=0,
                    atol=0,
                )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.parametrize(
    "layout",
    ["dense-q", "dflash2-sparse-q", "dflash2-point-ids"],
)
def test_sampled_drafting_state_survives_sleep_with_zero_ordinary_bytes(layout):
    memory_saver = pytest.importorskip("torch_memory_saver")
    # Preload hooks must be installed before CUDA initializes in the child.
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_torch_memory_saver_adapter import "
                "_check_sampled_drafting_on_cuda; "
                f"_check_sampled_drafting_on_cuda({layout!r})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )


@torch.inference_mode()
def _check_packed_mha_lengths_on_cuda():
    from tokenspeed.runtime.execution.adaptive_verify_layout import (
        AdaptiveVerifyLayout,
        packed_cache_lengths,
    )
    from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=64,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=256,
        max_bs=4,
        max_resident_requests=4,
        speculative_num_draft_tokens=8,
        components=(spec,),
    )
    backend = MHAAttnBackend(config, spec, kernel_page_size=16)
    with saver.named_region("attention_state"):
        backend.init_cuda_graph_state(4)
        seq_lens = torch.tensor([65, 129], device="cuda", dtype=torch.int32)
        indptr = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int64)
        table = torch.zeros(
            (2, backend.max_num_pages), dtype=torch.int32, device="cuda"
        )
        layout = AdaptiveVerifyLayout(8, 8, indptr, torch.arange(8, device="cuda"))
        backend.init_forward_metadata_capture_cuda_graph(2, seq_lens, table)
        assert backend._packed_seq_lens_buf is None
        backend.init_forward_metadata_capture_cuda_graph(
            2, seq_lens, table, verify_layout=layout
        )
        scratch = backend._packed_seq_lens_buf
        assert scratch.shape == (4,)
        backend.init_forward_metadata_capture_cuda_graph(
            2, seq_lens, table, verify_layout=layout
        )
        assert backend._packed_seq_lens_buf is scratch
    lengths = scratch[:2]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        packed_cache_lengths(seq_lens, indptr, 8, out=lengths)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
        packed_cache_lengths(seq_lens, indptr, 8, out=lengths)
    addresses = (seq_lens.data_ptr(), indptr.data_ptr(), lengths.data_ptr())
    for expected, next_starts in [([59, 124], [0, 3, 5]), ([60, 123], [0, 2, 5])]:
        graph.replay()
        assert lengths.tolist() == expected
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert _ordinary_cuda_bytes() == 0
        saver.resume(tag="weights")
        assert (seq_lens.data_ptr(), indptr.data_ptr(), lengths.data_ptr()) == addresses
        graph.replay()
        assert lengths.tolist() == expected
        # Copy from CPU rather than retain an ordinary allocator tensor.
        indptr.copy_(torch.tensor(next_starts, dtype=torch.int64))


class _MirroredPeerBackend(NcclBackend):
    """The process group this test lacks: a peer whose rows equal this rank's."""

    def all_gather_single(self, output, input, group):
        output.view(len(group), *input.shape).copy_(input)


def _check_shared_draft_workspace_on_cuda(runtime_kind):
    from test.runtime.block_draft_test_utils import make_greedy_block

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    rows, width = 4, 4
    torch.manual_seed(23)
    if runtime_kind == "inkling2":
        from test.runtime.block_draft_test_utils import bind_greedy_block
        from test.runtime.models.test_inkling2_mtp import _config

        from tokenspeed.runtime.execution.drafter.inkling2 import Inkling2DSpark
        from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
        from tokenspeed.runtime.models.inkling2_mtp import (
            Inkling2ForConditionalGenerationMTP,
            Inkling2MTPHead,
        )

        config = _config()
        vocab = config.unpadded_vocab_size
        # Exercise the real recurrent head and sampler without loading attention.
        with saver.named_region("runtime_states"):
            model = Inkling2ForConditionalGenerationMTP.__new__(
                Inkling2ForConditionalGenerationMTP
            )
            torch.nn.Module.__init__(model)
            model.lm_head = torch.nn.Linear(
                config.hidden_size,
                config.padded_vocab_size,
                bias=False,
                dtype=torch.bfloat16,
                device="cuda",
            )
            model.embed_tokens = torch.nn.Embedding(
                vocab, config.hidden_size, device="cuda"
            )
            model.markov_head = Inkling2MTPHead(config).cuda()
            model.markov_head.refresh_fold(
                model.lm_head.weight,
                vocab_start=0,
                vocab_count=config.padded_vocab_size,
            )
            model.logits_processor = LogitsProcessor(
                config, dp_lm_head_tp=False, attn_tp_size=1
            )
            drafter = Inkling2DSpark.__new__(Inkling2DSpark)
            drafter.model = model
            drafter.vocab_size = vocab
            drafter.logits_processor = model.logits_processor
            drafter.bind_memory_saver_adapter(saver)
            states, slots = bind_greedy_block(
                drafter,
                rows,
                width,
                vocab,
                "cuda",
                point_proposals=False,
                shares_dp_head=False,
            )
            hidden = torch.randn(
                rows, width, config.hidden_size, dtype=torch.bfloat16, device="cuda"
            )
            drafter._proposal_features_buf = torch.randn_like(hidden[:, 0])
        drafter.wire_target(model)
    else:
        vocab = 128
        # The sharded point walk runs as rank 0 of two, its peer mirrored.
        shards = 2 if runtime_kind == "dspark_point_shard" else 1
        if shards > 1:
            set_global_backend(_MirroredPeerBackend())
        with saver.named_region("runtime_states"):
            drafter, states, slots = make_greedy_block(
                runtime_kind.split("_")[0],
                rows,
                width,
                vocab,
                "cuda",
                point_proposals="_point" in runtime_kind,
                vocab_shards=shards,
            )
            logits = torch.randn(
                width - 1, rows, vocab // shards, dtype=torch.bfloat16, device="cuda"
            )
            hidden = logits.new_empty(rows, width, 0)
    with saver.named_region("runtime_states"):
        anchors = torch.arange(rows * width, dtype=torch.int32, device="cuda").view(
            rows, width
        )
        out = torch.empty_like(anchors)
    if "_point" in runtime_kind:
        # Point proposals keep no q; the greedy walk's workspace is the scratch.
        retained = [
            states.draft_sample_ids,
            drafter._greedy_workspace.keys,
            drafter._greedy_workspace.arrivals,
        ]
        assert (drafter._greedy_keys is not None) == (runtime_kind != "dspark_point")
        if drafter._greedy_keys is not None:
            retained += [drafter._greedy_keys, drafter._greedy_gathered_keys]
    else:
        retained = [
            states.draft_probs,
            states.draft_sample_ids,
            drafter.draft_sampler._gumbel_out,
        ]
    if runtime_kind == "inkling2":
        retained.append(drafter._step_logits_buf)

    def propose(count):
        kwargs = (
            {} if runtime_kind == "inkling2" else {"block_logits": logits[:, :count]}
        )
        if "_point" in runtime_kind:
            drafter._sample_block(
                hidden[:count], anchors[:count], out[:count], **kwargs
            )
            # The executor records point proposals when it publishes the window.
            states.record_draft_samples(slots[:count], out[:count, 1:], step=0)
            assert not states.invalid_draft_rows(slots[:count], out[:count, 1:]).any()
            return out[:count].cpu()
        states.reset_draft_probs(slots)
        drafter._sample_block(hidden[:count], anchors[:count], out[:count], **kwargs)
        assert not states.invalid_draft_rows(slots[:count], out[:count, 1:]).any()
        q = torch.nn.functional.one_hot(out[:count, 1:].long(), vocab).float()
        assert torch.equal(states.draft_probs[slots[:count], :-1], q)
        return out[:count].cpu()

    for count in (1, rows, 2):
        expected = propose(count)
        snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()
        saver.pause(tag="weights")
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes
        finally:
            saver.resume(tag="weights")
        for tensor, address, reference in snapshots:
            assert tensor.data_ptr() == address
            assert torch.equal(
                tensor.cpu().view(torch.uint8), reference.view(torch.uint8)
            )
        assert torch.equal(propose(count), expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_packed_mha_graph_lengths_survive_repeated_release():
    _run_with_cuda_memory_saver(_check_packed_mha_lengths_on_cuda)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.parametrize(
    "runtime_kind",
    ["dflash", "dspark", "dspark_point", "dspark_point_shard", "inkling2"],
)
def test_shared_draft_scratch_survives_sleep_with_zero_ordinary_bytes(runtime_kind):
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_torch_memory_saver_adapter "
                "import _check_shared_draft_workspace_on_cuda; "
                f"_check_shared_draft_workspace_on_cuda({runtime_kind!r})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )


def _check_draft_tree_state_on_cuda():
    """Check the executor's draft-tree state across repeated weights releases.

    ``ModelExecutor._init_tree_spec`` arms the real target router (its window
    address table over a real KV pool) and an EAGLE-Harness drafter built as
    in test_eagle_harness_round (a weightless draft model) whose draft layer
    slides, so its lanes allocate per-row page tables on a lane forward. Every
    buffer keeps its address and contents, the rounds drafted after each
    release write the trees of a twin that is never released, and a lane
    forward captured before the releases, which reads the per-row table,
    replays to its output before them.
    """
    import random
    import shutil
    import tempfile
    from test.runtime.cache_pool_test_utils import (
        make_arena,
        make_mha_memory_plan,
        make_pool,
    )
    from test.runtime.test_eagle_harness_round import (
        MAX_BS,
        NODES,
        POOL,
        STEPS,
        VOCAB,
        K,
        _DraftRunner,
        _Rounds,
        _write_cost_data,
    )

    from tokenspeed_kernel.ops.attention.mha import mha_decode_with_kvcache

    from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
        EagleHarnessConfig,
    )
    from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import (
        EagleHarness,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend

    page, kv_heads, head_dim = 64, 2, 64
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    root = tempfile.mkdtemp()
    _write_cost_data(root)

    def build():
        routers = {}
        for is_draft in (False, True):
            spec = MHAConfig(
                backend_name="mha",
                num_attention_heads=8,
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                attn_tp_size=1,
            )
            leaf = MHAAttnBackend(
                AttnConfig(
                    device="cuda",
                    dtype=torch.bfloat16,
                    kv_cache_dtype=torch.bfloat16,
                    kv_cache_quant_method="none",
                    kernel_page_size=page,
                    context_len=4096,
                    max_bs=MAX_BS,
                    max_resident_requests=POOL,
                    speculative_num_draft_tokens=NODES,
                    is_draft=is_draft,
                    components=(spec,),
                ),
                spec,
                kernel_page_size=page,
            )
            plan = make_mha_memory_plan(
                size=8 * page,
                prefix_granularity=page,
                layer_num=1,
                kv_heads=kv_heads,
                head_dim=head_dim,
                dtype=torch.bfloat16,
            )
            _, kv_pool = make_pool(
                MHATokenToKVPool,
                plan,
                arena=make_arena(plan, "cuda", enable_memory_saver=True),
                dtype=torch.bfloat16,
                head_num=kv_heads,
                head_dim=head_dim,
                layer_num=1,
                rank=0,
            )
            router = CacheGroupRouter(
                lambda gid, grain, leaf=leaf: leaf,
                is_draft=is_draft,
                spec_num_tokens=NODES,
                device="cuda",
                consumed_group_ids=None,
            )
            # As the executor binds the pools and captures, in the attention
            # state region.
            with saver.named_region("attention_state"):
                router.set_cache_pool(kv_pool)
                router.init_cuda_graph_state(MAX_BS)
            routers[is_draft] = router

        executor = ModelExecutor.__new__(ModelExecutor)
        executor.memory_saver_adapter = saver
        executor.device = "cuda"
        executor.config = SimpleNamespace(
            spec_topk=K, spec_num_steps=STEPS, spec_num_tokens=NODES
        )
        executor.attn_backend = routers[False]
        executor.draft_attn_backend = routers[True]
        with saver.named_region("runtime_states"):
            runner = _DraftRunner(forward_cycles=0)
            # One sliding-window draft layer: each lane row decodes over its own
            # table row.
            runner.model.config.num_hidden_layers = 1
            runner.model.config.layer_types = ["sliding_attention"]
            executor.runtime_states = RuntimeStates(
                req_pool_size=POOL,
                input_vocab_size=VOCAB,
                vocab_size=VOCAB,
                output_length=NODES,
                device="cuda",
            )
            buffers = InputBuffers(
                max_bs=MAX_BS,
                max_num_tokens=MAX_BS * NODES,
                state_write_padding_pool_index=POOL,
                device="cuda",
            )
            executor.sampling_backend = GreedySamplingBackend(
                SamplingBackendConfig(
                    synthetic_acceptance_length=None,
                    sampling_stream="batch",
                    logprob_order="torch",
                    enable_packed_verify=False,
                    max_bs=MAX_BS,
                    max_req_pool_size=POOL,
                    max_draft_tokens_per_req=NODES,
                    vocab_size=VOCAB,
                    device="cuda",
                )
            )
            drafter = EagleHarness(
                spec_num_tokens=NODES,
                spec_num_steps=STEPS,
                draft_model_runner=runner,
                runtime_states=executor.runtime_states,
                input_buffers=buffers,
                attn_backend=executor.draft_attn_backend,
                token_to_kv_pool=None,
                vocab_size=VOCAB,
                harness=EagleHarnessConfig(
                    exec_mode=0,
                    data_path=root,
                    compute_intensity="high_intensity",
                    is_moe_target=False,
                    sampled_trees=False,
                    seed=0,
                    eos_token_id=None,
                    chain_width_table=(),
                    max_requests=MAX_BS,
                    decode_graph_floors=(),
                ),
            )
            drafter.bind_memory_saver_adapter(saver)
        executor.drafter = drafter
        executor.input_buffers = buffers

        executor._init_tree_spec(MAX_BS)
        return executor, _Rounds(drafter, buffers, executor.runtime_states, NODES)

    def draft_rounds(rounds, rng):
        trees = []
        for bs in (1, 4, MAX_BS):
            slots = rounds.draft(bs, rng)
            rounds.finish_round(bs)
            rounds.drafter.complete_round()
            trees.append(rounds.verify_tree(slots).cpu())
        return trees

    def assert_trees(rounds, rng, reference):
        for trees, expected in zip(draft_rounds(rounds, rng), reference, strict=True):
            assert torch.equal(trees, expected)

    def cuda_tensors(value):
        if isinstance(value, torch.Tensor):
            return [value] if value.is_cuda else []
        if isinstance(value, dict):
            value = list(value.values())
        if isinstance(value, (list, tuple)):
            return [tensor for item in value for tensor in cuda_tensors(item)]
        return []

    # A twin that is never released drafts the reference trees of the rounds.
    _, twin = build()
    rng = random.Random(0)
    references = [draft_rounds(twin, rng) for _ in range(4)]

    executor, rounds = build()
    drafter = rounds.drafter
    lanes = drafter.tree_lanes
    assert lanes.slides
    (draft_leaf,) = executor.draft_attn_backend.leaves.values()
    assert draft_leaf.tree_draft is lanes

    # A sliding-window lane forward of the draft layer, captured once: the
    # leaf's lane cascade fills the per-row table, then each lane row decodes
    # its prefix over that table and its frontier, as the trtllm leaf's lanes
    # do (the MHA leaf decodes over the request table).
    pool = executor.draft_attn_backend.cache_pool
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=8,
        tp_k_head_num=kv_heads,
        tp_v_head_num=kv_heads,
        qk_head_dim=head_dim,
        v_head_dim=head_dim,
        scaling=head_dim**-0.5,
        logit_cap=0.0,
        sliding_window_size=63,
        fp8_kv_scales=None,
    )
    gen = torch.Generator().manual_seed(0)
    k_cache, v_cache = draft_leaf._get_kv_cache(layer, pool)
    for cache in (k_cache, v_cache):
        cache.copy_(torch.randn(cache.shape, generator=gen).to(cache.dtype))
    # Prefixes past and inside the window, each followed by its lane window.
    committed = [150, 40]
    bs, lane_rows = len(committed), len(committed) * K
    pages = [(c + lanes.num_slots + page - 1) // page for c in committed]
    assert sum(pages) < k_cache.shape[0]
    table = torch.zeros(bs, draft_leaf.max_num_pages, dtype=torch.int32)
    table[0, : pages[0]], table[1, : pages[1]] = (
        torch.randperm(sum(pages), generator=gen) + 1
    ).split(pages)
    bits = torch.randint(
        0, 1 << lanes.num_slots, (lane_rows * lanes.mask_words,), generator=gen
    )
    with saver.named_region("runtime_states"):
        q = torch.randn(lane_rows, 8, head_dim, generator=gen).bfloat16().cuda()
        frontier = torch.tensor(committed, dtype=torch.int32).cuda()
        table, bits = table.cuda(), bits.cuda()

    def publish():
        # The rounds rewrite the lanes' inputs between replays.
        draft_leaf.refresh_decode_metadata(bs, bs, frontier, table)
        lanes.set_frontier(bs, frontier)
        lanes.lane_mask[: lane_rows * lanes.mask_words].copy_(bits)

    def lane_forward():
        with lanes.lane_forward():
            out = draft_leaf.forward_decode(q, None, None, layer, None, pool, bs)
        tree = lanes.cascade_rows(draft_leaf, bs)
        prefix = mha_decode_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=tree.row_page_table,
            cache_seqlens=tree.row_prefix_lens,
            max_seqlen_k=draft_leaf.max_context_len,
            max_seqlen_q=1,
            window_left=layer.sliding_window_size,
            softmax_scale=layer.scaling,
            solution="triton",
            block_draft=False,
            batch_invariant=False,
        )
        return out, prefix

    def replay():
        publish()
        graph.replay()
        return [out.cpu() for out in graph_outputs]

    publish()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Allocates the per-row table and compiles outside the capture.
        lane_forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
        graph_outputs = lane_forward()
    lane_reference = replay()

    rng = random.Random(0)
    assert_trees(rounds, rng, references[0])
    # Tree spec, draft-tree maps, the target's window table, the drafter's
    # trees, lanes (their per-row tables), node pool, round buffers and policy
    # state (verify_num), once allocated lazily.
    owners = [
        executor.tree_spec,
        executor.runtime_states,
        executor.attn_backend,
        drafter,
        lanes,
        drafter.policy,
        drafter._chain,
    ]
    retained = cuda_tensors(
        [list(vars(owner).values()) for owner in owners if owner is not None]
    )
    for reference in references[1:]:
        _check_weights_release_and_resume(
            saver, [(t, t.data_ptr(), t.cpu()) for t in retained]
        )
        # The graph replays without recapture, as before any release.
        for out, expected in zip(replay(), lane_reference, strict=True):
            assert torch.equal(out, expected)
        assert_trees(rounds, rng, reference)
    shutil.rmtree(root)
    # The subprocess owns these pools (see _check_retained_gdn_on_cuda).
    os._exit(0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_draft_tree_state_survives_sleep_with_zero_ordinary_bytes():
    _run_with_cuda_memory_saver(_check_draft_tree_state_on_cuda)


def _bind_sampled_dspark_drafter(
    saver, make_sampler, *, sampling_stream: str, prefill_only: bool
):
    """Bind a sampled V4.1 DSpark drafter to a fixed-width verifier.

    The runtime state, input buffers, verifier and drafter workspace are all
    allocated in the ``runtime_states`` region, as ``ModelExecutor`` does.

    Args:
        saver: The enabled memory-saver adapter.
        make_sampler: Builds the verifier from its ``SamplingBackendConfig``.
        sampling_stream: The verifier's random stream.
        prefill_only: Use a one-token target sampler with a full-width draft.

    Returns:
        ``(states, sampler, workspace)``: the runtime state owning
        ``draft_probs``, the verifier, and the drafter's bound workspace.
    """
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    vocab, pool, width, max_bs, rank = 1024, 6, 5, 4, 8
    with saver.named_region("runtime_states"):
        states = RuntimeStates(
            req_pool_size=pool,
            input_vocab_size=vocab,
            vocab_size=vocab,
            output_length=width,
            device="cuda",
        )
        buffers = InputBuffers(
            max_bs=max_bs,
            max_num_tokens=max_bs * width,
            state_write_padding_pool_index=pool,
            device="cuda",
        )
        sampler = make_sampler(
            SamplingBackendConfig(
                synthetic_acceptance_length=None,
                sampling_stream=sampling_stream,
                logprob_order="torch",
                enable_packed_verify=False,
                max_bs=max_bs,
                max_draft_tokens_per_req=1 if prefill_only else width,
                max_req_pool_size=pool,
                vocab_size=vocab,
                device="cuda",
            )
        )
        drafter = DeepseekV41DSpark.__new__(DeepseekV41DSpark)
        drafter.device = torch.device("cuda")
        drafter.vocab_size = vocab
        drafter.spec_num_tokens = width
        drafter.spec_num_steps = width - 1
        drafter.runtime_states = states
        drafter.input_buffers = buffers
        drafter.adaptive_verify = None
        drafter._sampled_workspace = None
        drafter.draft_model = SimpleNamespace(
            mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1))
        )
        drafter.model = SimpleNamespace(
            markov_embedding=SimpleNamespace(
                embedding_dim=rank, weight=SimpleNamespace(dtype=torch.bfloat16)
            )
        )
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.runtime_states = states
    executor.drafter = drafter
    executor.sampling_backend = sampler
    executor.memory_saver_adapter = saver
    executor._samples_from_vocab_shard = False
    executor._init_sampled_drafting(
        SimpleNamespace(
            prefill_only=prefill_only,
            spec_draft_tree=False,
            enable_adaptive_verify=False,
        ),
        width,
    )
    assert drafter._sampled_workspace is not None
    return states, sampler, drafter._sampled_workspace


def _assert_weights_release_keeps(saver, retained: list[torch.Tensor]) -> None:
    """Three ``weights`` release/resume cycles keep addresses and contents.

    After each release the ordinary allocator pool holds zero bytes.
    """
    snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
    for _ in range(3):
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume(tag="weights")
        for tensor, pointer, reference in snapshots:
            assert tensor.data_ptr() == pointer
            torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


def _check_flashinfer_block_dspark_sampled_drafting_on_cuda(*, prefill_only: bool):
    """Check flashinfer block verification + DSpark workspace release/resume."""
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict.update(speculative_rejection_sample_method="block")
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    states, sampler, ws = _bind_sampled_dspark_drafter(
        saver,
        FlashInferSamplingBackend,
        sampling_stream="per-request",
        prefill_only=prefill_only,
    )
    vocab = states.draft_probs.shape[-1]
    pools = sampler.speculative_sampling_pools()
    states.draft_probs[2, 1, :] = torch.arange(vocab, device="cuda") / vocab
    pools.top_k[2] = 64
    ws.kernel_ws.probs[0, :vocab].fill_(0.25)
    for tensor in ws.kernel_ws.draw_stats or ():
        tensor.fill_(5)
    _assert_weights_release_keeps(
        saver,
        [
            states.draft_probs,
            pools.temperature,
            pools.top_k,
            pools.top_p,
            pools.seed,
            ws.kernel_ws.markov_embed,
            ws.kernel_ws.probs,
            ws.kernel_ws.partial_max,
            *(ws.kernel_ws.draw_stats or ()),
            ws.kernel_ws.top_ks,
            ws.topk_topp_ws,
        ],
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.parametrize(
    "check",
    [
        "_check_sonic_dspark_sampled_drafting_on_cuda",
        "_check_flashinfer_block_dspark_sampled_drafting_on_cuda",
    ],
)
@pytest.mark.parametrize("prefill_only", [False, True])
def test_fixed_width_dspark_sampled_drafting_survives_sleep_with_zero_ordinary_bytes(
    check,
    prefill_only,
):
    """A fixed-width verifier's bound DSpark workspace survives weight sleep.

    Each check runs in a memory-saver subprocess: Sonic token-wise and
    flashinfer block verification bind the drafter, then three release/resume
    cycles leave zero ordinary allocator bytes and keep addresses and data.
    """
    memory_saver = pytest.importorskip("torch_memory_saver")
    command = (
        f"from test.runtime.test_torch_memory_saver_adapter import {check}; "
        f"{check}(prefill_only={prefill_only})"
    )
    with memory_saver.configure_subprocess():
        subprocess.run(
            [sys.executable, "-c", command],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )


def _check_sonic_dspark_sampled_drafting_on_cuda(*, prefill_only: bool):
    """Check Sonic + DSpark sampled workspace and pools survive release."""
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    states, sampler, ws = _bind_sampled_dspark_drafter(
        saver,
        SonicSamplingBackend,
        sampling_stream="per-request",
        prefill_only=prefill_only,
    )
    vocab = states.draft_probs.shape[-1]
    assert sampler._proposal_top_k is not None
    states.draft_probs[2, 1, :] = torch.arange(vocab, device="cuda") / vocab
    sampler._proposal_top_k[2] = 64
    ws.kernel_ws.probs[0, :vocab].fill_(0.25)
    for tensor in ws.kernel_ws.draw_stats or ():
        tensor.fill_(5)
    _assert_weights_release_keeps(
        saver,
        [
            states.draft_probs,
            sampler._proposal_top_k,
            sampler.state.temperature,
            ws.kernel_ws.markov_embed,
            ws.kernel_ws.probs,
            ws.kernel_ws.partial_max,
            *(ws.kernel_ws.draw_stats or ()),
            ws.kernel_ws.top_ks,
            ws.topk_topp_ws,
        ],
    )


def _build_dspark_adaptive_budget_drafter(saver):
    """Build a memory-saver-backed DeepseekV41DSpark drafter for CUDA tests."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.utils.env import global_server_args_dict

    vocab, pool_rows, width, steps, max_bs = 64, 8, 6, 5, 4
    mapping = Mapping(rank=0, world_size=1)
    draft_model = SimpleNamespace(
        mapping=mapping,
        model=SimpleNamespace(
            block_size=steps,
            target_layer_ids=(0,),
            hidden_size=128,
            aux_stream=None,
            markov_projection=SimpleNamespace(num_embeddings_per_partition=vocab),
            embed_tokens=SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16)),
        ),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
        patch.setitem(global_server_args_dict, "dsv41_dspark_min_batch_size", 2)
        with saver.named_region("runtime_states"):
            states = RuntimeStates(
                req_pool_size=pool_rows,
                input_vocab_size=vocab,
                vocab_size=vocab,
                output_length=width,
                device="cuda",
            )
            ib = InputBuffers(
                max_bs=max_bs,
                max_num_tokens=max_bs * width,
                state_write_padding_pool_index=pool_rows,
                device="cuda",
            )
            drafter = DeepseekV41DSpark(
                spec_num_tokens=width,
                spec_num_steps=steps,
                draft_model_runner=SimpleNamespace(model=draft_model, device="cuda"),
                attn_backend=None,
                token_to_kv_pool=None,
                runtime_states=states,
                input_buffers=ib,
                vocab_size=vocab,
            )
            drafter.bind_memory_saver_adapter(saver)

    drafter.dp_local_graph = True
    drafter.verify_graph_token_step = 4
    drafter._verify_cache_initialized = True
    ib.req_pool_indices_buf[:max_bs].copy_(
        torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
    )
    ib.seq_lens_buf[:max_bs].fill_(128)
    drafter.next_tokens_buf.copy_(
        torch.arange(max_bs * width, dtype=torch.int32, device="cuda").view(
            max_bs, width
        )
    )
    drafter.start_pos_buf.copy_(torch.arange(max_bs, dtype=torch.int64, device="cuda"))
    drafter.confidence_scores[1] = 8.0
    drafter.confidence_scores[2:5] = -8.0
    return drafter


def _assert_sleep_cycle_zero_ordinary_bytes(saver, snapshots):
    """Release graph scratch and weights, then verify the persistent tensors."""
    import gc

    torch.cuda.synchronize()
    saver.pause(tag="cuda_graph")
    saver.pause(tag="weights")
    try:
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
    finally:
        saver.resume(tag="weights")
        saver.resume(tag="cuda_graph")
    for tensor, pointer, reference in snapshots:
        assert tensor.data_ptr() == pointer
        torch.testing.assert_close(tensor.cpu(), reference, rtol=0, atol=0)


@torch.inference_mode()
def _check_sparse_index_workspace_on_cuda():
    from functools import partial

    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.workspace import register_workspace_region

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    rows, pages, blocks = 4, 32, 128
    torch.manual_seed(720)
    with saver.named_region("executor_inputs"):
        query = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        weights = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)
        table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(rows, 1)
        lengths = torch.full((rows,), pages * 64, device="cuda", dtype=torch.int32)
        candidates = torch.arange(blocks, device="cuda", dtype=torch.int32).repeat(
            rows, 1
        )
        # Native sparse scoring needs a 512-byte-aligned page stride.
        data = torch.zeros(pages, 4608, device="cuda", dtype=torch.uint8)
        data[:, :4096].random_(0, 256)
        data[:, 4096:4352].random_(122, 126)
        cache = data.as_strided((pages, 64, 68), (4608, 68, 1))
    inputs = (query, weights, cache, table, lengths, candidates)

    def select():
        return dsv41.index_topk(
            *inputs, 512, 0, 8, rows, 256, None, None, solution="deep_gemm"
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        select()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            captured = select()
    pointers = [t.data_ptr() for t in captured]
    for cycle in range(2):
        # First use another stream after resume to exercise lazy allocation.
        eager = stream if cycle == 0 else torch.cuda.Stream()
        eager.wait_stream(stream)
        with torch.cuda.stream(eager):
            query.normal_()
            lengths[0] = 9 + cycle
            expected = [t.cpu() for t in select()]
        assert expected[1][0].item() == 9 + cycle
        snapshots = [(t, t.data_ptr(), t.cpu()) for t in inputs]
        _assert_sleep_cycle_zero_ordinary_bytes(saver, snapshots)
        assert [t.data_ptr() for t in captured] == pointers
        with torch.cuda.stream(stream):
            graph.replay()
            actual = [t.cpu() for t in captured]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sparse_index_workspace_survives_release_and_lazy_allocation():
    from tokenspeed_kernel.ops.attention.dsv41.deep_gemm import (
        is_native_indexer_available,
    )
    from tokenspeed_kernel.thirdparty.deep_select import is_deep_select_available

    if not is_native_indexer_available() or not is_deep_select_available():
        pytest.skip("requires Blackwell sparse MQA and DeepSelect")
    _run_with_cuda_memory_saver(_check_sparse_index_workspace_on_cuda, timeout=300)


def _check_dspark_adaptive_budget_buffers_on_cuda():
    """Keep DSpark persistent and lazy calibration buffers out of (0, 0)."""
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        VerifyCalibration,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    drafter = _build_dspark_adaptive_budget_drafter(saver)

    stream = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    drafter.capture_round_graphs(4, stream=stream, pool=pool)
    drafter.install_verify_calibration(
        (VerifyCalibration(4, 1, 8192, 6, 100.0, ((12, 1.0),), 8),),
        policy_ms=0.0,
    )
    buffers = drafter._verify_budget_buffers[4]
    buffers.scores.fill_(1.25)
    buffers.counts.fill_(2)
    buffers.valid.fill_(True)
    buffers.device_decision.copy_(
        torch.tensor([12, 1, 8192], dtype=torch.int32, device="cuda")
    )
    retained = [
        drafter.next_tokens_buf,
        drafter.start_pos_buf,
        drafter.confidence_scores,
        drafter._verify_rows,
        drafter._verify_indptr,
        drafter._verify_live_rows,
        drafter.confidence_features,
        buffers.scores,
        buffers.counts,
        buffers.valid,
        buffers.packet,
        buffers.device_decision,
        buffers.device_cal.ranges,
        buffers.device_cal.native_ms,
        buffers.device_cal.capacities,
        buffers.device_cal.step_ms,
    ]
    snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
    for _ in range(3):
        _assert_sleep_cycle_zero_ordinary_bytes(saver, snapshots)

    # Post-resume execution and calibration replacement keep (0, 0) empty too.
    drafter.install_verify_calibration(
        (
            VerifyCalibration(4, 1, 8192, 6, 100.0, ((12, 1.0),), 8),
            VerifyCalibration(4, 8193, 16384, 6, 100.0, ((16, 1.0),), 8),
        ),
        policy_ms=0.0,
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=4,
        num_extends=0,
        input_num_tokens=24,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 4, 6),
    )
    drafter.prepare_request_state([101, 102, 103, 104], [1, 2, 3, 4], num_extends=0)
    drafter.confidence_scores[1] = 8.0
    drafter.confidence_scores[2:5] = -8.0
    drafter.finish_round(ctx, graph_bs=4)
    torch.cuda.synchronize()
    # finish_round retires step-level request state before the next prepare.
    drafter.prepare_request_state([101, 102, 103, 104], [1, 2, 3, 4], num_extends=0)
    assert (
        drafter.prepare_decode_graph_token_layout(ctx, actual_bs=4, padded_bs=4) == 12
    )
    post_resume_snapshots = [
        (t, t.data_ptr(), t.cpu())
        for t in (
            buffers.device_cal.ranges,
            buffers.device_cal.native_ms,
            buffers.device_cal.capacities,
            buffers.device_cal.step_ms,
        )
    ]
    _assert_sleep_cycle_zero_ordinary_bytes(saver, post_resume_snapshots)
    drafter._verify_budget_graphs.clear()
    drafter.release_round_graphs()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_dspark_adaptive_budget_buffers_survive_sleep_with_zero_ordinary_bytes():
    """Verify DSpark budget buffers stay in named regions across sleep."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_torch_memory_saver_adapter import "
                "_check_dspark_adaptive_budget_buffers_on_cuda; "
                "_check_dspark_adaptive_budget_buffers_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )


def _check_qsa_rowtile_prefill_on_cuda():
    from tokenspeed_kernel.ops.attention.qsa._cute_dsl.rowtile_prefill import (
        cute_dsl_qsa_rowtile_prefill,
    )

    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("executor_inputs"):
        q = torch.zeros((25, 24, 256), device="cuda", dtype=torch.bfloat16)
        kv = torch.full((48, 2, 256), 2, device="cuda", dtype=torch.float8_e4m3fn)
        blocks = torch.zeros((25, 1), dtype=torch.int32, device="cuda")
        positions = torch.arange(25, dtype=torch.int32, device="cuda")
        pages = torch.tensor([[2, 1]], device="cuda", dtype=torch.int32)
        out = torch.empty_like(q)
        cu_q = torch.zeros(2, dtype=torch.int32, device="cuda")
        seq_lens = torch.empty(1, dtype=torch.int32, device="cuda")

    def forward(rows):
        cu_q[1] = rows
        seq_lens.fill_(rows)
        result = cute_dsl_qsa_rowtile_prefill(
            q[:rows],
            kv,
            kv,
            blocks[:rows],
            positions[:rows],
            pages,
            cu_q,
            seq_lens=seq_lens,
            host_seq_lens=(rows,),
            extend_lens=(rows,),
            page_size=16,
            scale=1 / 16,
            out=out[:rows],
        )
        assert result.data_ptr() == out.data_ptr()
        assert (result.cpu() == 2).all()

    for rows in (7, 25):
        forward(rows)
        live = (
            q,
            kv.view(torch.uint8),
            blocks,
            positions,
            pages,
            cu_q,
            seq_lens,
            out[:rows],
        )
        snapshots = [(value, value.data_ptr(), value.cpu()) for value in live]
        _assert_sleep_cycle_zero_ordinary_bytes(saver, snapshots)
        forward(rows)


def test_qsa_rowtile_prefill_survives_sleep_and_growth():
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    if not torch.cuda.is_available() or current_platform().arch_version != ArchVersion(
        10, 7
    ):
        pytest.skip("requires SM107 and CUDA VMM memory-saver hooks")
    _run_with_cuda_memory_saver(_check_qsa_rowtile_prefill_on_cuda, timeout=300)


@torch.inference_mode()
def _check_deferred_qsa_slots_on_cuda():
    """Check that the next forward retires the previous layer's physical slots.

    Ordinary allocator bytes return to zero across sleep and resume, and slot
    expansion still produces the expected indices after the row count grows.
    """
    from dataclasses import replace
    from test.runtime.cache_pool_test_utils import make_qsa_pool_for_layers
    from test.runtime.test_qwen4_exp import _qsa_config

    from tokenspeed_kernel.ops.attention.qsa.triton import qwen4_exp_qsa_selected_slots

    from tokenspeed.runtime.configs.model_config import AttentionArch
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.qsa.metadata import QSASelection
    from tokenspeed.runtime.layers.attention.qsa.slot_expansion import (
        physical_slots,
        slots_for_attention,
    )
    from tokenspeed.runtime.layers.attention.registry import create_paged_router

    pool = make_qsa_pool_for_layers(
        device="cuda",
        layer_ids=(0,),
        field_layer_offset=0,
        num_layers=1,
        num_lcm_blocks=3,
        kv_head_dim=8,
        enable_memory_saver=True,
    )
    saver = pool.arena.memory_saver_adapter
    config = replace(_qsa_config(kernel_page_size=64, max_bs=1, spec=1), device="cuda")
    with saver.named_region("attention_state"):
        router = create_paged_router(config, AttentionArch.MHA, backend_name="qsa")
        router.set_cache_pool(pool)
        router.init_cuda_graph_state(1)
    with saver.named_region("executor_inputs"):
        blocks = torch.zeros((2304, 1), dtype=torch.int32, device="cuda")
        owners = torch.zeros_like(blocks[:, 0])
        positions = torch.full_like(owners, 7)
        complete = torch.full_like(owners, 2)
        table = torch.ones((1, 1), dtype=torch.int32, device="cuda")
        active = torch.ones(1, dtype=torch.int32, device="cuda")

    def check_slots(rows, page):
        table.fill_(page)
        chosen = blocks[:rows]
        slots = slots_for_attention(
            chosen,
            complete[:rows],
            positions[:rows],
            owners[:rows],
            table,
            64,
            4,
            4,
            enable_pdl=False,
            defer_slots=True,
            expand=qwen4_exp_qsa_selected_slots,
        )
        router.sparse_topk.qsa_selection = QSASelection(slots, chosen, 4)
        physical = physical_slots(slots)
        expected = torch.tensor([64 * page + i for i in range(4)] + [-1] * 3)
        torch.testing.assert_close(
            physical.cpu(), expected.int().expand(rows, -1), rtol=0, atol=0
        )
        return weakref.ref(physical)

    def next_forward():
        router.refresh_decode_metadata(
            1,
            1,
            active,
            active,
            forward_mode=ForwardMode.DECODE,
            block_tables={group: table for group in router.leaves},
        )

    for rows, page in ((2048, 1), (2304, 2)):
        cached = check_slots(rows, page)
        assert cached() is not None
        # The ordinary next-forward refresh retires the previous layer's selection.
        next_forward()
        assert cached() is None
        snapshots = [
            (t, t.data_ptr(), t.cpu())
            for t in (blocks, owners, positions, complete, table)
        ]
        _assert_sleep_cycle_zero_ordinary_bytes(saver, snapshots)
        cached = check_slots(rows, page)
        next_forward()
        assert cached() is None


def test_deferred_qsa_slots_survive_sleep_and_new_forward():
    from tokenspeed_kernel.platform import ArchVersion, current_platform

    if not torch.cuda.is_available() or current_platform().arch_version != ArchVersion(
        10, 7
    ):
        pytest.skip("requires SM107 and CUDA VMM memory-saver hooks")
    _run_with_cuda_memory_saver(_check_deferred_qsa_slots_on_cuda, timeout=300)


def _projection_ctx(rows, *, num_extends, num_decodes):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    bs = num_extends + num_decodes
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=num_extends,
        input_num_tokens=rows,
        forward_mode=ForwardMode.from_num_extends(num_extends, bs),
        output_layout=ForwardOutputLayout(num_extends, num_extends, num_decodes, 1),
    )


def _check_cublaslt_projection_on_cuda():
    from functools import partial

    from tokenspeed_kernel.ops.gemm.cublaslt import gdn_projection_warmup
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.configs.qwen3_5_config import Qwen3_5TextConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.qwen3_5 import Qwen3_5GatedDeltaNet

    torch.cuda.set_device(0)
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    region = partial(saver.named_region, "workspace")
    register_workspace_region(region)
    with region():
        config = Qwen3_5TextConfig(
            hidden_size=2560,
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
        )
        config.dtype = torch.bfloat16
        gdn = Qwen3_5GatedDeltaNet(
            config, Mapping(rank=0, world_size=1), 0, enable_fp8_attn_proj=False
        ).to(device="cuda", dtype=torch.bfloat16)
        weight = gdn.in_proj_qkvzba.weight
        weight.detach().zero_().diagonal().fill_(1)
        x = torch.randn((160, 2560), device="cuda", dtype=weight.dtype)
    ctx = _projection_ctx(len(x), num_extends=0, num_decodes=len(x))
    pointers = (weight.data_ptr(), x.data_ptr())
    expected = x.cpu()
    with torch.no_grad(), kernel_warmup(enabled=True), gdn_projection_warmup([160]):
        gdn._forward_input_proj(x, None, ctx)
    assert {r[1] for r in torch.cuda.tunable.get_results()} == {
        "tn_16480_160_2560_ld_2560_2560_16480"
    }
    for _ in range(2):
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert _ordinary_cuda_bytes() == 0
        saver.resume(tag="weights")
        assert (weight.data_ptr(), x.data_ptr()) == pointers
        with torch.no_grad():
            main, ba = (part.cpu() for part in gdn._forward_input_proj(x, None, ctx))
        assert torch.equal(main[:, :2560], expected)
        assert torch.count_nonzero(main[:, 2560:]) == torch.count_nonzero(ba) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires SM107 cuBLASLt and CUDA VMM memory-saver hooks",
)
def test_tuned_projection_survives_repeated_memory_release(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_CUBLASLT_TUNED", "1")
    _run_with_cuda_memory_saver(_check_cublaslt_projection_on_cuda)


def _prepare_fp8_prefill_target(target):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    target.post_quant_warmup()
    assert target.weight_update_rejection(distributed=False) is None
    target.model.config.enable_fp8_prefill = True
    for key, value, error in (
        ("numerics", "rl-bitwise", "auto numerics"),
        ("batch_invariant_collectives", True, "--batch-invariant-collectives"),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(global_server_args_dict, key, value)
            with pytest.raises(ValueError, match=error):
                target.post_quant_warmup()
    target.post_quant_warmup()
    for distributed in (False, True):
        reason = target.weight_update_rejection(distributed=distributed)
        assert reason and "FP8 prefill" in reason


@torch.inference_mode()
def _check_fp8_prefill_on_cuda():
    import importlib.util

    from tokenspeed_kernel.ops.quantization.triton import _fp8_token_quantize_kernel
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.platform import pdl_enabled

    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.qwen4_exp import Qwen4ExpForCausalLM

    torch.cuda.set_device(0)
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    config = Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=2560,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        layer_types=["linear_attention", "full_attention"],
    )
    with (
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
        saver.region(tag="weights", enable_cpu_backup=True),
    ):
        target = Qwen4ExpForCausalLM(config, Mapping(rank=0, world_size=1))
        first, attn = target.model.layers
        gdn = first.linear_attn
        weights = (gdn.in_proj_qkvzba.weight, attn.qkv_proj.weight)
        # Single nonzero per output, with different magnitudes per channel.
        for weight in weights:
            n, k = weight.shape
            i = torch.arange(n)
            weight.zero_()[i, i % k] = (i % 7 + 1).to(weight.dtype)

        _prepare_fp8_prefill_target(target)
        x = torch.randint(-1, 2, (8208, config.hidden_size)).bfloat16()
        # This channel rounds to zero only on the dynamic FP8 path.
        x[:, 0] = 2**-20
        x[:, 1] = 1
        x.mul_(torch.arange(len(x)).remainder(5).add_(1)[:, None])

    retained = [x]
    for owner, weight in zip((gdn, attn), weights, strict=True):
        projection = owner.prefill_input.project
        retained.extend([weight, projection.weight.view(torch.uint8), projection.scale])

    def check(ctx, *, fp8):
        rows = ctx.input_num_tokens
        qkvz, ba = gdn._forward_input_proj(x[:rows], None, ctx)
        q, _, v, _ = attn._project_attention_input(x[:rows], ctx)
        # The first head starts at channel zero. The tails land in BA and V.
        head = x[:rows, :64] * (torch.arange(64, device=x.device) % 7 + 1)
        if fp8:
            head[:, 0] = 0
        for result in (qkvz, q[:, 0]):
            torch.testing.assert_close(result[:, :64], head, rtol=0, atol=0)
        for result, weight in zip((ba, v), weights, strict=True):
            cols = torch.arange(len(weight) - 64, len(weight), device=x.device)
            tail = x[:rows, cols % x.shape[1]] * (cols % 7 + 1)
            torch.testing.assert_close(result[:, -64:], tail, rtol=0, atol=0)

    check(_projection_ctx(8192, num_extends=1, num_decodes=0), fp8=False)
    check(_projection_ctx(8193, num_extends=1, num_decodes=1), fp8=False)
    check(_projection_ctx(8193, num_extends=0, num_decodes=8193), fp8=False)

    path = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    # Startup warms FP8 but keeps the regular projection visible to tuning.
    dummy = _projection_ctx(8208, num_extends=1, num_decodes=0)
    dummy.is_prefill_graph_dummy = True
    pdl_enabled(False)
    with kernel_warmup(enabled=True):
        check(dummy, fp8=False)
    with helpers.assert_no_triton_compile(_fp8_token_quantize_kernel):
        check(_projection_ctx(8193, num_extends=1, num_decodes=0), fp8=True)
    # DeviceHandle drains the BF16 projections' cuBLAS workspace before sleep.
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    _assert_weights_release_keeps(saver, retained)
    pdl_enabled(True)
    check(_projection_ctx(8208, num_extends=1, num_decodes=0), fp8=True)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3), (10, 7)},
    reason="requires FlashInfer FP8 linear and CUDA VMM memory-saver hooks",
)
def test_fp8_prefill_survives_repeated_memory_release():
    _run_with_cuda_memory_saver(_check_fp8_prefill_on_cuda, timeout=300)


def _check_kimi_throwaway_format_on_cuda(index_format):
    import os

    from tokenspeed_kernel.ops.attention.dsa import (
        current_dsa_prefill_workspaces,
        dsa_prefill_topk,
        dsa_prefill_workspaces,
    )
    from tokenspeed_kernel.ops.tuning import kernel_warmup, set_autotune_max_num_tokens

    from tokenspeed.runtime.execution.workspace import WorkspacePool
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict["enable_memory_saver"] = True
    pool = WorkspacePool("cuda", initial_nbytes=256 << 20)
    pool.freeze()
    scratch = (pool, torch.cuda.current_stream())
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    mxfp4 = index_format == "mxfp4"
    width = 64 if mxfp4 else 128
    cases = (
        (128, 4096),
        (257, 8192),
        (1024, 131072),
        (1024, 262144),
        (1024, 524288),
        (16384, 131072),
        (24576, 1048576),
    )
    if mxfp4:
        cases += ((3073, 524288),)
    for rows, keys in cases:
        packed = rows == 3073
        lengths = None
        if packed:
            lengths = torch.arange(rows, dtype=torch.int32) % 1537 + 1
        with saver.named_region("runtime_states"):
            q = torch.zeros(
                (rows, 32, width),
                dtype=torch.uint8 if mxfp4 else torch.bfloat16,
                device="cuda",
            )
            qs = (
                torch.full((rows, 32), 0x7F7F7F7F, dtype=torch.int32, device="cuda")
                if mxfp4
                else None
            )
            weights = torch.ones((rows, 32), device="cuda")
            slots = torch.arange(keys, dtype=torch.int64, device="cuda")
            plane = torch.zeros(
                (keys // 64, 64 * (width + 4)), dtype=torch.uint8, device="cuda"
            )
            plane[:, 64 * width :].fill_(127)
            starts = torch.arange(rows, dtype=torch.int32, device="cuda")
            ends = starts + 2048
            if packed:
                starts = (starts // 1537) * 131072
                ends = starts + lengths.cuda()
            out = torch.empty((rows, 2048), dtype=torch.int32, device="cuda")
            lens = torch.empty_like(starts)

        def score(count, key_count):
            dsa_prefill_topk(
                q[:count],
                weights[:count],
                slots[:key_count],
                starts[:count],
                ends[:count],
                topk=2048,
                candidate_lens_cpu=lengths,
                logits_dtype=torch.bfloat16 if mxfp4 else torch.float32,
                q_scales=None if qs is None else qs[:count],
                index_k_format=index_format,
                softmax_scale=1.0,
                batch_invariant=False,
                index_k_cache=plane.view(-1, width + 4),
                page_size=64,
                solution="flashinfer_throwaway",
                slot_order="selection",
                override=(
                    "flashinfer_throwaway_dsa_prefill_topk_mxfp4"
                    if mxfp4
                    else "flashinfer_throwaway_dsa_prefill_topk"
                ),
                out=out[:count],
                lens_out=lens[:count],
            )

        expected = torch.arange(2048, dtype=torch.int32).expand(rows, -1)
        if packed:
            expected = (
                torch.where(expected < lengths[:, None], expected, -1).sort(1).values
            )
        set_autotune_max_num_tokens(rows)
        # Grow from the warmed small tile into the long-context arena at runtime.
        with kernel_warmup(enabled=rows <= 257):
            with dsa_prefill_workspaces(enabled=True, scratch=scratch):
                if rows == 257:
                    score(127, 4096)
                score(rows, keys)
                pool.allocate(((1 << 20,), torch.int32))[0].fill_(17)
                if rows == 257:
                    score(127, 4096)
                score(rows, keys)
                stream = torch.cuda.current_stream()
                owner = current_dsa_prefill_workspaces()[(q.device, stream.cuda_stream)]
                assert (owner.storage.padding is None) == (rows != 257 and not packed)
                assert owner.storage.pool is pool
                assert owner.plan._candidate_arena.data_ptr() == owner.storage.pointer
                use_prims = (
                    os.environ.get("TOKENSPEED_THROWAWAY_PRIMSTS") == "1"
                    and rows >= 1024
                    and (
                        keys == 131072 or keys > 262144
                        if mxfp4
                        else 65536 <= keys <= 262144
                    )
                )
                assert owner.plan.resolved_backend == (
                    "primsts" if use_prims else "cutedsl"
                )
                del owner
        saved = [(t, t.data_ptr(), t.cpu()) for t in (q, weights, plane, out, lens)]
        if qs is not None:
            saved.append((qs, qs.data_ptr(), qs.cpu()))
        for _ in range(2):
            _assert_sleep_cycle_zero_ordinary_bytes(saver, saved)
            out.fill_(-2)
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            with dsa_prefill_workspaces(enabled=True, scratch=scratch):
                if rows == 257:
                    score(127, 4096)
                score(rows, keys)
                pool.allocate(((1 << 20,), torch.int32))[0].fill_(17)
                if rows == 257:
                    score(127, 4096)
                score(rows, keys)
            if rows >= 16384:
                # With a 512 MiB logits budget the last two dense
                # chunks overlap. Even the smaller of our two cases
                # holds at least 1,016 MiB of logits during that call.
                peak = torch.cuda.max_memory_allocated() - before
                assert peak <= 1016 << 20
            torch.testing.assert_close(
                out.cpu().sort(1).values, expected, rtol=0, atol=0
            )
            if packed:
                torch.testing.assert_close(lens.cpu(), lengths)
            else:
                assert (lens.cpu() == 2048).all()


def _check_kimi_throwaway_prefill_on_cuda():
    _check_kimi_throwaway_format_on_cuda("fp8_scaled")


def _check_kimi_mxfp4_throwaway_prefill_on_cuda():
    _check_kimi_throwaway_format_on_cuda("mxfp4")


def _check_kimi_throwaway_decode_on_cuda():
    from tokenspeed_kernel.ops.attention.dsa import (
        DSADecodeTopKConfig,
        dsa_decode_topk,
        dsa_plan,
    )

    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict["enable_memory_saver"] = True
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    for batch, pages in ((2, 1024), (16, 2048), (32, 4096)):
        rows = batch * 6
        with saver.named_region("runtime_states"):
            q = torch.full((rows, 32, 64), 0x22, device="cuda", dtype=torch.uint8)
            scales = torch.full(
                (rows, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32
            )
            weights = torch.ones((rows, 32), device="cuda", dtype=torch.bfloat16)
            cache = torch.zeros((pages, 4352), device="cuda", dtype=torch.uint8)
            cache[:32, :4096].fill_(0x22)
            cache[:, 4096:].fill_(127)
            table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(
                batch, 1
            )
            lengths = table.new_full((batch,), pages * 64)
            out = table.new_empty((rows, 2048))
            lens = table.new_empty((rows,))

            causal = lengths[:, None] + lengths.new_tensor(range(-5, 1))
            config = DSADecodeTopKConfig(
                page_size=64,
                index_heads=32,
                head_dim=128,
                topk=2048,
                q_dtype=torch.uint8,
                weights_dtype=torch.bfloat16,
                logits_dtype=torch.bfloat16,
                slot_order="selection",
                batch_invariant=False,
                forced_initial_local=False,
                topk_layout="global_slots",
                index_k_format="mxfp4",
                index_k_layout="packed",
            )
            plan = dsa_plan(
                config=config, seq_lens_2d=causal, solution="cuda_throwaway"
            )

        def run():
            dsa_decode_topk(
                q,
                weights,
                lengths,
                table,
                softmax_scale=1.0,
                index_k_cache=cache.view(-1, 68),
                q_scales=scales,
                plan=plan,
                seq_lens_2d=causal,
                out=out,
                lens_out=lens,
            )
            assert (lens == 2048).all()
            expected = torch.arange(2048, dtype=torch.int32).expand(rows, -1)
            torch.testing.assert_close(out.cpu().sort().values, expected)

        run()
        saved = [
            (v, v.data_ptr(), v.cpu())
            for v in (
                q,
                scales,
                weights,
                cache,
                table,
                lengths,
                causal,
                plan.schedule,
                out,
                lens,
            )
        ]
        for _ in range(2):
            _assert_sleep_cycle_zero_ordinary_bytes(saver, saved)
            dsa_plan(
                config=config, seq_lens_2d=causal, solution="cuda_throwaway", out=plan
            )
            out.fill_(-1)
            run()
            saved[-2] = (out, out.data_ptr(), out.cpu())
        del saved


@pytest.mark.parametrize(
    "check",
    [
        _check_kimi_throwaway_prefill_on_cuda,
        _check_kimi_mxfp4_throwaway_prefill_on_cuda,
        _check_kimi_throwaway_decode_on_cuda,
    ],
)
def test_kimi_throwaway_survives_sleep_and_growth(check):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {
        (10, 0),
        (10, 3),
    }:
        pytest.skip("requires Blackwell selective MQA and CUDA VMM")
    _run_with_cuda_memory_saver(check, timeout=300)


@torch.inference_mode()
def _check_flashinfer_deferred_verify_on_cuda() -> None:
    """Verify captured deferred verify leaves zero ordinary bytes on sleep."""
    from tokenspeed_kernel.ops.sampling.cuda import fused_topk_topp_available
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    assert fused_topk_topp_available
    global_server_args_dict.update(
        numerics="auto",
        enable_memory_saver=True,
        speculative_rejection_sample_method="standard",
    )
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    vocab, rows, width, pool = 65536, 2, 3, 6
    try:
        with saver.named_region("runtime_states"):
            backend = FlashInferSamplingBackend(
                SamplingBackendConfig(
                    synthetic_acceptance_length=None,
                    sampling_stream="per-request",
                    logprob_order="torch",
                    enable_packed_verify=False,
                    max_bs=rows,
                    max_draft_tokens_per_req=width,
                    max_req_pool_size=pool,
                    vocab_size=vocab,
                    device="cuda",
                )
            )
            gen = torch.Generator(device="cuda").manual_seed(313)
            logits = torch.randn(
                (rows * width, vocab), device="cuda", generator=gen
            ).bfloat16()
            draft_probs = torch.softmax(
                torch.randn((pool + 1, width, vocab), device="cuda", generator=gen),
                dim=-1,
            )
            candidates = torch.randint(
                0, vocab, (rows, width), dtype=torch.int32, device="cuda", generator=gen
            )
            slots = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
            frontier = torch.arange(pool + 1, dtype=torch.int32, device="cuda") * 13
        params = [
            SamplingParams(temperature=0.9, top_k=-1, top_p=1.0, seed=401),
            SamplingParams(temperature=0.9, top_k=32, top_p=0.9, seed=402),
        ]
        for idx, param in enumerate(params):
            param.verify(vocab)
            param.resolve_seed(f"deferred-verify-{idx}")
            param.normalize(None)
        backend.prepare_step([401, 402], [1, 2], params, num_tokens_per_req=width)
        info = SamplingBatchInfo(
            req_pool_indices=slots,
            valid_cache_lengths=frontier,
            vocab_size=vocab,
            device="cuda",
            draft_probs=draft_probs,
        )

        def run_verify() -> tuple[torch.Tensor, torch.Tensor]:
            return backend.verify(
                LogitsProcessorOutput(next_token_logits=logits),
                info,
                candidates,
                tree=None,
            )

        assert backend._uses_fused_filter(logits)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_verify()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            g_predict, g_lengths = run_verify()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        want_predict = g_predict.cpu().clone()
        want_lengths = g_lengths.cpu().clone()
        snapshots = [
            (tensor, tensor.data_ptr(), tensor.cpu())
            for tensor in (logits, draft_probs, candidates, slots, frontier)
        ]

        for _ in range(3):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0, _ordinary_cuda_bytes()
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            for tensor, address, contents in snapshots:
                assert tensor.data_ptr() == address
                assert torch.equal(tensor.cpu(), contents)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.equal(g_predict.cpu(), want_predict)
            assert torch.equal(g_lengths.cpu(), want_lengths)
        graph.reset()
    finally:
        register_workspace_region(None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_flashinfer_deferred_verify_survives_sleep_with_zero_ordinary_bytes() -> None:
    _run_with_cuda_memory_saver(_check_flashinfer_deferred_verify_on_cuda, timeout=90)


def _check_deepinfer_verify_on_cuda() -> None:
    """Verify captured DeepInfer decode verify and mapped proposals leave zero ordinary bytes on sleep."""
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.deepinfer import (
        DeepInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict.update(
        numerics="auto",
        enable_memory_saver=True,
        speculative_rejection_sample_method="standard",
    )
    saver = adapter.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    vocab, rows, width, pool = 65536, 2, 3, 6
    try:
        with saver.named_region("runtime_states"):
            backend = DeepInferSamplingBackend(
                SamplingBackendConfig(
                    synthetic_acceptance_length=None,
                    sampling_stream="per-request",
                    logprob_order="torch",
                    enable_packed_verify=False,
                    disaggregation_mode="decode",
                    max_bs=rows,
                    max_draft_tokens_per_req=width,
                    max_req_pool_size=pool,
                    vocab_size=vocab,
                    device="cuda",
                )
            )
            states = RuntimeStates(pool, vocab, vocab, width, device="cuda")
            states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
            buffers = InputBuffers(rows, rows * width, pool, device="cuda")
            gen = torch.Generator(device="cuda").manual_seed(313)
            logits = torch.randn(
                (rows * width, vocab), device="cuda", generator=gen
            ).bfloat16()
            vocab_map = torch.tensor([3, 17, 1024, vocab - 1], device="cuda")
            sampler = backend.create_draft_sampler(
                runtime_states=states,
                input_buffers=buffers,
                spec_num_tokens=width,
                vocab_map=vocab_map,
            )
            draft_logits = torch.randn(
                (width - 1, rows, vocab_map.numel()), device="cuda", generator=gen
            )
            draft_out = torch.empty((rows, width - 1), dtype=torch.int32, device="cuda")
            accept_lengths = torch.ones((rows,), dtype=torch.int32, device="cuda")
            candidates = torch.randint(
                0, vocab, (rows, width), dtype=torch.int32, device="cuda", generator=gen
            )
            slots = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
            buffers.req_pool_indices_buf[:rows].copy_(slots)
            buffers.state_write_req_pool_indices_buf[:rows].copy_(slots)
            frontier = torch.arange(pool + 1, dtype=torch.int32, device="cuda") * 13
            states.valid_cache_lengths.copy_(frontier)
        assert backend._pending_remote_anchor is not None
        params = [
            SamplingParams(temperature=0.9, top_k=-1, top_p=1.0, seed=401),
            SamplingParams(temperature=0.9, top_k=32, top_p=0.9, seed=402),
            SamplingParams(temperature=0.9, top_k=-1, top_p=1.0, seed=403),
        ]
        for idx, param in enumerate(params):
            param.verify(vocab)
            param.resolve_seed(f"deferred-verify-{idx}")
            param.normalize(None)
        backend.prepare_step([403], [4], [params[2]], num_tokens_per_req=width)
        backend.prepare_step([401, 402], [1, 2], params[:2], num_tokens_per_req=width)
        info = SamplingBatchInfo(
            req_pool_indices=slots,
            valid_cache_lengths=frontier,
            vocab_size=vocab,
            device="cuda",
            draft_probs=states.draft_probs,
        )

        def run_verify() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sampler.prepare_round(accept_lengths, num_extends=0)
            sampler.propose(draft_logits, step=0, out=draft_out)
            candidates[:, 1:].copy_(
                sampler._vocab_map[draft_out.long()].to(torch.int32)
            )
            predict, lengths = backend.verify(
                LogitsProcessorOutput(next_token_logits=logits),
                info,
                candidates,
                tree=None,
            )
            return draft_out, predict, lengths

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_verify()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            g_draft, g_predict, g_lengths = run_verify()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        want_draft = g_draft.cpu().clone()
        want_predict = g_predict.cpu().clone()
        want_lengths = g_lengths.cpu().clone()
        assert backend._pending_remote_anchor[4].item() == 1
        snapshots = [
            (tensor, tensor.data_ptr(), tensor.cpu())
            for tensor in (
                logits,
                draft_logits,
                states.draft_probs,
                candidates,
                slots,
                frontier,
                backend._pending_remote_anchor,
                sampler._vocab_map,
                sampler._inverse_map,
                sampler._positions,
            )
        ]

        for _ in range(3):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            assert _ordinary_cuda_bytes() == 0, _ordinary_cuda_bytes()
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            for tensor, address, contents in snapshots:
                assert tensor.data_ptr() == address
                assert torch.equal(tensor.cpu(), contents)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            assert torch.equal(g_draft.cpu(), want_draft)
            assert torch.equal(g_predict.cpu(), want_predict)
            assert torch.equal(g_lengths.cpu(), want_lengths)
        graph.reset()
    finally:
        register_workspace_region(None)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_deepinfer_verify_survives_sleep_with_zero_ordinary_bytes() -> None:
    """Captured DeepInfer verify leaves zero ordinary CUDA bytes on sleep."""
    _run_with_cuda_memory_saver(_check_deepinfer_verify_on_cuda, timeout=90)
