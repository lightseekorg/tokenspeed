"""Ascend NPU devices and the ACLSHMEM initialization of their multi-rank loads, on a host without an NPU."""

# pylint: disable=protected-access

import contextlib
from dataclasses import dataclass
from dataclasses import replace
import socket
import sys
import types
from unittest import mock

import pytest
import torch

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import control_link
from futuretensor._runtime import devices
from futuretensor._runtime import loading as loader_module
from futuretensor._runtime import npu_shmem

MIB = 1 << 20
GROUP = object()


class FakeStream:

    def synchronize(self):
        pass


class FakeNpu:
    """Stands in for torch.npu, which torch_npu adds to PyTorch. Devices 0 and 1 exist, and 1 is current."""

    def is_available(self):
        return True

    def current_device(self):
        return 1

    def current_stream(self, device):
        del device
        return FakeStream()

    @contextlib.contextmanager
    def device(self, device):
        if device.index > 1:
            raise RuntimeError("Invalid device id\nERR00002 PTA invalid value")
        yield


class FakeHcclBackend:
    """Has the abort of torch_npu's ProcessGroupHCCL, which has neither _comm_ptr() nor abort()."""

    def __init__(self):
        self.abort_reasons = []

    def abort_hccl_comm(self, reason):
        self.abort_reasons.append(reason)


class FakeHcclGroup:

    def __init__(self):
        self.backend = FakeHcclBackend()

    def _get_backend(self, device):
        del device
        return self.backend


class Exchange:
    """Replaces the collective of two ranks: the other rank sends ``peer_records`` in turn, or what this one sends."""

    def __init__(self, monkeypatch, rank, peer_records=None):
        self.sent = []
        self._rank = rank
        self._peer_records = None if peer_records is None else iter(peer_records)
        monkeypatch.setattr(npu_shmem, "collect_records", self._collect)

    def _collect(self, record, process_group, device):
        assert process_group is GROUP and device.type == "npu"
        self.sent.append(record)
        peer_record = record if self._peer_records is None else next(self._peer_records)
        return [peer_record, record] if self._rank else [record, peer_record]


@pytest.fixture(name="npu")
def npu_fixture(monkeypatch):
    """The device npu:0 of a PyTorch that has torch.npu, as after importing torch_npu."""
    torch.utils.rename_privateuse1_backend("npu")
    monkeypatch.setattr(torch, "npu", FakeNpu(), raising=False)
    return torch.device("npu:0")


@dataclass
class Buffer:
    addr: int
    length: int


@pytest.fixture(name="shmem")
def shmem_fixture(monkeypatch):
    """The calls made to a fake shmem package, in a process that has not initialized ACLSHMEM."""
    calls = []
    package, core = types.ModuleType("shmem"), types.ModuleType("shmem.core")
    package.core = core
    package.set_conf_store_tls = lambda enable, tls_info: calls.append(("set_conf_store_tls", enable, tls_info)) or 0
    core.get_unique_id = lambda: calls.append(("get_unique_id",)) or b"unique-id"
    core.init = lambda **arguments: calls.append(("init", arguments))
    core.calloc = lambda count, size: Buffer(128, count * size)
    core.buffer = lambda size: Buffer(256, size)
    monkeypatch.setattr(npu_shmem, "_failed", False)
    monkeypatch.setitem(sys.modules, "shmem", package)
    monkeypatch.setitem(sys.modules, "shmem.core", core)
    monkeypatch.setattr(npu_shmem, "_heap", None)
    monkeypatch.delenv(npu_shmem.HEAP_BYTES_ENV, raising=False)
    return calls


def test_every_rank_initializes_once_with_the_unique_id_of_rank_zero(monkeypatch, npu, shmem):

    def initialize(rank):
        return "init", dict(rank=rank, nranks=2, mem_size=66 * MIB, uid=b"unique-id", initializer_method="uid")

    rank_zero = Exchange(monkeypatch, rank=0)
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 64 * MIB)
    assert shmem == [("set_conf_store_tls", False, ""), ("get_unique_id",), initialize(0)]
    heap = npu_shmem._heap
    assert heap.domain == npu_shmem._domain_id(b"unique-id")
    assert heap.signals.length == 2 * npu_shmem.SIGNAL_WORD_BYTES
    assert heap.buffer.length >= 64 * MIB

    # A later load that fits the heap only agrees with the other rank that it does.
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 32 * MIB)
    assert npu_shmem._heap is heap and len(shmem) == 3

    # The other rank of the first load.
    del shmem[:]
    monkeypatch.setattr(npu_shmem, "_heap", None)
    Exchange(monkeypatch, rank=1, peer_records=rank_zero.sent)
    npu_shmem.ensure_initialized(GROUP, npu, 1, 2, 64 * MIB)
    assert shmem == [("set_conf_store_tls", False, ""), initialize(1)]


@pytest.mark.parametrize("world_size, override, heap_bytes", [
    (2, None, 66 * MIB),
    (MIB, None, 68 * MIB),
    (2, str(96 * MIB), 96 * MIB),
],
                         ids=["margin", "a signal word per rank", "override"])
def test_heap_holds_the_device_buffer_and_the_signal_words(monkeypatch, world_size, override, heap_bytes):
    monkeypatch.delenv(npu_shmem.HEAP_BYTES_ENV, raising=False)
    if override is not None:
        monkeypatch.setenv(npu_shmem.HEAP_BYTES_ENV, override)
    assert npu_shmem.required_heap_bytes(64 * MIB, world_size) == heap_bytes


def test_initialized_heap_cannot_grow_for_a_later_load(monkeypatch, npu, shmem):
    Exchange(monkeypatch, rank=0)
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 64 * MIB)
    with pytest.raises(RuntimeError, match=f"heap of {66 * MIB} bytes.*{npu_shmem.HEAP_BYTES_ENV}"):
        npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 128 * MIB)
    assert [call[0] for call in shmem].count("init") == 1


def test_ranks_initialized_in_different_domains_cannot_share_a_load(monkeypatch, npu, shmem):
    rank_zero = Exchange(monkeypatch, rank=0)
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 64 * MIB)
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 64 * MIB)
    first_state, _, *steps, later_state = rank_zero.sent

    # Rank 1 of another group, whose rank 0 generated another unique ID, has the same heap size.
    monkeypatch.setattr(npu_shmem, "_heap", None)
    Exchange(monkeypatch, rank=1, peer_records=[first_state, b"other--id", *steps, later_state])
    npu_shmem.ensure_initialized(GROUP, npu, 1, 2, 64 * MIB)
    with pytest.raises(RuntimeError, match="ACLSHMEM is initialized in different domains across ranks"):
        npu_shmem.ensure_initialized(GROUP, npu, 1, 2, 64 * MIB)
    assert [call[0] for call in shmem].count("init") == 2


def test_one_rank_or_a_cuda_device_needs_no_aclshmem(monkeypatch, npu):
    monkeypatch.setitem(sys.modules, "shmem", None)
    monkeypatch.setattr(npu_shmem, "collect_records", lambda *_: pytest.fail("communicated"))
    npu_shmem.ensure_initialized(GROUP, npu, 0, 1, MIB)
    npu_shmem.ensure_initialized(GROUP, torch.device("cuda:0"), 0, 2, MIB)


def test_missing_shmem_package_fails_the_load_on_every_rank(monkeypatch, npu, shmem):
    with monkeypatch.context() as without_package:
        without_package.setitem(sys.modules, "shmem", None)
        failing_rank = Exchange(without_package, rank=1)
        with pytest.raises(ImportError, match="install the cann-shmem package"):
            npu_shmem.ensure_initialized(GROUP, npu, 1, 2, MIB)

    Exchange(monkeypatch, rank=0, peer_records=failing_rank.sent)
    with pytest.raises(RuntimeError, match="Fail to init ACLSHMEM on another rank"):
        npu_shmem.ensure_initialized(GROUP, npu, 0, 2, MIB)
    assert "init" not in [call[0] for call in shmem] and npu_shmem._heap is None


def test_failed_signal_allocation_stops_peers_before_buffer_allocation(monkeypatch, npu, shmem):
    # Rank 1 fails after the calloc barrier. Rank 0 must never enter the following buffer barrier.
    core = sys.modules["shmem.core"]
    with monkeypatch.context() as failing:
        peer = Exchange(failing, rank=1)
        failing.setattr(core, "calloc", mock.Mock(side_effect=RuntimeError("calloc failed")))
        with pytest.raises(RuntimeError, match="calloc failed"):
            npu_shmem.ensure_initialized(GROUP, npu, 1, 2, MIB)

    monkeypatch.setattr(npu_shmem, "_failed", False)
    Exchange(monkeypatch, rank=0, peer_records=peer.sent)
    monkeypatch.setattr(core, "buffer", lambda _: pytest.fail("unmatched allocation"))
    with pytest.raises(RuntimeError, match="on another rank"):
        npu_shmem.ensure_initialized(GROUP, npu, 0, 2, MIB)
    assert npu_shmem._heap is None


def test_reuse_on_a_different_local_device_fails_collectively(monkeypatch, npu, shmem):
    rank_zero = Exchange(monkeypatch, rank=0)
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, MIB)
    with pytest.raises(RuntimeError, match="already initialized on npu:0"):
        npu_shmem.ensure_initialized(GROUP, torch.device("npu:1"), 0, 2, MIB)
    monkeypatch.setattr(npu_shmem, "_heap", None)
    Exchange(monkeypatch, rank=1, peer_records=rank_zero.sent)
    npu_shmem.ensure_initialized(GROUP, npu, 1, 2, MIB)
    with pytest.raises(RuntimeError, match="on another rank"):
        npu_shmem.ensure_initialized(GROUP, npu, 1, 2, MIB)


def test_only_shared_entries_need_symmetric_memory(machine, weights, monkeypatch, npu, shmem):
    loader = machine.prepare(weights)
    loader._process_group, loader._world_size, loader._device = GROUP, 2, npu
    Exchange(monkeypatch, rank=0)
    native = mock.create_autospec(loader_module._C.Loader, return_value=None)
    monkeypatch.setattr(loader_module._C, "Loader", native)
    loader._plan = loader_module._C.LoadPlan(loader._index, bytes([1, 0]), 2)
    loader._create_native_loader()
    assert npu_shmem._heap is None and native.call_args.kwargs["shmem"] is None
    loader._plan = loader_module._C.LoadPlan(loader._index, bytes([1, 1]), 2)
    loader._create_native_loader()
    assert native.call_args.kwargs["shmem"] == (256, 128)
    assert npu_shmem._heap.buffer.length >= loader.device_buffer_size


def test_reusable_buffer_bytes_requires_every_rank_to_share_the_same_heap(monkeypatch, npu, shmem):
    del shmem
    Exchange(monkeypatch, rank=0)
    assert npu_shmem.reusable_buffer_bytes(GROUP, npu, 0, 2) == 0

    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 64 * MIB)
    expected = npu_shmem._heap.buffer_size
    assert expected == 65 * MIB
    assert npu_shmem.reusable_buffer_bytes(GROUP, npu, 0, 2) == expected

    # A peer without an initialized heap, in another domain, or on another device cancels reuse for all ranks.
    for peer_record in (npu_shmem._USABLE.pack(0, 0), npu_shmem._USABLE.pack(expected, npu_shmem._heap.domain ^ 1)):
        Exchange(monkeypatch, rank=0, peer_records=[peer_record])
        assert npu_shmem.reusable_buffer_bytes(GROUP, npu, 0, 2) == 0
    Exchange(monkeypatch, rank=0)
    assert npu_shmem.reusable_buffer_bytes(GROUP, torch.device("npu:1"), 0, 2) == 0


def test_shared_npu_load_reuses_symmetric_buffer_without_recharging_free_memory(machine, weights, monkeypatch, npu,
                                                                                shmem):
    del shmem
    Exchange(monkeypatch, rank=0)
    gib = 1 << 30
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 4 * gib)
    assert npu_shmem._heap.buffer_size == 4 * gib + MIB

    def raise_local(self, error, message):
        del self, message
        if error is not None:
            raise error

    monkeypatch.setattr(loader_module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(loader_module.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(loader_module.safe_open, "_raise_if_any_rank_failed", raise_local)
    # After the 4 GiB ACLSHMEM heap is allocated from 8 GiB free, less than 2 GiB of budget remains.
    machine.budget = replace(machine.budget, allow_gpu=2 * gib - MIB, local_ranks=2)

    monkeypatch.setattr(loader_module, "collect_records", lambda record, _group, _device: [record, record])
    shared = loader_module.safe_open(weights, npu, process_group=GROUP, load_now=False, device_buffer_size=4 * gib)
    assert shared.device_buffer_size == 4 * gib

    # Default sizing also relies on the symmetric buffer credit when the free-memory budget is smaller.
    machine.budget = replace(machine.budget, allow_gpu=256 * MIB, local_ranks=2)
    default_shared = loader_module.safe_open(weights, npu, process_group=GROUP, load_now=False)
    assert default_shared.device_buffer_size == 512 * MIB + 8192

    # A disjoint load allocates a fresh local buffer and still enforces the free-memory budget.
    def disjoint_collect(record, _group, _device):
        if len(record) == 1:
            return [record, bytes([0])]
        # Differ only in the trailing selection digest so _prepare exchanges full selections.
        return [record, record[:-8] + bytes(b ^ 1 for b in record[-8:])]

    monkeypatch.setattr(loader_module, "collect_records", disjoint_collect)
    with pytest.raises(ValueError, match="exceeds resource budget"):
        loader_module.safe_open(weights, npu, process_group=GROUP, load_now=False, device_buffer_size=4 * gib)

    # When the existing symmetric buffer is smaller than the default, default sizing caps to that buffer.
    monkeypatch.setattr(npu_shmem, "_heap", None)
    npu_shmem.ensure_initialized(GROUP, npu, 0, 2, 64 * MIB)
    assert npu_shmem._heap.buffer_size == 65 * MIB
    machine.budget = replace(machine.budget, allow_gpu=4 * gib, local_ranks=2)
    monkeypatch.setattr(loader_module, "collect_records", lambda record, _group, _device: [record, record])
    capped_shared = loader_module.safe_open(weights, npu, process_group=GROUP, load_now=False)
    assert capped_shared.device_buffer_size == npu_shmem._heap.buffer_size


def test_npu_mmap_overlaps_disk_reads_only(machine, weights, monkeypatch, npu, shmem):
    del shmem
    Exchange(monkeypatch, rank=0)

    def raise_local(self, error, message):
        del self, message
        if error is not None:
            raise error

    monkeypatch.setattr(loader_module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(loader_module.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(loader_module.safe_open, "_raise_if_any_rank_failed", raise_local)
    monkeypatch.setattr(loader_module, "collect_records", lambda record, _group, _device: [record, record])

    def prepare(process_group=GROUP, **options):
        return safe_open(weights, npu, process_group=process_group, backend=Backend.MMAP, load_now=False, **options)

    # Multi-rank NPU loads double disk readers even with one rank per host; single-rank loads do not.
    machine.budget = replace(machine.budget, allow_cpus=24, local_ranks=1)
    assert prepare().io_depth == 32
    assert prepare(io_depth=8).io_depth == 8
    assert prepare(process_group=None).io_depth == 20
    machine.in_memory = True
    assert prepare().io_depth == 16

    # Mixed tmpfs and disk reports across ranks negotiate in_memory_files=False so every rank chooses the same depth.
    machine.budget = replace(machine.budget, allow_cpus=8, local_ranks=2)
    machine.in_memory, machine.other_ranks_in_memory = True, False
    assert prepare().io_depth == 8
    machine.in_memory, machine.other_ranks_in_memory = False, True
    assert prepare().io_depth == 8
    machine.in_memory, machine.other_ranks_in_memory = True, True
    assert prepare().io_depth == 4


def test_npu_devices_are_driven_by_torch_npu(monkeypatch, npu):
    assert devices.device_module(npu) is torch.npu
    assert devices.device_module("cuda:0") is torch.cuda
    assert devices.usable_device("npu") == torch.device("npu:1")
    assert devices.usable_device(npu) == npu
    with pytest.raises(ValueError, match="Invalid device='npu:2': Invalid device id$"):
        devices.usable_device("npu:2")
    with pytest.raises(ValueError, match="Unsupported device='cpu'"):
        devices.usable_device("cpu")

    monkeypatch.delattr(torch, "npu")
    with pytest.raises(ValueError, match="torch.npu is not available"):
        devices.usable_device(npu)


def test_control_channel_borrows_an_hccl_group(monkeypatch, npu):
    group, listener = FakeHcclGroup(), socket.socket()
    monkeypatch.setattr(control_link, "bind_control_listener", lambda *_: (1, listener, []))
    monkeypatch.setattr(control_link.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(control_link.dist, "get_world_size", lambda group: 2)
    channel = control_link.ControlChannel(group, npu)
    try:
        assert channel.communicator is None
        channel.abort()
        assert len(group.backend.abort_reasons) == 1
        # A backend without an abort warns as well as raises: the native loader keeps only the first failure of a
        # load. It retains the ACLSHMEM device buffers after any failed multi-rank load, whatever the abort did.
        channel.backend = object()
        with (pytest.warns(RuntimeWarning, match="object has neither abort_hccl_comm nor abort"),
              pytest.raises(RuntimeError, match="object has neither abort_hccl_comm nor abort")):
            channel.abort()
    finally:
        channel.close()
