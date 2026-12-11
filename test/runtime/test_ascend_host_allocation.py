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

import argparse
import contextlib
import ctypes
import mmap
from pathlib import Path

import pytest
from tokenspeed_kernel.thirdparty.ascend import host_memory
from tokenspeed_kernel.thirdparty.ascend.host_memory import (
    HOST_MAPPING_ALIGNMENT,
    _HostMapping,
    ascend_host_register_available,
)

from tokenspeed.runtime.cache.host_allocation import resolve_host_alloc_mode
from tokenspeed.runtime.utils.server_args import ServerArgs


class _Device:
    device = staticmethod(lambda index: contextlib.nullcontext())

    @staticmethod
    def synchronize(index):
        pass


class _CANN:
    def __init__(self, limit):
        self.limit = limit
        self.bytes = 0
        self.active = set()

    def aclrtHostRegister(self, address, size, mode, alias):
        if address in self.active:
            return -1
        if self.bytes + size > self.limit:
            return 17
        self.active.add(address)
        self.bytes += size
        return 0

    def aclrtHostUnregister(self, address):
        self.active.remove(address)
        return 0


def _mapping_flags(address):
    lines = iter(Path("/proc/self/smaps").read_text().splitlines())
    for line in lines:
        if line.startswith(f"{address:x}-"):
            return next(item for item in lines if item.startswith("VmFlags:")).split()
    return []


def test_cli_overrides_environment(monkeypatch):
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    monkeypatch.delenv("TOKENSPEED_HOST_ALLOC_MODE", raising=False)
    assert resolve_host_alloc_mode(None) == "auto"
    monkeypatch.setenv("TOKENSPEED_HOST_ALLOC_MODE", "mmap_register")
    assert (
        resolve_host_alloc_mode(
            parser.parse_args(["--model", "unused"]).kvstore_host_alloc_mode
        )
        == "mmap_register"
    )
    assert (
        resolve_host_alloc_mode(
            parser.parse_args(
                ["--model", "unused", "--kvstore-host-alloc-mode", "svm"]
            ).kvstore_host_alloc_mode
        )
        == "svm"
    )
    monkeypatch.setenv("TOKENSPEED_HOST_ALLOC_MODE", "bad_mode")
    with pytest.raises(ValueError, match="Invalid Host L2 allocation mode"):
        resolve_host_alloc_mode(None)


@pytest.mark.parametrize(
    "missing", [None, "library", "aclrtHostRegister", "aclrtHostUnregister"]
)
def test_host_registration_capability_checks_symbols_without_calling_them(
    monkeypatch, missing
):
    class EntryPoint:
        def __call__(self, *args):
            pytest.fail("the capability check called CANN")

    class Runtime:
        pass

    def load_library(name):
        assert name == "libascendcl.so"
        if missing == "library":
            raise OSError("libascendcl.so unavailable")
        runtime = Runtime()
        if missing != "aclrtHostRegister":
            runtime.aclrtHostRegister = EntryPoint()
        if missing != "aclrtHostUnregister":
            runtime.aclrtHostUnregister = EntryPoint()
        return runtime

    monkeypatch.setattr(host_memory.ctypes, "CDLL", load_library)
    assert ascend_host_register_available() == (missing is None)


def test_probe_ascend_host_register_success_rejection_cache_and_quarantine(
    monkeypatch, caplog
):
    import torch

    monkeypatch.setattr(host_memory, "_HOST_REGISTER_PROBE_CACHE", {})
    quarantined: list[object] = []
    monkeypatch.setattr(host_memory, "_QUARANTINED_HOST_MAPPINGS", quarantined)
    monkeypatch.setattr(torch, "get_device_module", lambda _device: _Device())

    # 1. Successful 1-page probe registers with MADV_DONTFORK, unregisters, unmaps, and caches.
    calls: list[tuple[str, int, int]] = []
    observed_flags: list[list[str]] = []

    class _OkRuntime:
        def aclrtHostRegister(self, address, size, mode, alias):
            assert size == mmap.PAGESIZE
            assert mode == 0
            observed_flags.append(_mapping_flags(address))
            calls.append(("register", address, size))
            return 0

        def aclrtHostUnregister(self, address):
            calls.append(("unregister", address, 0))
            return 0

    monkeypatch.setattr(host_memory, "_load_runtime", lambda: _OkRuntime())
    assert host_memory.probe_ascend_host_register(0) == (True, None)
    assert len(calls) == 2
    assert calls[0][0] == "register"
    assert calls[1] == ("unregister", calls[0][1], 0)
    assert "dc" in observed_flags[0]
    assert not _mapping_flags(calls[0][1])
    assert not quarantined
    # Cached on repeated calls for the same (pid, device).
    assert host_memory.probe_ascend_host_register(0) == (True, None)
    assert len(calls) == 2

    # 2. Rejected anonymous mmap (e.g. unsupported Linux 5.10 host) unmaps and returns reason.
    host_memory.clear_host_register_probe_cache()
    rejected_addresses: list[int] = []

    class _RejectRuntime:
        def aclrtHostRegister(self, address, size, mode, alias):
            rejected_addresses.append(address)
            return 507001

        def aclrtHostUnregister(self, address):
            pytest.fail("aclrtHostUnregister must not be called after failed register")

    monkeypatch.setattr(host_memory, "_load_runtime", lambda: _RejectRuntime())
    ok, reason = host_memory.probe_ascend_host_register(1)
    assert not ok
    assert reason is not None
    assert "status=507001" in reason
    assert "NPU 1" in reason
    assert len(rejected_addresses) == 1
    assert not _mapping_flags(rejected_addresses[0])
    assert not quarantined

    # 3. Missing CANN runtime returns (False, reason).
    host_memory.clear_host_register_probe_cache()
    monkeypatch.setattr(
        host_memory,
        "_load_runtime",
        lambda: (_ for _ in ()).throw(OSError("libascendcl.so unavailable")),
    )
    ok, reason = host_memory.probe_ascend_host_register(0)
    assert not ok
    assert reason is not None and "libascendcl.so unavailable" in reason

    # 4. Unregister failure after register success quarantines probe page without
    # unmapping and reports probe failure so callers do not use mmap_register on
    # a driver whose unregister path is failing.
    host_memory.clear_host_register_probe_cache()
    leaked_addresses: list[int] = []

    class _UnregFailRuntime:
        def aclrtHostRegister(self, address, size, mode, alias):
            leaked_addresses.append(address)
            return 0

        def aclrtHostUnregister(self, address):
            return 42

    monkeypatch.setattr(host_memory, "_load_runtime", lambda: _UnregFailRuntime())
    with caplog.at_level("WARNING"):
        ok, reason = host_memory.probe_ascend_host_register(2)
    assert not ok
    assert reason is not None
    assert "aclrtHostUnregister failed" in reason
    assert "NPU 2" in reason
    assert "status=42" in reason
    assert "quarantining probe page" in caplog.text
    assert len(leaked_addresses) == 1
    assert quarantined == [(leaked_addresses[0], mmap.PAGESIZE)]
    assert _mapping_flags(leaked_addresses[0])
    # Cached failure does not re-probe or leak another page.
    assert host_memory.probe_ascend_host_register(2) == (ok, reason)
    assert len(leaked_addresses) == 1
    # Clean up test-only quarantined probe page.
    assert host_memory._libc.munmap(leaked_addresses[0], mmap.PAGESIZE) == 0
    quarantined.clear()

    with pytest.raises(ValueError, match="non-negative"):
        host_memory.probe_ascend_host_register(-1)


def test_mapping_registration_and_unmap(caplog):
    runtime = _CANN(HOST_MAPPING_ALIGNMENT)
    mapping = _HostMapping(17, runtime=runtime, device_module=_Device(), device=0)
    address = mapping.address
    chunk = HOST_MAPPING_ALIGNMENT // 2
    assert address % HOST_MAPPING_ALIGNMENT == 0
    assert mapping.size == HOST_MAPPING_ALIGNMENT
    assert "dc" in _mapping_flags(address)
    assert ctypes.c_uint8.from_address(address).value == 0
    try:
        with caplog.at_level("INFO"):
            mapping.register(chunk)
        assert runtime.active == {address, address + chunk}
        assert "host_alloc_mode=mmap_register" in caplog.text
        assert "chunks=2" in caplog.text
        assert "dc" in _mapping_flags(address)
    finally:
        mapping.close()
    mapping.close()
    assert not runtime.active
    assert not _mapping_flags(address)


def test_registration_error_unwinds_previous_chunks():
    runtime = _CANN(mmap.PAGESIZE)
    mapping = _HostMapping(17, runtime=runtime, device_module=_Device(), device=0)
    address = mapping.address
    with pytest.raises(RuntimeError, match=r"aclrtHostRegister failed.*status=17"):
        mapping.register(mmap.PAGESIZE)
    assert not runtime.active
    assert not _mapping_flags(address)
    mapping.close()


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize(
    "chunk_bytes", [HOST_MAPPING_ALIGNMENT, HOST_MAPPING_ALIGNMENT // 2]
)
def test_ascend_host_mapping_hands_cann_registration_to_native_engine(
    defer, chunk_bytes, monkeypatch
):
    import torch

    cann = _CANN(HOST_MAPPING_ALIGNMENT * 2)
    monkeypatch.setattr(host_memory, "_load_runtime", lambda: cann)
    monkeypatch.setattr(torch, "get_device_module", lambda _device: _Device())
    tensor = host_memory.allocate_registered_host(
        4096, chunk_bytes=chunk_bytes, device=0, defer_cann_register=defer
    )
    mapping = tensor._ascend_host_mapping
    address = tensor.data_ptr()
    expected_stride = chunk_bytes if chunk_bytes < HOST_MAPPING_ALIGNMENT else None
    assert address % HOST_MAPPING_ALIGNMENT == 0
    tensor.fill_(7)
    assert host_memory.is_registered_host(tensor, 0) == (not defer)
    assert host_memory.host_registration_chunk_bytes(tensor) == (
        None if defer else expected_stride
    )
    if not defer:
        assert cann.active == {
            address + off for off in range(0, HOST_MAPPING_ALIGNMENT, chunk_bytes)
        }
    mapping.handoff_cann_registration()
    assert not host_memory.is_registered_host(tensor, 0)
    assert host_memory.host_registration_chunk_bytes(tensor) is None
    assert cann.aclrtHostRegister(address, len(tensor), 0, None) == 0
    mapping.mark_external_registered(region_lengths=(len(tensor),))
    assert host_memory.is_registered_host(tensor, 0)
    assert not host_memory.is_registered_host(tensor, 1)
    assert host_memory.host_registration_chunk_bytes(tensor) is None
    assert torch.all(tensor == 7)
    # The native owner unregisters before releasing the Python mapping.
    assert cann.aclrtHostUnregister(address) == 0
    mapping.close()
    assert not host_memory.is_registered_host(tensor, 0)


def test_ascend_external_registration_extents_and_quarantine(monkeypatch):
    import torch

    cann = _CANN(HOST_MAPPING_ALIGNMENT * 4)
    monkeypatch.setattr(host_memory, "_load_runtime", lambda: cann)
    monkeypatch.setattr(torch, "get_device_module", lambda _device: _Device())
    size = HOST_MAPPING_ALIGNMENT * 2 + 4096
    peer_stride = HOST_MAPPING_ALIGNMENT // 2

    # Uniform external peer regions override would-be local Python chunk_bytes.
    tensor = host_memory.allocate_registered_host(
        size,
        chunk_bytes=HOST_MAPPING_ALIGNMENT * 4,
        device=0,
        defer_cann_register=True,
    )
    mapping = tensor._ascend_host_mapping
    assert host_memory.host_registration_chunk_bytes(tensor) is None
    mapping.mark_external_registered(
        region_lengths=(peer_stride, peer_stride, peer_stride, peer_stride, 4096)
    )
    assert host_memory.host_registration_chunk_bytes(tensor) == peer_stride
    mapping.close()

    # Non-uniform or unknown external extents return 0 to disable cross-parent coalescing.
    for region_lengths in (None, (4096, size - 4096)):
        tensor = host_memory.allocate_registered_host(
            size,
            chunk_bytes=HOST_MAPPING_ALIGNMENT,
            device=0,
            defer_cann_register=True,
        )
        mapping = tensor._ascend_host_mapping
        mapping.mark_external_registered(region_lengths=region_lengths)
        assert host_memory.host_registration_chunk_bytes(tensor) == 0
        mapping.close()

    # Quarantining a mapping prevents close() from unmapping while DMA is unproven.
    quarantined_list: list[object] = []
    monkeypatch.setattr(host_memory, "_QUARANTINED_HOST_MAPPINGS", quarantined_list)
    tensor = host_memory.allocate_registered_host(
        4096, chunk_bytes=HOST_MAPPING_ALIGNMENT, device=0, defer_cann_register=True
    )
    mapping = tensor._ascend_host_mapping
    saved_address = mapping.address
    mapping.quarantine()
    mapping.close()
    assert mapping.address == saved_address
    assert mapping in quarantined_list
    # Clean up test mapping after verifying quarantine blocked close().
    mapping._quarantined = False
    quarantined_list.clear()
    mapping.close()


class _TopologyDriver:
    def __init__(self, physical_ids, cpu_lists, *, legacy=False):
        int_ptr = ctypes.POINTER(ctypes.c_int)

        def physical(user_id, output):
            if user_id not in physical_ids:
                return 7
            output[0] = physical_ids[user_id]
            return 0

        def card_chip(card, chip, physical_id):
            card[0], chip[0] = 10 + physical_id, physical_id % 2
            return 0

        def affinity(card, chip, output, length):
            value = cpu_lists.get((card, chip))
            if isinstance(value, int):
                return value
            if value is None:
                return -1
            ctypes.memmove(output, value, len(value) + 1)
            length[0] = len(value)
            return 0

        self.dcmi_init = ctypes.CFUNCTYPE(ctypes.c_int)(lambda: 0)
        lookup = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, int_ptr)(physical)
        if legacy:
            self.aclrtGetPhyDevIdByLogicDevId = lookup
        else:
            self.aclrtGetPhyDevIdByUserDevId = lookup
        self.dcmi_get_card_id_device_id_from_phyid = ctypes.CFUNCTYPE(
            ctypes.c_int, int_ptr, int_ptr, ctypes.c_uint
        )(card_chip)
        self.dcmi_get_affinity_cpu_info_by_device_id = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char),
            int_ptr,
        )(affinity)


def _write_node_cpulists(root: Path, node_masks: dict[int, str]) -> None:
    for node, mask in node_masks.items():
        node_dir = root / f"node{node}"
        node_dir.mkdir(parents=True, exist_ok=True)
        (node_dir / "cpulist").write_text(mask + "\n")


@pytest.mark.parametrize("legacy", [False, True])
def test_ascend_host_numa_node_resolves_910b_a3_and_fallbacks(
    tmp_path, monkeypatch, legacy
):
    _write_node_cpulists(
        tmp_path,
        {
            0: "0-47",
            1: "48-95",
            2: "96-143",
            3: "144-191",
        },
    )
    monkeypatch.setattr(host_memory, "_NODE_ROOT", tmp_path)
    driver = _TopologyDriver(
        physical_ids={0: 7, 1: 2, 2: 5},
        cpu_lists={
            (17, 1): b"144-191",  # 910B ARM single NUMA node 3
            (12, 0): b"0-95",  # multi-NUMA span narrowed by sched_getaffinity
            (15, 1): -8255,  # A3 supernode NOT_SUPPORT
        },
        legacy=legacy,
    )
    monkeypatch.setattr(host_memory.ctypes, "CDLL", lambda _name: driver)

    assert host_memory.host_numa_node(0) == 3

    monkeypatch.setattr(
        host_memory.os, "sched_getaffinity", lambda _pid: set(range(48, 64))
    )
    assert host_memory.host_numa_node(1) == 1
    assert host_memory.host_numa_node(2) == 1
    # Probing peer devices (use_thread_affinity=False) must NOT cross-pollute
    # with the caller process's own sched_getaffinity mask, while unique DCMI
    # single-NUMA affinity (device 0 -> node 3) still resolves cleanly.
    assert host_memory.host_numa_node(0, use_thread_affinity=False) == 3
    assert host_memory.host_numa_node(1, use_thread_affinity=False) is None
    assert host_memory.host_numa_node(2, use_thread_affinity=False) is None

    monkeypatch.setattr(host_memory.os, "sched_getaffinity", lambda _pid: {0, 50})
    assert host_memory.host_numa_node(1) is None
    assert host_memory.host_numa_node(2) is None

    # Missing user device id or missing driver returns None safely.
    assert host_memory.host_numa_node(9) is None
    monkeypatch.setattr(
        host_memory.ctypes,
        "CDLL",
        lambda _name: (_ for _ in ()).throw(OSError("libdcmi.so unavailable")),
    )
    assert host_memory.host_numa_node(0) is None

    with pytest.raises(ValueError, match="non-negative"):
        host_memory.host_numa_node(-1)


def test_host_cache_storage_mmap_register_binds_pages_on_node(monkeypatch):
    from types import SimpleNamespace

    import torch

    from tokenspeed.runtime.cache import host_allocation
    from tokenspeed.runtime.cache.host_storage import HostCacheStorage

    events: list[tuple[str, object]] = []

    @contextlib.contextmanager
    def record_pages_on_node(node):
        events.append(("enter", node))
        try:
            yield
        finally:
            events.append(("exit", node))

    def fake_allocate_registered_host(
        nbytes, *, chunk_bytes, device, defer_cann_register
    ):
        events.append(("allocate", (nbytes, device, defer_cann_register)))
        return torch.empty(nbytes, dtype=torch.uint8)

    monkeypatch.setattr(host_allocation, "pages_on_node", record_pages_on_node)
    monkeypatch.setattr(
        host_memory, "allocate_registered_host", fake_allocate_registered_host
    )
    field = SimpleNamespace(
        field_id="field",
        device_buffer_index=0,
        device_block_zero_offset_bytes=0,
        block_stride_bytes=4096,
        payload_bytes=4096,
    )
    layout = SimpleNamespace(
        num_lcm_blocks=2,
        buffers=(SimpleNamespace(device=SimpleNamespace(type="npu", index=2)),),
        groups=(
            SimpleNamespace(
                group_id="group", cache_blocks_per_lcm_block=1, fields=(field,)
            ),
        ),
    )
    specs = (
        SimpleNamespace(
            group_id="group",
            attn_kind="full_history",
            shard_count=1,
            replayable=False,
        ),
    )
    storage = HostCacheStorage(
        layout,
        group_specs=specs,
        num_host_lcm_blocks=2,
        block_alignment=4096,
        align_host_buffer=True,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=3,
        host_alloc_mode="mmap_register",
        defer_cann_register=True,
    )
    assert storage.host_buffer.numel() == 8192
    assert events == [
        ("enter", 3),
        ("allocate", (8192, 2, True)),
        ("exit", 3),
    ]

    # When device.index is None, HostCacheStorage normalizes via current_device().
    events.clear()
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device_type: SimpleNamespace(
            current_device=lambda: 5 if device_type == "npu" else 0
        ),
    )
    layout_default_index = SimpleNamespace(
        num_lcm_blocks=2,
        buffers=(SimpleNamespace(device=SimpleNamespace(type="npu", index=None)),),
        groups=layout.groups,
    )
    HostCacheStorage(
        layout_default_index,
        group_specs=specs,
        num_host_lcm_blocks=2,
        block_alignment=4096,
        align_host_buffer=True,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
        host_alloc_mode="mmap_register",
        defer_cann_register=False,
    )
    assert events == [
        ("enter", None),
        ("allocate", (8192, 5, False)),
        ("exit", None),
    ]
