"""Store reads must reject stale checkpoints and incomplete transfers."""

# pylint: disable=protected-access

from contextlib import nullcontext
import ctypes
import hashlib
import json
import os
import sys
import types
from unittest.mock import Mock

import pytest
import torch

from futuretensor import MooncakeBackend
from futuretensor._runtime import mooncake

from support import byte_tensors
from support import write_safetensors


def _write_manifest(directory, paths, manifest_path=None):
    files = {}
    digests = {}
    for path in paths:
        stat = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files[str(path.resolve())] = [[stat.st_size, stat.st_mtime_ns, stat.st_ino], digest]
        digests[path] = digest
    manifest = manifest_path or mooncake._manifest_path(directory)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(dict(version=1, master="unused:50051", protocol="tcp", files=files)),
                        encoding="utf-8")
    return manifest, digests


def _fake_mooncake_module(store):
    module = types.ModuleType("mooncake")
    store_module = types.ModuleType("mooncake.store")

    class FakeReplicateConfig:  # pylint: disable=too-few-public-methods
        with_hard_pin = False

    store_module.MooncakeDistributedStore = lambda: store
    store_module.ReplicateConfig = FakeReplicateConfig
    module.store = store_module
    return {"mooncake": module, "mooncake.store": store_module}


def test_rdma_reader_prefers_gpu_local_ports_without_restricting_preload(tmp_path, monkeypatch):
    monkeypatch.setattr(mooncake, "Path", lambda path: tmp_path / path.lstrip("/"))
    for name, node in (("nic0", 0), ("nic1", 1), ("nic2", 1)):
        nic = tmp_path / "sys/class/infiniband" / name
        port = nic / "ports/1"
        port.mkdir(parents=True)
        (port / "link_layer").write_text("InfiniBand", encoding="ascii")
        (port / "state").write_text("4: ACTIVE", encoding="ascii")
        (nic / "device").mkdir()
        (nic / "device/numa_node").write_text(str(node), encoding="ascii")
    gpu = tmp_path / "sys/bus/pci/devices/00ab:cd:01.0"
    gpu.mkdir(parents=True)
    (gpu / "numa_node").write_text("1", encoding="ascii")
    properties = types.SimpleNamespace(pci_domain_id=171, pci_bus_id=205, pci_device_id=1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    assert mooncake._rdma_devices("cuda:0") == "nic1,nic2"
    assert mooncake._rdma_devices() == "nic0,nic1,nic2"
    (gpu / "numa_node").unlink()
    assert mooncake._rdma_devices("cuda:0") == "nic0,nic1,nic2"


def test_read_checkpoint_without_disk_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("FUTURETENSOR_MOONCAKE_MANIFEST", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    directory = tmp_path / "weights"
    directory.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(directory)
    path = directory / "model.safetensors"
    path.write_bytes(b"disk")
    stat = path.stat()
    digest = hashlib.sha256(b"warm").hexdigest()
    manifest = mooncake._manifest_path(directory)
    manifest.parent.mkdir(parents=True)
    files = {str(path.resolve()): [[stat.st_size, stat.st_mtime_ns, stat.st_ino], digest]}
    manifest.write_text(json.dumps(dict(version=1, master="unused", protocol="rdma", files=files)), encoding="utf-8")
    store = Mock()
    store.register_buffer.return_value = store.unregister_buffer.return_value = 0

    def read(addresses, keys, targets, sources, sizes):
        assert keys == [[f"futuretensor/v1/{digest}/0", f"futuretensor/v1/{digest}/2"]]
        assert targets == [[[3], [4]]] and sources == [[[1], [0]]] and sizes == [[[1], [2]]]
        ctypes.memmove(addresses[0] + 3, b"arm", 3)
        return sizes

    store.get_into_ranges.side_effect = read
    monkeypatch.setattr(mooncake, "_connect", lambda *_: nullcontext(store))
    monkeypatch.setattr(mooncake, "_CHUNK_BYTES", 2)
    with MooncakeBackend.for_checkpoint(tmp_path / "another" / "weights") as missing:
        with pytest.raises(FileNotFoundError, match="preload the checkpoint"):
            missing.records([path])
    with MooncakeBackend.for_checkpoint(alias) as backend:
        reader = backend.reader([path], backend.records([path]))
        buffer = ctypes.create_string_buffer(8)
        address = ctypes.addressof(buffer)
        reader(address, 8, [(0, 1, 3, 3)])
        assert buffer.raw == bytes(3) + b"arm" + bytes(2)
        store.get_into_ranges.side_effect = None
        store.get_into_ranges.return_value = [[[1]]]
        with pytest.raises(RuntimeError, match="Fail to read Mooncake ranges"):
            reader(address, 8, [(0, 0, 2, 0)])
        reader(address, 8, [])
        store.register_buffer.assert_called_once_with(address, 8)
        store.unregister_buffer.assert_called_once_with(address)
        path.write_bytes(b"replaced")
        with pytest.raises(ValueError, match="No matching Mooncake checkpoint"):
            backend.records([path])


def test_batch_copies_survive_window_reuse(machine, save, monkeypatch):
    weights = {"a": torch.tensor([1], dtype=torch.uint8), "b": torch.tensor([2], dtype=torch.uint8)}
    loader = machine.prepare(save(weights), backend=Mock(spec=MooncakeBackend))
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (1 << 30, 1 << 30))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    sources = [tensor.clone() for tensor in weights.values()]
    native = loader._native_loader = Mock()
    native.next_batch.return_value = [(i, source, [(i, 0, 0, 1, (1,), (1,))]) for i, source in enumerate(sources)]

    def reuse(index):
        stream.synchronize.assert_called_once_with()
        sources[index].zero_()

    native.release.side_effect = reuse
    with loader:
        tensors = loader.tensors()
        first = next(tensors)
        assert all(not source.item() for source in sources)
        assert dict([first, *tensors]) == weights


def test_preload_creates_manifest_parent_and_cleans_up_temp_file(tmp_path, monkeypatch):
    directory = tmp_path / "weights"
    directory.mkdir()
    shard = directory / "model.safetensors"
    shard.write_bytes(b"abcd")
    store = Mock()
    store.setup.return_value = store.register_buffer.return_value = store.unregister_buffer.return_value = 0
    store.batch_put_from.return_value = [0]
    for name, mod in _fake_mooncake_module(store).items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("FUTURETENSOR_MOONCAKE_HOST", "127.0.0.1")

    manifest = tmp_path / "nested" / "dir" / "manifest.json"
    mooncake.preload(directory, manifest, "127.0.0.1:50051", "tcp")
    assert manifest.is_file()
    store.close.assert_called_once_with()

    failing_manifest = tmp_path / "fail_dir" / "manifest.json"
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("replace failed")))
    with pytest.raises(OSError, match="replace failed"):
        mooncake.preload(directory, failing_manifest, "127.0.0.1:50051", "tcp")
    assert not list(failing_manifest.parent.iterdir())


def test_preload_worker_failure_preserves_previous_manifest(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"abcd")
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"previous")
    store = Mock()
    store.setup.return_value = store.register_buffer.return_value = store.unregister_buffer.return_value = 0
    store.batch_put_from.return_value = [0]
    for name, mod in _fake_mooncake_module(store).items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("FUTURETENSOR_MOONCAKE_HOST", "127.0.0.1")
    monkeypatch.setattr(mooncake.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(mooncake.dist, "get_world_size", lambda group: 2)

    def report_failure(results, local, group):
        del group
        results[:] = [local, ({}, "rank=1: transfer failed")]

    monkeypatch.setattr(mooncake.dist, "all_gather_object", report_failure)
    with pytest.raises(RuntimeError, match="rank=1: transfer failed"):
        mooncake.preload(tmp_path, manifest, "127.0.0.1:50051", "tcp", process_group=object())
    assert manifest.read_bytes() == b"previous"


def test_unretired_transfer_retains_buffer_and_blocks_client_reuse(tmp_path, monkeypatch):
    directory = tmp_path / "weights"
    directory.mkdir()
    shard = directory / "model.safetensors"
    shard.write_bytes(b"abcd")
    manifest, _ = _write_manifest(directory, [shard], tmp_path / "manifest.json")

    retained = []
    retained_ids = set()
    monkeypatch.setattr(mooncake, "_RETAINED_TRANSFERS", retained)
    monkeypatch.setattr(mooncake, "_RETAINED_STORE_IDS", retained_ids)
    monkeypatch.setenv("FUTURETENSOR_MOONCAKE_HOST", "127.0.0.1")

    store = Mock()
    store.setup.return_value = store.register_buffer.return_value = store.unregister_buffer.return_value = 0
    for name, mod in _fake_mooncake_module(store).items():
        monkeypatch.setitem(sys.modules, name, mod)

    try:
        with MooncakeBackend(manifest) as backend:
            reader = backend.reader([shard], backend.records([shard]))
            buffer = ctypes.create_string_buffer(4)
            address = ctypes.addressof(buffer)
            store.get_into_ranges.return_value = [[[mooncake._OBJECT_NOT_FOUND]]]
            with pytest.raises(RuntimeError, match="-704"):
                reader(address, 4, [(0, 0, 4, 0)])
            reader(address, 4, [])
            assert store.unregister_buffer.call_count == 1
            assert not retained

            store.get_into_ranges.return_value = [[[-800]]]
            with pytest.raises(RuntimeError, match="-800"):
                reader(address, 4, [(0, 0, 4, 0)])
            with pytest.raises(RuntimeError, match="still be writing"):
                reader(address, 4, [])
            assert store.unregister_buffer.call_count == 1
            assert len(retained) == 1
            with pytest.raises(RuntimeError, match="cannot be reused"):
                backend.records([shard])
        store.close.assert_not_called()

        # Preload also retains buffer and client on an unretired PUT failure.
        put_store = Mock()
        put_store.setup.return_value = put_store.register_buffer.return_value = 0
        put_store.batch_put_from.return_value = [-800]
        for name, mod in _fake_mooncake_module(put_store).items():
            monkeypatch.setitem(sys.modules, name, mod)
        with pytest.raises(RuntimeError, match="result=-800"):
            mooncake.preload(directory, tmp_path / "out" / "manifest.json", "127.0.0.1:50051", "tcp")
        put_store.unregister_buffer.assert_not_called()
        put_store.close.assert_not_called()
        assert len(retained) == 2
    finally:
        for _, buf, handle in retained[1:]:
            buf.close()
            handle.close()


def test_deferred_load_rejects_retargeted_symlink_to_same_sized_shard(machine, tmp_path, monkeypatch):
    directory = tmp_path / "weights"
    directory.mkdir()
    shard_a = directory / "a.safetensors"
    shard_b = directory / "b.safetensors"
    write_safetensors(shard_a, byte_tensors({"a": 4}), b"aaaa")
    write_safetensors(shard_b, byte_tensors({"b": 4}), b"bbbb")
    assert shard_a.stat().st_size == shard_b.stat().st_size
    manifest, _ = _write_manifest(directory, [shard_a, shard_b], tmp_path / "manifest.json")

    link = tmp_path / "active.safetensors"
    link.symlink_to(shard_a)

    store = Mock()
    store.register_buffer.return_value = store.unregister_buffer.return_value = 0
    monkeypatch.setattr(mooncake, "_connect", lambda *_: nullcontext(store))

    with MooncakeBackend(manifest) as backend:
        loader = machine.prepare(link, backend=backend)
        store.get_into_ranges.assert_not_called()
        link.unlink()
        link.symlink_to(shard_b)
        with pytest.raises(ValueError, match="Mooncake checkpoint changed"), loader:
            pytest.fail("open succeeded")
        store.get_into_ranges.assert_not_called()
