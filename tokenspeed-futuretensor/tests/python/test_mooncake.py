"""Store reads must reject stale checkpoints and incomplete transfers."""

# pylint: disable=protected-access

import ctypes
import hashlib
import json
import os
import types
from unittest.mock import Mock

import pytest
import torch

from futuretensor import MooncakeBackend
from futuretensor._runtime import mooncake

from fake_mooncake import FakeStore
from support import byte_tensors
from support import write_safetensors

MASTER = "127.0.0.1:50051"
# Statuses of a transfer that may still be running when the call returns, unlike a missing object.
UNRETIRED_READS = (-800, -705, -200, -1)


@pytest.fixture(name="store")
def store_fixture(monkeypatch):
    """The Mooncake Store that preloads and readers connect to, in memory."""
    store = FakeStore()
    store.install(monkeypatch)
    return store


@pytest.fixture(name="retained")
def retained_fixture(monkeypatch):
    """The transfers the module keeps alive, none at first: each is a client followed by what its transfer uses."""
    transfers = []
    monkeypatch.setattr(mooncake, "_RETAINED_TRANSFERS", transfers)
    monkeypatch.setattr(mooncake, "_RETAINED_STORE_IDS", set())
    return transfers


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
    monkeypatch.setattr(mooncake.torch.cuda, "get_device_properties", lambda _: properties)
    assert mooncake._rdma_devices(0) == "nic1,nic2"
    assert mooncake._rdma_devices() == "nic0,nic1,nic2"
    (gpu / "numa_node").unlink()
    assert mooncake._rdma_devices(0) == "nic0,nic1,nic2"


def test_read_checkpoint_without_disk_fallback(store, tmp_path, monkeypatch):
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
    keys = [f"futuretensor/v1/{digest}/0", f"futuretensor/v1/{digest}/2"]
    store.objects.update(zip(keys, (b"wa", b"rm")))
    monkeypatch.setattr(mooncake, "_CHUNK_BYTES", 2)
    with MooncakeBackend.for_checkpoint(tmp_path / "another" / "weights") as missing:
        with pytest.raises(FileNotFoundError, match="preload the checkpoint"):
            missing.records([path])
    with MooncakeBackend.for_checkpoint(alias) as backend:
        reader = backend.reader([path], backend.records([path]))
        client, = store.clients
        buffer = ctypes.create_string_buffer(8)
        address = ctypes.addressof(buffer)
        reader(address, 8, [(0, 1, 3, 3)])
        assert client.called("get_into_ranges") == [[[keys], [[[3], [4]]], [[[1], [0]]], [[[1], [2]]]]]
        assert buffer.raw == bytes(3) + b"arm" + bytes(2)
        # The Store returns fewer bytes than asked for.
        store.objects[keys[0]] = b"w"
        with pytest.raises(RuntimeError, match="Fail to read Mooncake ranges"):
            reader(address, 8, [(0, 0, 2, 0)])
        reader(address, 8, [])
        assert client.called("register_buffer") == [[address, 8]]
        assert client.called("unregister_buffer") == [[address]]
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


def test_preload_creates_manifest_parent_and_cleans_up_temp_file(store, tmp_path, monkeypatch):
    directory = tmp_path / "weights"
    directory.mkdir()
    shard = directory / "model.safetensors"
    shard.write_bytes(b"abcd")

    manifest = tmp_path / "nested" / "dir" / "manifest.json"
    mooncake.preload(directory, manifest, MASTER, "tcp")
    assert manifest.is_file()
    client, = store.clients
    assert client.called("close") == [[]]

    failing_manifest = tmp_path / "fail_dir" / "manifest.json"
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError("replace failed")))
    with pytest.raises(OSError, match="replace failed"):
        mooncake.preload(directory, failing_manifest, MASTER, "tcp")
    assert not list(failing_manifest.parent.iterdir())


@pytest.mark.usefixtures("store")
def test_preload_worker_failure_preserves_previous_manifest(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"abcd")
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"previous")
    monkeypatch.setattr(mooncake.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(mooncake.dist, "get_world_size", lambda group: 2)

    def report_failure(results, local, group):
        del group
        results[:] = [local, ({}, "rank=1: transfer failed")]

    monkeypatch.setattr(mooncake.dist, "all_gather_object", report_failure)
    with pytest.raises(RuntimeError, match="rank=1: transfer failed"):
        mooncake.preload(tmp_path, manifest, MASTER, "tcp", process_group=object())
    assert manifest.read_bytes() == b"previous"


def test_unretired_transfer_retains_buffer_and_blocks_client_reuse(store, retained, tmp_path):
    directory = tmp_path / "weights"
    directory.mkdir()
    shard = directory / "model.safetensors"
    shard.write_bytes(b"abcd")
    manifest, _ = _write_manifest(directory, [shard], tmp_path / "manifest.json")

    try:
        with MooncakeBackend(manifest) as backend:
            reader = backend.reader([shard], backend.records([shard]))
            client, = store.clients
            buffer = ctypes.create_string_buffer(4)
            address = ctypes.addressof(buffer)
            # The Store holds no object of this shard.
            with pytest.raises(RuntimeError, match="-704"):
                reader(address, 4, [(0, 0, 4, 0)])
            reader(address, 4, [])
            assert len(client.called("unregister_buffer")) == 1
            assert not retained

            store.transfer_result = -800
            with pytest.raises(RuntimeError, match="-800"):
                reader(address, 4, [(0, 0, 4, 0)])
            with pytest.raises(RuntimeError, match="still be writing"):
                reader(address, 4, [])
            assert len(client.called("unregister_buffer")) == 1
            assert len(retained) == 1
            with pytest.raises(RuntimeError, match="cannot be reused"):
                backend.records([shard])
        assert not client.called("close")

        # Preload also retains buffer and client on an unretired PUT failure.
        with pytest.raises(RuntimeError, match="result=-800"):
            mooncake.preload(directory, tmp_path / "out" / "manifest.json", MASTER, "tcp")
        put_client = store.clients[1]
        assert not put_client.called("unregister_buffer")
        assert not put_client.called("close")
        assert len(retained) == 2
    finally:
        for _, buf, handle in retained[1:]:
            buf.close()
            handle.close()


@pytest.mark.parametrize("result, retired", [(mooncake._OBJECT_ALREADY_EXISTS, True),
                                             (mooncake._NO_AVAILABLE_HANDLE, True), (-800, False), (-1, False)])
def test_failed_preload_gives_its_client_up_only_after_the_transfer_retired(store, retained, tmp_path, result, retired):
    (tmp_path / "model.safetensors").write_bytes(b"abcd")
    manifest = tmp_path / "out" / "manifest.json"
    store.transfer_result = result
    try:
        with pytest.raises(RuntimeError, match=f"result={result}"):
            mooncake.preload(tmp_path, manifest, MASTER, "tcp")
        client, = store.clients
        assert (client.closed, not client.registered, not retained) == (retired, retired, retired)
        assert not manifest.exists()
    finally:
        for _, buffer, source in retained:
            buffer.close()
            source.close()


def test_client_with_an_unretired_transfer_is_never_closed_unregistered_or_reused(store, retained, tmp_path, rng):
    directory = tmp_path / "weights"
    directory.mkdir()
    shard = directory / "model.safetensors"
    shard.write_bytes(b"abcd")
    manifest = tmp_path / "manifest.json"
    mooncake.preload(directory, manifest, MASTER, "tcp")
    buffer = ctypes.create_string_buffer(4)
    address = ctypes.addressof(buffer)
    read = [(0, 0, 4, 0)]
    for _ in range(60):
        steps = rng.choices(("read", "missing", "unretired", "drain", "reuse"), k=rng.randint(1, 12))
        store.transfer_result = None
        with MooncakeBackend(manifest) as backend:
            records = backend.records([shard])
            reader = backend.reader([shard], records)
            client = store.clients[-1]
            unretired = False
            for step in steps:
                unregistered = len(client.called("unregister_buffer"))
                if step == "read":
                    store.transfer_result = None
                    buffer.raw = bytes(4)
                    reader(address, 4, read)
                    assert buffer.raw == b"abcd"
                elif step in ("missing", "unretired"):
                    store.transfer_result = FakeStore.OBJECT_NOT_FOUND if step == "missing" else rng.choice(
                        UNRETIRED_READS)
                    with pytest.raises(RuntimeError, match="Fail to read Mooncake ranges"):
                        reader(address, 4, read)
                    unretired = unretired or step == "unretired"
                elif step == "drain" and unretired:
                    with pytest.raises(RuntimeError, match="still be writing"):
                        reader(address, 4, [])
                elif step == "drain":
                    reader(address, 4, [])
                    assert not client.registered, steps
                elif unretired:
                    with pytest.raises(RuntimeError, match="cannot be reused"):
                        backend.reader([shard], records)
                else:
                    assert backend.records([shard]) == records, steps
                if unretired:
                    assert len(client.called("unregister_buffer")) == unregistered, steps
                    assert any(kept[0] is client for kept in retained), steps
        # Leaving the backend closes the client unless a transfer may still use it.
        assert client.closed != unretired, steps


@pytest.mark.parametrize("chunk_bytes", [1, 7, 64, 4096])
def test_reader_returns_the_bytes_of_the_files_that_preload_stored(store, tmp_path, monkeypatch, rng, chunk_bytes):
    monkeypatch.setattr(mooncake, "_CHUNK_BYTES", chunk_bytes)
    directory = tmp_path / "weights"
    directory.mkdir()
    files = [
        (directory / f"{index}.safetensors", rng.randbytes(rng.randint(1, 5 * chunk_bytes + 1))) for index in range(3)
    ]
    for path, content in files:
        path.write_bytes(content)
    manifest = tmp_path / "manifest.json"
    mooncake.preload(directory, manifest, MASTER, "tcp")
    # A reader numbers the files in the order that the plan lists them in.
    rng.shuffle(files)
    paths = [path for path, _ in files]
    capacity = 256
    buffer = ctypes.create_string_buffer(capacity)
    address = ctypes.addressof(buffer)
    with MooncakeBackend(manifest) as backend:
        reader = backend.reader(paths, backend.records(paths))
        client = store.clients[-1]
        for _ in range(60):
            # Ranges of any files, some empty, to targets that leave gaps: the bytes between them stay as they were.
            requests, before, target = [], rng.randbytes(capacity), rng.randint(0, 8)
            expected = bytearray(before)
            while True:
                file_index = rng.randrange(len(files))
                content = files[file_index][1]
                offset = rng.randint(0, len(content))
                size = rng.randint(0, min(len(content) - offset, 48))
                if target + size > capacity:
                    break
                requests.append((file_index, offset, size, target))
                expected[target:target + size] = content[offset:offset + size]
                target += size + rng.randint(0, 8)
            rng.shuffle(requests)
            buffer.raw = before
            reader(address, capacity, requests)
            assert buffer.raw == bytes(expected), requests
        reader(address, capacity, [])
        assert not client.registered
    assert client.closed


def test_deferred_load_rejects_retargeted_symlink_to_same_sized_shard(machine, store, tmp_path):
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

    with MooncakeBackend(manifest) as backend:
        loader = machine.prepare(link, backend=backend)
        client, = store.clients
        assert not client.called("get_into_ranges")
        link.unlink()
        link.symlink_to(shard_b)
        with pytest.raises(ValueError, match="Mooncake checkpoint changed"), loader:
            pytest.fail("open succeeded")
        assert not client.called("get_into_ranges")
