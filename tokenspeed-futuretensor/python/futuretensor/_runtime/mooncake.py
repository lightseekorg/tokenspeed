"""Read immutable safetensors shards from a standalone Mooncake Store."""

import contextlib
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading

import torch.distributed as dist

from futuretensor._runtime.devices import device_module

# Store keys are immutable. Keep individual transfers below the Store segment size.
_CHUNK_BYTES = 16 << 20
_MANIFEST_VERSION = 1
# Return codes from Mooncake Store that guarantee no native transfer remains in flight.
_OBJECT_NOT_FOUND = -704
_OBJECT_ALREADY_EXISTS = -705
_NO_AVAILABLE_HANDLE = -200
_RETIRED_PUT_RESULTS = frozenset((0, _OBJECT_ALREADY_EXISTS, _NO_AVAILABLE_HANDLE))

_RETENTION_LOCK = threading.Lock()
# Unretired transfers may still read or write registered host buffers; keep them and their clients alive.
_RETAINED_TRANSFERS = []
_RETAINED_STORE_IDS = set()


def _retain_transfer(store, *resources):
    with _RETENTION_LOCK:
        _RETAINED_STORE_IDS.add(id(store))
        _RETAINED_TRANSFERS.append((store, *resources))


def _is_store_retained(store):
    with _RETENTION_LOCK:
        return id(store) in _RETAINED_STORE_IDS


def _manifest_path(directory):
    override = os.environ.get("FUTURETENSOR_MOONCAKE_MANIFEST")
    if override:
        return Path(override)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    key = hashlib.sha256(os.fsencode(Path(directory).resolve())).hexdigest()
    return cache / "futuretensor" / "mooncake" / f"{key}.json"


def _local_host(master):
    host, port = master.rsplit(":", 1)
    family, _, _, _, target = socket.getaddrinfo(host.strip("[]"), int(port), type=socket.SOCK_DGRAM)[0]
    with socket.socket(family, socket.SOCK_DGRAM) as route:
        route.connect(target)
        return route.getsockname()[0]


def _numa_node(device_path):
    try:
        return int((device_path / "numa_node").read_text(encoding="ascii"))
    except (OSError, ValueError):
        return -1


def _gpu_numa_node(device):
    properties = device_module(device).get_device_properties(device)
    try:
        address = f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:{properties.pci_device_id:02x}.0"
    except AttributeError:
        # Not every accelerator reports a PCI address.
        return -1
    return _numa_node(Path("/sys/bus/pci/devices") / address)


def _rdma_devices(device=None):
    # On mixed fabrics, avoid advertising Ethernet ports to InfiniBand peers.
    devices = set()
    for port in Path("/sys/class/infiniband").glob("*/ports/*"):
        layer = (port / "link_layer").read_text(encoding="ascii").strip()
        state = (port / "state").read_text(encoding="ascii").strip()
        if layer == "InfiniBand" and state.endswith(": ACTIVE"):
            devices.add(port.parents[1].name)
    # All ranks can share a CPU mask, so staging pages alone do not identify the GPU's local NICs.
    if device is not None and len(devices) > 1:
        node = _gpu_numa_node(device)
        if node >= 0:
            local = {name for name in devices if _numa_node(Path("/sys/class/infiniband") / name / "device") == node}
            devices = local or devices
    return ",".join(sorted(devices))


@contextlib.contextmanager
def _connect(master, protocol, device=None):
    from mooncake.store import MooncakeDistributedStore  # pylint: disable=import-outside-toplevel

    store = MooncakeDistributedStore()
    host = os.environ.get("FUTURETENSOR_MOONCAKE_HOST") or _local_host(master)
    devices = os.environ.get("FUTURETENSOR_MOONCAKE_DEVICES", "")
    if not devices and protocol == "rdma":
        devices = _rdma_devices(device)
    result = store.setup(host, "P2PHANDSHAKE", 0, 0, protocol, devices, master)
    if result != 0:
        raise RuntimeError(f"Fail to connect to Mooncake master '{master}': status={result}")
    try:
        yield store
    finally:
        if not _is_store_retained(store):
            store.close()


def _identity(stat):
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def _put(store, buffer, digest, *, put_config, retained_handles=()):
    size = len(buffer)
    address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    offsets = range(0, size, _CHUNK_BYTES)
    keys = [f"futuretensor/v1/{digest}/{offset}" for offset in offsets]
    addresses = [address + offset for offset in offsets]
    sizes = [min(_CHUNK_BYTES, size - offset) for offset in offsets]
    status = store.register_buffer(address, size)
    if status != 0:
        raise RuntimeError(f"Fail to register {size} bytes with Mooncake: status={status}")
    retired = False
    try:
        results = store.batch_put_from(keys, addresses, sizes, put_config)
        retired = len(results) == len(keys) and all(
            type(result) is int and result in _RETIRED_PUT_RESULTS for result in results)
        if len(results) != len(keys):
            raise RuntimeError(f"Fail to transfer Mooncake shard: result_count={len(results)}, expected={len(keys)}")
        for key, actual in zip(keys, results, strict=True):
            if actual != 0:
                raise RuntimeError(f"Fail to transfer Mooncake key '{key}': result={actual}, expected=0")
    finally:
        if retired:
            status = store.unregister_buffer(address)
            if status != 0:
                message = f"Fail to unregister Mooncake buffer: status={status}"
                if sys.exception() is None:
                    raise RuntimeError(message)
                sys.exception().add_note(message)
        else:
            _retain_transfer(store, buffer, *retained_handles)


def _store_shards(paths, master, protocol):
    from mooncake.store import ReplicateConfig  # pylint: disable=import-outside-toplevel

    config = ReplicateConfig()
    config.with_hard_pin = True
    files = {}
    with _connect(master, protocol) as store:
        for path in paths:
            source = path.open("rb")
            buffer = None
            try:
                buffer = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY)
                identity = _identity(os.fstat(source.fileno()))
                digest = hashlib.sha256(buffer).hexdigest()
                _put(store, buffer, digest, put_config=config, retained_handles=(source,))
                if _identity(path.stat()) != identity:
                    raise RuntimeError(f"Checkpoint changed while caching '{path}'")
                files[str(path.resolve())] = [identity, digest]
            finally:
                if not _is_store_retained(store):
                    if buffer is not None:
                        buffer.close()
                    source.close()
    return files


def _shard_paths(directory):
    paths = sorted(directory.glob("*.safetensors"))
    if not paths:
        raise ValueError(f"No safetensors files in '{directory}'")
    return paths


def _distributed_preload(directory, master, protocol, group):
    rank = dist.get_rank(group)
    size = dist.get_world_size(group)
    try:
        paths = _shard_paths(directory)
        local = paths[rank::size]
        records = _store_shards(local, master, protocol) if local else {}
        result = (records, None)
    except Exception as error:  # pylint: disable=broad-exception-caught
        # A failed worker must still join the collective so peers can abort publication.
        result = ({}, f"rank={rank}: {error}")
    results = [None] * size
    dist.all_gather_object(results, result, group=group)
    files = {}
    for records, failure in results:
        if failure is not None:
            raise RuntimeError(f"Fail to preload Mooncake checkpoint on {failure}")
        if files.keys() & records.keys():
            raise RuntimeError("Duplicate shard across Mooncake preload workers")
        files.update(records)
    if rank != 0:
        return None
    if set(files) != {str(path.resolve()) for path in _shard_paths(directory)}:
        raise RuntimeError("Checkpoint shard list differs across preload workers")
    for path, (identity, _) in files.items():
        if _identity(os.stat(path)) != identity:
            raise RuntimeError(f"Checkpoint changed while caching '{path}'")
    return files


def preload(directory, manifest, master, protocol, *, process_group=None):
    """Publish the manifest only after every shard has reached the providers."""
    directory = Path(directory)
    if manifest is None:
        manifest = _manifest_path(directory)
        manifest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        manifest = Path(manifest)
        manifest.parent.mkdir(parents=True, exist_ok=True)
    if process_group is None:
        files = _store_shards(_shard_paths(directory), master, protocol)
    else:
        files = _distributed_preload(directory, master, protocol, process_group)
        if files is None:
            return
    data = dict(version=_MANIFEST_VERSION, master=master, protocol=protocol, files=files)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=manifest.parent, delete=False) as output:
            temp_path = output.name
            json.dump(data, output)
        os.replace(temp_path, manifest)
        temp_path = None
    except BaseException as error:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError as cleanup_error:
                error.add_note(f"Fail to remove temporary manifest '{temp_path}': {cleanup_error}")
        raise


class MooncakeBackend:
    """Share a Store connection across safe_open calls."""

    name = "MOONCAKE"
    value = 3

    @classmethod
    def for_checkpoint(cls, directory):
        """Find the manifest published by the preloader for this checkpoint."""
        return cls(_manifest_path(directory))

    def __init__(self, manifest):
        self._manifest = Path(manifest)
        self._stack = None
        self._files = None
        self._store = None

    def __enter__(self):
        self._stack = contextlib.ExitStack()
        return self

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        self._store = None
        return stack.__exit__(*exc)

    def records(self, paths, device=None):
        """Defer setup until safe_open can report local errors to every rank."""
        if self._stack is None:
            raise RuntimeError("Use MooncakeBackend as a context manager")
        if self._store is None:
            if not self._manifest.is_file():
                raise FileNotFoundError(f"No Mooncake manifest at '{self._manifest}', "
                                        "preload the checkpoint with python -m futuretensor.mooncake")
            data = json.loads(self._manifest.read_text(encoding="utf-8"))
            if data["version"] != _MANIFEST_VERSION:
                raise ValueError(f"Unsupported Mooncake manifest version={data['version']}")
            self._files = data["files"]
            self._store = self._stack.enter_context(_connect(data["master"], data["protocol"], device))
        if _is_store_retained(self._store):
            raise RuntimeError("Mooncake client cannot be reused after an unretired transfer failure")
        records = []
        for path in paths:
            resolved = Path(path).resolve()
            record = self._files.get(str(resolved))
            if record is None or record[0] != _identity(resolved.stat()):
                raise ValueError(f"No matching Mooncake checkpoint for '{resolved}'")
            records.append((str(resolved), record[1]))
        return records

    def reader(self, paths, records):
        """Bind immutable Store keys to the file order used by the native plan."""
        if self.records(paths) != records:
            raise ValueError("Mooncake checkpoint changed before loading")
        return _RangeReader(self._store, [digest for _, digest in records])


class _RangeReader:
    """Workers share one staging registration. An empty batch follows the last worker."""

    def __init__(self, store, digests):
        self._store = store
        self._digests = digests
        self._registration_lock = threading.Lock()
        self._registered = False

    def __call__(self, address, capacity, requests):
        if not requests:
            self._drain(address)
            return
        with self._registration_lock:
            if not self._registered:
                status = self._store.register_buffer(address, capacity)
                if status != 0:
                    raise RuntimeError(f"Fail to register {capacity} bytes with Mooncake: status={status}")
                self._registered = True
        groups = {}
        for file_index, offset, remaining, target in requests:
            while remaining:
                source = offset % _CHUNK_BYTES
                count = min(remaining, _CHUNK_BYTES - source)
                key = f"futuretensor/v1/{self._digests[file_index]}/{offset - source}"
                targets, sources, sizes = groups.setdefault(key, ([], [], []))
                targets.append(target)
                sources.append(source)
                sizes.append(count)
                offset += count
                target += count
                remaining -= count
        if not groups:
            return
        targets, sources, sizes = map(list, zip(*groups.values()))
        retired = False
        try:
            results = self._store.get_into_ranges([address], [list(groups)], [targets], [sources], [sizes])
            if results == [sizes]:
                retired = True
                return
            retired = (len(results) == 1 and len(results[0]) == len(sizes) and all(
                len(batch) == len(expected) and all(
                    type(n) is int and (n >= 0 or n == _OBJECT_NOT_FOUND)
                    for n in batch)
                for batch, expected in zip(results[0], sizes)))
            raise RuntimeError(f"Fail to read Mooncake ranges: result={results}, expected={[sizes]}")
        finally:
            if not retired:
                _retain_transfer(self._store)

    def _drain(self, address):
        if not self._registered:
            return
        if _is_store_retained(self._store):
            raise RuntimeError("Mooncake transfer may still be writing to staging")
        try:
            status = self._store.unregister_buffer(address)
            if status != 0:
                raise RuntimeError(f"Fail to unregister Mooncake buffer: status={status}")
        except BaseException:
            _retain_transfer(self._store)
            raise
        self._registered = False
