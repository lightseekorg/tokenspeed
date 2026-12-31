"""A Mooncake Store in memory, for tests that have no providers to reach."""

import ctypes
import sys
import types


class FakeClient:
    """One client of a `FakeStore`, with the methods of mooncake.store.MooncakeDistributedStore that the loader calls.

    It asserts what a real client leaves undefined: a call after close, and a transfer outside a registered buffer.
    """

    def __init__(self, store):
        self._store = store
        self.calls = []
        self.registered = {}
        self.closed = False

    def called(self, name):
        """The arguments of each call of the method `name`, in order."""
        return [arguments for method, *arguments in self.calls if method == name]

    def _record(self, name, *arguments):
        assert not self.closed, f"{name} on a closed client"
        self.calls.append((name, *arguments))

    def _check_registered(self, address, size):
        assert any(start <= address and address + size <= start + length
                   for start, length in self.registered.items()), f"transfer of {size} bytes outside registered buffers"

    def setup(self, *arguments):
        self._record("setup", *arguments)
        return 0

    def register_buffer(self, address, size):
        self._record("register_buffer", address, size)
        assert address not in self.registered, "buffer is already registered"
        self.registered[address] = size
        return 0

    def unregister_buffer(self, address):
        self._record("unregister_buffer", address)
        del self.registered[address]
        return 0

    def batch_put_from(self, keys, addresses, sizes, config):
        self._record("batch_put_from", keys, sizes, config.with_hard_pin)
        if self._store.transfer_result is not None:
            return [self._store.transfer_result] * len(keys)
        for key, address, size in zip(keys, addresses, sizes, strict=True):
            self._check_registered(address, size)
            self._store.objects[key] = ctypes.string_at(address, size)
        return [0] * len(keys)

    def get_into_ranges(self, addresses, keys, targets, sources, sizes):
        """Copy `sizes` bytes from `sources` in each key's object to `targets` in its buffer; return the bytes copied.

        An object that is missing gives the Store's code for that, and one that ends early gives fewer bytes.
        """
        self._record("get_into_ranges", keys, targets, sources, sizes)
        return [[self._read(address, *of_key)
                 for of_key in zip(*of_buffer, strict=True)]
                for address, *of_buffer in zip(addresses, keys, targets, sources, sizes, strict=True)]

    def _read(self, address, key, targets, sources, sizes):
        """Copy ranges of one object into the buffer at `address`; return the bytes copied, or the status, of each."""
        data = self._store.objects.get(key)
        counts = []
        for target, source, size in zip(targets, sources, sizes, strict=True):
            if self._store.transfer_result is not None:
                counts.append(self._store.transfer_result)
            elif data is None:
                counts.append(self._store.OBJECT_NOT_FOUND)
            else:
                found = data[source:source + size]
                self._check_registered(address + target, len(found))
                ctypes.memmove(address + target, found, len(found))
                counts.append(len(found))
        return counts

    def close(self):
        self._record("close")
        self.closed = True


class ReplicateConfig:  # pylint: disable=too-few-public-methods
    with_hard_pin = False


class FakeStore:
    """The objects that Mooncake Store providers hold, and the clients that connected to them."""

    OBJECT_NOT_FOUND = -704

    def __init__(self):
        self.objects = {}  # The bytes of each key.
        self.clients = []  # In the order they connected.
        self.transfer_result = None  # A status that every later transfer returns instead of moving bytes.

    def connect(self):
        self.clients.append(FakeClient(self))
        return self.clients[-1]

    def install(self, monkeypatch):
        """Make `import mooncake.store` give this store, with this host's address chosen so none is looked up."""
        package, module = types.ModuleType("mooncake"), types.ModuleType("mooncake.store")
        module.MooncakeDistributedStore = self.connect
        module.ReplicateConfig = ReplicateConfig
        package.store = module
        monkeypatch.setitem(sys.modules, "mooncake", package)
        monkeypatch.setitem(sys.modules, "mooncake.store", module)
        monkeypatch.setenv("FUTURETENSOR_MOONCAKE_HOST", "127.0.0.1")
