"""Fixtures for preparing loaders without a GPU and selecting usable storage."""

# pylint: disable=protected-access

from contextlib import nullcontext
from dataclasses import replace
import tempfile

import pytest
from safetensors.torch import save_file
import torch

from futuretensor import safe_open
from futuretensor._runtime import loading as loader_module
from futuretensor._runtime.budget_plan import ResourceBudget

import support


class Machine:
    """Simulated host and device resources for loader preparation."""

    def __init__(self):
        self.budget = ResourceBudget(64, 1 << 50, 1 << 50, 1)
        self.in_memory = False
        self.other_ranks_in_memory = True
        self.uring_unavailable = ""
        self.page_cache = (0, 0, True)
        self.page_cache_queries = 0

    def negotiate(self, process_group, *, device, memory_fraction, in_memory_files, can_uring, can_mmap, local_error):
        del process_group, device, memory_fraction, local_error
        return replace(self.budget,
                       can_uring=can_uring,
                       can_mmap=can_mmap,
                       in_memory_files=in_memory_files and self.other_ranks_in_memory)

    def query_page_cache(self, _):
        self.page_cache_queries += 1
        return self.page_cache

    def prepare(self, paths, **arguments):
        """Read headers and resolve settings without starting a load."""
        return safe_open(paths, "cuda:0", load_now=False, **arguments)


@pytest.fixture(name="machine")
def machine_fixture(monkeypatch):
    """Prepare a single rank without a GPU and fail on unexpected collectives."""
    machine = Machine()
    native = loader_module._C
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(native, "is_file_in_memory", lambda _: machine.in_memory)
    monkeypatch.setattr(native, "uring_unavailable_reason", lambda: machine.uring_unavailable)
    monkeypatch.setattr(native, "page_cache_bytes", machine.query_page_cache)
    monkeypatch.setattr(loader_module, "settle_resources", machine.negotiate)
    for collective in ("all_reduce", "all_gather_into_tensor"):
        monkeypatch.setattr(loader_module.dist, collective, lambda *_, **__: pytest.fail("one rank communicated"))
    return machine


@pytest.fixture
def weights(tmp_path):
    """Path of a file holding one tensor, `weight`, of 4096 bytes."""
    return support.write_safetensors(tmp_path / "weights.safetensors",
                                     support.byte_tensors({"weight": 4096}),
                                     hole=4096)


@pytest.fixture(name="save")
def save_fixture(tmp_path):

    def save(tensors):
        path = str(tmp_path / "model.safetensors")
        save_file(tensors, path)
        return path

    return save


@pytest.fixture(name="direct_io_path")
def direct_io_path_fixture():
    """A directory whose files can be read with O_DIRECT, which the default temporary directory may not be."""
    parent = support.direct_io_directory()
    if parent is None:
        pytest.skip("no directory that supports direct IO: the temporary, working and home directories do not")
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        yield directory


@pytest.fixture
def uring_path(direct_io_path):
    """A directory for files that a test reads with Backend.URING, where this host can."""
    reason = loader_module._C.uring_unavailable_reason()
    if reason:
        pytest.skip(f"io_uring is not available: {reason}")
    return direct_io_path
