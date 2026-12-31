"""Fixtures for preparing loaders without a GPU and selecting usable storage."""

# pylint: disable=protected-access

from contextlib import nullcontext
from dataclasses import replace
import functools
import os
import random
import tempfile
import zlib

import pytest
from safetensors.torch import save_file
import torch

from futuretensor import safe_open
from futuretensor._runtime import cgroup_limits
from futuretensor._runtime import loading as loader_module
from futuretensor._runtime.budget_plan import ResourceBudget

import support


def pytest_addoption(parser):
    parser.addoption("--expect-gpus",
                     type=int,
                     default=None,
                     metavar="COUNT",
                     help="fail every skipped test except those that need more than COUNT GPUs; "
                     "CI passes the GPU count of its runner, so that a test it should run cannot skip unnoticed")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpus(count): the test needs this many GPUs and is skipped on a host with fewer")


def gpus_needed(item):
    """The GPUs a test asked for with `support.gpus`, zero if it runs without one."""
    return max((mark.args[0] for mark in item.iter_markers("gpus")), default=0)


@functools.cache
def gpu_count():
    return torch.cuda.device_count()


def pytest_collection_modifyitems(items):
    for item in items:
        needed = gpus_needed(item)
        if needed > gpu_count():
            item.add_marker(pytest.mark.skip(reason=f"needs {needed} GPU(s)"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """With --expect-gpus, report a skip as a failure unless the test needs more GPUs than expected."""
    del call
    report = yield
    expected = item.config.getoption("--expect-gpus")
    if expected is not None and report.skipped and not hasattr(report, "wasxfail"):
        # The GPU count skipped the test only if this host has fewer: one that ran and then skipped has another reason.
        if gpus_needed(item) <= max(expected, gpu_count()):
            reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else str(report.longrepr)
            report.outcome = "failed"
            report.longrepr = f"Unexpected skip with --expect-gpus={expected}: {reason}"
    return report


@pytest.fixture(autouse=True)
def isolated_from_the_shell(request, monkeypatch, tmp_path):
    """Keep the settings and cgroup of the shell that runs the tests out of them, and their files out of its home."""
    # A test on GPUs keeps NCCL_*: the ranks it starts need this host's settings to reach one another over NCCL.
    cleared = ("FUTURETENSOR_",) if gpus_needed(request.node) else ("FUTURETENSOR_", "NCCL_")
    for name in list(os.environ):
        if name.startswith(cleared):
            monkeypatch.delenv(name)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    if "host_cgroup" not in request.fixturenames:
        # No cgroup v2 mount is visible: a rank finds no limit unless the test makes a hierarchy or names the limits.
        monkeypatch.setattr(cgroup_limits, "mount_points", lambda: [])
        monkeypatch.setattr(cgroup_limits, "_membership", lambda: [])


@pytest.fixture(name="host_cgroup")
def host_cgroup_fixture():
    """Asked for by a test of this machine's own cgroup, which `isolated_from_the_shell` then leaves visible."""


@pytest.fixture(name="rng")
def rng_fixture(request):
    """A random generator with the same seed in every run of a test. Pytest shows the seed when the test fails."""
    seed = zlib.crc32(f"{request.module.__name__}::{request.node.name}".encode())
    print(f"rng seed={seed}")
    return random.Random(seed)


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
