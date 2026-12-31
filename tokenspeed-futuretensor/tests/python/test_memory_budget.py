"""Memory limits for individual and cooperating ranks."""

import io
import os
import re
import tempfile
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import cgroup_limits

from support import byte_tensors
from support import gpus
from support import rank_of_group
from support import run_ranks
from support import write_safetensors

MIB = 1 << 20


def prepare(path, *, host, device_free, free_memory_fraction, device="cuda:0", **arguments):
    """Prepare a loader on a machine that reports `host` as /proc/meminfo and `device_free` free device bytes.

    Either can be the exception that asking raises.
    """
    real_open = open

    def open_file(file, *args, **kwargs):
        if file != "/proc/meminfo":
            return real_open(file, *args, **kwargs)
        if isinstance(host, Exception):
            raise host
        return io.StringIO(host)

    if isinstance(device_free, Exception):
        free_bytes = mock.Mock(side_effect=device_free)
    else:
        free_bytes = mock.Mock(return_value=(device_free, 2 * device_free))
    arguments.setdefault("chunk_size", MIB)
    arguments.setdefault("io_depth", 1)
    memory = mock.patch.object(torch.cuda, "mem_get_info", free_bytes)
    with memory, mock.patch("builtins.open", open_file), mock.patch.object(torch.cuda, "device"):
        return safe_open(path,
                         device,
                         backend=Backend.MMAP,
                         load_now=False,
                         free_memory_fraction=free_memory_fraction,
                         **arguments)


@pytest.fixture(name="large")
def large_fixture(tmp_path):
    """A file with one tensor of 128 MiB, and the smallest device buffer that loads it."""
    path = write_safetensors(tmp_path / "large.safetensors", byte_tensors({"weight": 128 * MIB}), hole=128 * MIB)
    return path, 256 * MIB


def test_single_rank_mmap_defaults_respect_cgroup_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(64)))
    monkeypatch.setattr(cgroup_limits, "query_limits", lambda: (((8, 1),), ((24 * MIB, 1),)))

    path = write_safetensors(tmp_path / "weights.safetensors",
                             byte_tensors({
                                 "a": 8 * MIB,
                                 "b": 8 * MIB
                             }),
                             hole=16 * MIB)
    loader = prepare(path,
                     host="MemAvailable: 1048576 kB\n",
                     device_free=1024 * MIB,
                     free_memory_fraction=0.5,
                     chunk_size=8 * MIB,
                     io_depth=None)
    assert loader.io_depth == 4
    assert loader.staging_buffer_size == 12 * MIB


def test_fraction_of_the_free_memory_is_the_budget(large):
    path, device_buffer_size = large
    machine = dict(host="MemAvailable: 1048576 kB\n", device_free=1024 * MIB, device_buffer_size=device_buffer_size)
    assert prepare(path, free_memory_fraction=0.75, **machine).device_buffer_size == device_buffer_size
    with pytest.raises(ValueError, match=f"Invalid device_buffer_size=.*, exceeds resource budget={255 * MIB}$"):
        prepare(path, free_memory_fraction=255 / 1024, **machine)


def test_swap_does_not_count_as_host_memory(large):
    path, device_buffer_size = large
    with pytest.raises(ValueError, match=f"staging_buffer_size={64 * MIB}, must be at least"):
        prepare(path,
                host="MemAvailable: 65536 kB\nSwapFree: 999999999 kB\n",
                device_free=1024 * MIB,
                free_memory_fraction=1.0,
                device_buffer_size=device_buffer_size)


@pytest.mark.parametrize("host", [
    "MemAvailable: 0 kB\n",
    "MemTotal: 1048576 kB\n",
    "MemAvailable: plenty kB\n",
    OSError("no meminfo"),
],
                         ids=["nothing free", "no MemAvailable", "not a number", "unreadable"])
def test_host_without_known_free_memory_has_no_budget(weights, host):
    with pytest.raises(ValueError, match="staging_buffer_size=0, must be at least"):
        prepare(weights, host=host, device_free=1024 * MIB, free_memory_fraction=0.1)


# (tensor MiB, per-rank overrides, expected verdict on both ranks)
VERDICTS = {
    "fits": (16, {}, "^accepted$"),
    "device buffer is over the budget": (64, {}, "Invalid device_buffer_size=.*, exceeds resource budget"),
    "fractions differ": (16, {
        0: dict(free_memory_fraction=0.25)
    }, "free_memory_fraction must be identical"),
    "fraction of zero": (16, {
        0: dict(free_memory_fraction=0.0)
    }, "free_memory_fraction must be in"),
    "host memory unknown": (16, {
        0: dict(host=OSError("no meminfo"))
    }, "staging_buffer_size=0, must be at least"),
    "device memory unknown": (16, {
        1: dict(device_free=RuntimeError("no device"))
    }, "Fail to query device memory"),
}


@gpus(2)
def test_ranks_come_to_the_same_verdict():
    run_ranks(reach_verdicts)


def reach_verdicts():
    with rank_of_group("nccl") as (rank, device), tempfile.TemporaryDirectory() as directory:
        for case, (mebibytes, differences, expected) in VERDICTS.items():
            size = mebibytes * MIB
            path = write_safetensors(os.path.join(directory, "weights.safetensors"),
                                     byte_tensors({"weight": size}),
                                     hole=size)
            reported = dict(host="MemAvailable: 1048576 kB\n", device_free=64 * MIB, free_memory_fraction=0.5)
            reported.update(differences.get(rank, {}))
            try:
                prepare(path, device=device, process_group=dist.group.WORLD, device_buffer_size=2 * size, **reported)
                verdict = "accepted"
            except (ValueError, RuntimeError) as error:
                verdict = str(error)
            verdicts = [None, None]
            dist.all_gather_object(verdicts, verdict)
            assert all(re.search(expected, verdict) for verdict in verdicts), (case, verdicts)
