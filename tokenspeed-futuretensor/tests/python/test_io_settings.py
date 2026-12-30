"""Backend selection, queue depth and page cache policy."""

# pylint: disable=protected-access

from dataclasses import replace
import os

import pytest

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import budget_plan as resources
from futuretensor._runtime import loading as loader_module

PAGE = os.sysconf("SC_PAGE_SIZE")


def with_cpus(machine, cpus, ranks_on_host=1):
    machine.budget = replace(machine.budget, allow_cpus=cpus, local_ranks=ranks_on_host)


def test_uring_depth_is_shared_among_the_ranks_of_a_host(machine, weights):
    with_cpus(machine, 64, ranks_on_host=2)
    loader = machine.prepare(weights, backend=Backend.URING)
    assert (loader.backend, loader.io_depth, loader.chunk_size) == (Backend.URING, 256, 8 << 20)


@pytest.mark.parametrize("cpus, ranks_on_host, in_memory, io_depth", [
    (64, 1, False, 32),
    (64, 2, False, 32),
    (32, 1, False, 28),
    (8, 2, False, 4),
    (1, 8, False, 1),
    (64, 1, True, 32),
    (24, 1, True, 16),
    (1, 1, True, 1),
])
def test_mmap_depth_follows_the_cpu_budget(machine, weights, cpus, ranks_on_host, in_memory, io_depth):
    with_cpus(machine, cpus, ranks_on_host)
    machine.in_memory = in_memory
    loader = machine.prepare(weights, backend=Backend.MMAP)
    assert (loader.backend, loader.io_depth, loader.chunk_size) == (Backend.MMAP, io_depth, 2 << 20)


def test_explicit_settings_are_kept(machine, weights):
    loader = machine.prepare(weights, backend=Backend.MMAP, chunk_size=2 * PAGE, io_depth=7)
    assert (loader.chunk_size, loader.io_depth) == (2 * PAGE, 7)


@pytest.mark.parametrize("settings, error, reason", [
    (dict(chunk_size=loader_module.MAX_CHUNK_SIZE + 1, io_depth=1), ValueError, "chunk_size=.* after page alignment"),
    (dict(io_depth=0), ValueError, "io_depth=0, must be positive"),
    (dict(io_depth=-1), ValueError, "io_depth=-1, must be positive"),
    (dict(io_depth=loader_module.MAX_IO_DEPTH + 1), ValueError, "io_depth=.*must be at most"),
    (dict(chunk_size=float(PAGE)), TypeError, "chunk_size must be an int, got float"),
    (dict(io_depth=2.0), TypeError, "io_depth must be an int, got float"),
])
def test_unusable_setting_is_refused(machine, weights, settings, error, reason):
    with pytest.raises(error, match=reason):
        machine.prepare(weights, backend=Backend.URING, **settings)


def test_default_backend_is_mmap_with_a_warning_where_uring_is_missing(machine, weights):
    machine.uring_unavailable = "no io_uring here"
    with pytest.warns(RuntimeWarning, match="Fall back to backend=MMAP: no io_uring here") as warnings:
        loader = safe_open(weights, "cuda:0", load_now=False)
    assert loader.backend is Backend.MMAP
    assert [warning.filename for warning in warnings if warning.category is RuntimeWarning] == [__file__]
    with pytest.raises(RuntimeError, match="Fail to use backend=URING: no io_uring here"):
        machine.prepare(weights, backend=Backend.URING)


def test_files_in_memory_are_read_with_mmap_only(machine, weights, recwarn):
    machine.in_memory = True
    assert machine.prepare(weights).backend is Backend.MMAP
    assert not [warning for warning in recwarn if warning.category is RuntimeWarning]
    with pytest.raises(RuntimeError, match="Unsupported backend=URING for files in memory"):
        machine.prepare(weights, backend=Backend.URING)


def test_ranks_use_the_backend_every_rank_can_use(monkeypatch):
    process_group = object()

    def another_rank_lacks_uring(vote, op, group):
        assert group is process_group
        assert op == loader_module.dist.ReduceOp.MAX
        vote[0] = 512
        vote[1] = 1

    monkeypatch.setattr(loader_module.dist, "all_reduce", another_rank_lacks_uring)

    def select(requested):
        width, uring, mmap = resources.agree_io(100, True, requested is not Backend.URING, process_group, "cpu")
        assert width == 512
        budget = resources.ResourceBudget(8, 1024, 1024, 1, can_uring=uring, can_mmap=mmap)
        return loader_module.select_io_backend(requested, False, "", budget)

    with pytest.warns(RuntimeWarning, match="Fall back to backend=MMAP: URING is not available on every rank"):
        assert select(None) is Backend.MMAP
    with pytest.raises(RuntimeError, match="Fail to select a storage backend usable by all ranks"):
        select(Backend.URING)


@pytest.mark.parametrize("cached, total, block_device, other_ranks, backend", [
    (49, 100, True, True, Backend.URING),
    (50, 100, True, True, Backend.MMAP),
    (99, 100, False, True, Backend.URING),
    (100, 100, False, True, Backend.MMAP),
    (0, 0, False, True, Backend.URING),
    (100, 100, True, False, Backend.URING),
])
def test_default_backend_follows_the_page_cache(machine, weights, cached, total, block_device, other_ranks, backend):
    with_cpus(machine, 24)
    machine.page_cache, machine.other_ranks_in_memory = (cached, total, block_device), other_ranks
    loader = machine.prepare(weights)
    assert (loader.backend, loader.io_depth) == (backend, 16 if backend is Backend.MMAP else 512)
    assert machine.page_cache_queries == 1


@pytest.mark.parametrize("backend, io_depth", [(Backend.URING, 512), (Backend.MMAP, 20)])
def test_explicit_backend_does_not_ask_the_page_cache(machine, weights, backend, io_depth):
    with_cpus(machine, 24)
    machine.page_cache = (100, 100, True)
    loader = machine.prepare(weights, backend=backend)
    assert (loader.backend, loader.io_depth, machine.page_cache_queries) == (backend, io_depth, 0)


def test_page_cache_bytes_counts_what_was_read(direct_io_path):
    path = os.path.join(direct_io_path, "cold")
    size = 256 * PAGE
    with open(path, "wb") as stream:
        stream.write(os.urandom(size))
        stream.flush()
        os.fsync(stream.fileno())
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    native = loader_module._C
    assert native.page_cache_bytes([path])[:2] == (0, size)
    with open(path, "rb") as file:
        file.read()
    assert native.page_cache_bytes([path])[:2] == (size, size)
    assert native.page_cache_bytes([path, path + ".absent"]) == (0, 0, False)
