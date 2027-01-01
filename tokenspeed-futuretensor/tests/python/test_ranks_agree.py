"""Agreement on headers, selections and settings across ranks."""

# pylint: disable=protected-access

from dataclasses import replace
import os
import re
import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest
import torch.distributed as dist

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import budget_plan as resources
from futuretensor._runtime import loading as loader_module

from support import byte_tensors
from support import gpus
from support import rank_of_group
from support import run_ranks
from support import write_safetensors

BOTH_BACKENDS = ["gloo", pytest.param("nccl", marks=gpus(2))]
PAGE = os.sysconf("SC_PAGE_SIZE")


def unopened(group, device, **state):
    """A loader that only knows its group, in the state the test gives it."""
    loader = safe_open.__new__(safe_open)
    vars(loader).update(_process_group=group,
                        _rank=dist.get_rank(group),
                        _world_size=dist.get_world_size(group),
                        _device=device,
                        **state)
    return loader


def with_settings(group, device, **differences):
    """As a loader is when the ranks compare their settings, with the fingerprint of the tensors it found."""
    settings = dict(backend=Backend.URING,
                    chunk_size=8 << 20,
                    io_depth=2,
                    staging_buffer_size=64 << 20,
                    device_buffer_size=64 << 20,
                    _index=SimpleNamespace(fingerprint=(-7, 1 << 62)),
                    _keep_transfer_window=False,
                    _kept_window_size=0)
    return unopened(group, device, **settings | differences)


DIFFERENCES = [
    (dict(device_buffer_size=128 << 20), "device_buffer_size"),
    (dict(staging_buffer_size=128 << 20), "staging_buffer_size"),
    (dict(chunk_size=4 << 20), "chunk_size"),
    (dict(io_depth=3), "io_depth"),
    (dict(backend=Backend.MMAP), "backend"),
    (dict(_keep_transfer_window=True), "keep_transfer_window"),
    # Comparing only the low 32 bits would miss this mismatch.
    (dict(_index=SimpleNamespace(fingerprint=(-7, (1 << 62) + (1 << 32)))), "tensors"),
    (dict(page_size=2 * PAGE), "page_size"),
    (dict(io_depth=3, chunk_size=4 << 20), "chunk_size, io_depth"),
]


@pytest.mark.parametrize("backend", BOTH_BACKENDS)
def test_ranks_compare_their_settings(backend):
    run_ranks(compare_settings, backend)


def compare_settings(backend):
    with rank_of_group(backend) as (rank, device):
        world = dist.group.WORLD
        loader = with_settings(world, device, _remaining_tensors=rank, selected_tensor_size=rank * 128)
        assert loader._check_open_params_match_across_ranks(bytes([1, 0]))
        assert not loader._check_open_params_match_across_ranks(bytes([1, rank]))

        for difference, names in DIFFERENCES:
            difference = dict(difference) if rank == 1 else {}
            page_size = difference.pop("page_size", PAGE)
            loader = with_settings(world, device, **difference)
            with (mock.patch.object(loader_module.os, "sysconf", return_value=page_size),
                  pytest.raises(ValueError, match=f"^Loader open parameters differ across ranks: {names}$")):
                loader._check_open_params_match_across_ranks(b"")

        alone = dist.new_group(ranks=[1], backend=backend)
        if rank == 1:
            with mock.patch.object(dist, "all_reduce") as reduce:
                with_settings(alone, device)._check_open_params_match_across_ranks(b"")
            assert not reduce.called


def test_header_one_rank_cannot_use_fails_the_open_on_every_rank():
    run_ranks(read_headers)


def read_headers():
    """Each rank reads its own copy of the files; rank 0's copies are the faulty ones."""
    with rank_of_group("gloo") as (rank, device), tempfile.TemporaryDirectory() as directory:

        def copies(**headers):
            return [
                write_safetensors(os.path.join(directory, name), header, bytes(16)) for name, header in headers.items()
            ]

        def read(paths):
            loader = unopened(dist.group.WORLD, device, _paths=paths, _row_ranges={})
            loader._raise_if_any_rank_failed(loader_module._failure_of(loader._index_tensors),
                                             "Fail to read safetensors metadata")
            return loader

        tensor = byte_tensors({"x": 4})
        for names in ("a", "abc"):
            loader = read(copies(**{name: byte_tensors({name: 4}) for name in names}))
            assert loader.keys() == list(names)

        good = copies(a=byte_tensors({"a": 4}), b=byte_tensors({"b": 4}))
        faulty = {
            "Duplicate tensor='x' in '.*/a' and '.*/b'": dict(a=tensor, b=tensor),
            "Invalid safetensors file='.*/b': header is not a JSON object": dict(a=tensor, b=[]),
        }
        for reason, headers in faulty.items():
            paths = copies(**headers) if rank == 0 else good
            with pytest.raises(ValueError if rank == 0 else RuntimeError,
                               match=reason if rank == 0 else "^Fail to read safetensors metadata on another rank$"):
                read(paths)

        if rank == 0:
            os.remove(good[1])
        with pytest.raises(FileNotFoundError if rank == 0 else RuntimeError,
                           match=re.escape(good[1]) if rank == 0 else "on another rank"):
            read(good)


@gpus(2)
def test_ranks_settle_on_the_same_settings_or_fail_together():
    run_ranks(settle)


def settle():
    with rank_of_group("nccl") as (rank, device), tempfile.TemporaryDirectory() as directory:
        world = dist.group.WORLD
        sizes = {"weight": 1 << 20} | {f"other{i}": 15 << 20 for i in range(5)}
        path = write_safetensors(os.path.join(directory, "weights.safetensors"),
                                 byte_tensors(sizes),
                                 hole=sum(sizes.values()))

        def prepare(**arguments):
            return safe_open(path, **dict(device=rank, process_group=world, load_now=False) | arguments)

        def counted(collective):
            return mock.patch.object(loader_module.dist, collective, wraps=getattr(dist, collective))

        alone = dist.new_group(ranks=[1], backend="nccl")
        if rank == 1:
            with counted("all_reduce") as reduces, counted("all_gather_into_tensor") as gathers:
                prepare(process_group=alone, backend=Backend.MMAP)
            assert (reduces.call_count, gathers.call_count) == (0, 0)

        report = resources.RankReport((resources.Scope(1, 16, 2 << 30),), 256 << 20, 0.5)
        with (mock.patch.object(resources, "inspect_rank", return_value=report), counted("all_reduce") as
              reduces, counted("all_gather_into_tensor") as gathers):
            loader = prepare(backend=None if rank == 0 else Backend.MMAP, tensor_filter=["weight"])
        assert (reduces.call_count, gathers.call_count) == (4, 0)
        assert (loader.backend, loader.io_depth, loader.device_buffer_size) == (Backend.MMAP, 4, 128 << 20)
        settled = (loader.chunk_size, loader.io_depth, loader.staging_buffer_size, loader.device_buffer_size,
                   loader._plan.targeted_sizes(), loader._remaining_tensors)
        everyones = [None, None]
        dist.all_gather_object(everyones, settled)
        assert everyones[0] == everyones[1], everyones

        scopes = (resources.Scope(1, 32, 512 << 20), resources.Scope(2 + rank, cpus=12), resources.Scope(4, cpus=14),
                  resources.Scope(5, memory=300 << 20))
        report = resources.RankReport(scopes, 64 << 20, 0.5)
        with (mock.patch.object(resources, "inspect_rank", return_value=report), counted("all_reduce") as
              reduces, counted("all_gather_into_tensor") as gathers):
            # Each rank can use half its share of the 300 MiB limit.
            loader = prepare(backend=Backend.MMAP, chunk_size=32 << 20)
        assert (reduces.call_count, gathers.call_count) == (4, 0)
        assert (loader.io_depth, loader.staging_buffer_size, loader.device_buffer_size) == (3, 75 << 20, 32 << 20)

        # Rank 1's child caps CPUs at six, while the shared parent caps memory at 150 MiB per rank.
        if rank == 1:
            report = replace(report, scopes=scopes + (resources.Scope(6, cpus=6), resources.Scope(7, memory=200 << 20)))
        with (mock.patch.object(resources, "inspect_rank", return_value=report), counted("all_reduce") as
              reduces, counted("all_gather_into_tensor") as gathers):
            budget = resources.settle_resources(world, device=device, memory_fraction=0.5)
        assert (reduces.call_count, gathers.call_count) == (2, 0)
        assert budget == resources.ResourceBudget(allow_cpus=6, allow_host=75 << 20, allow_gpu=32 << 20, local_ranks=2)

        with (mock.patch.object(resources,
                                "current_boot_uuid",
                                side_effect=OSError("no boot ID") if rank == 1 else None,
                                wraps=resources.current_boot_uuid),
              pytest.raises(OSError if rank == 1 else RuntimeError,
                            match="no boot ID" if rank == 1 else "Fail to open on rank=1")):
            prepare(backend=Backend.MMAP)

        native = loader_module._C
        with (mock.patch.object(native, "uring_unavailable_reason", return_value="" if rank == 0 else "kernel too old"),
              mock.patch.object(native, "is_file_in_memory", return_value=False),
              pytest.raises(RuntimeError,
                            match="Fail to select a storage backend usable by all ranks"
                            if rank == 0 else "Fail to use backend=URING: kernel too old")):
            prepare(backend=Backend.URING)

        for name, value in (("tensor_filter", "weight"), ("io_depth", 0), ("staging_buffer_size", -1),
                            ("device_buffer_size", -1), ("staging_buffer_size",
                                                         1 << 63), ("device", "cpu"), ("device", "cuda:99")):
            with pytest.raises((ValueError, TypeError) if rank == 1 else RuntimeError,
                               match=name if rank == 1 else "^Fail to open on rank=1, see the error of that rank$"):
                prepare(backend=Backend.MMAP, **({name: value} if rank == 1 else {}))
