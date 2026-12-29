"""Single-rank loading, view lifetimes and device selection."""

# pylint: disable=protected-access

import os

import pytest
from safetensors.torch import load_file
from safetensors.torch import save_file
import torch

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import loading as loader_module

from support import gpus
from support import run_ranks

pytestmark = gpus(1)
MIB = 1 << 20


@pytest.fixture(name="small")
def small_fixture(save):
    """Nine tensors of 256 bytes; the device buffer holds them all at once."""
    tensors = {f"row{index}": torch.arange(64, dtype=torch.float32) + index for index in range(9)}
    return save(tensors), tensors


@pytest.fixture(name="large", scope="module")
def large_fixture(tmp_path_factory):
    """Sixteen tensors of 4 MiB, and a device buffer that holds one of them in each of its two regions."""
    tensors = {f"block{index}": torch.full((MIB,), index, dtype=torch.float32) for index in range(16)}
    path = str(tmp_path_factory.mktemp("large") / "model.safetensors")
    save_file(tensors, path)
    return path, tensors, 8 * MIB + 16


@pytest.mark.skipif(not hasattr(torch, "float4_e2m1fn_x2"), reason="this PyTorch has no packed four-bit type")
def test_four_bit_tensors_are_what_safetensors_loads(save):
    # Two values to the byte: the last dimension in the header is twice that of the tensor.
    nibbles = torch.arange(256, dtype=torch.uint8)
    path = save({
        name: nibbles[:count].clone().view(shape).view(torch.float4_e2m1fn_x2)
        for name, count, shape in (("matrix", 256, (16, 16)), ("vector", 3, (3,)), ("empty", 0, (0,)))
    })
    reference = load_file(path)
    assert [tuple(reference[name].shape) for name in ("matrix", "vector", "empty")] == [(16, 16), (3,), (0,)]
    with safe_open(path, device=0) as loader:
        announced = {name: loader.get_tensor_metadata(name) for name in loader.keys()}
        loaded = dict(loader.tensors())
    assert loaded.keys() == reference.keys()
    for name, expected in reference.items():
        assert announced[name] == (loaded[name].dtype, loaded[name].shape) == (expected.dtype, expected.shape)
        assert torch.equal(loaded[name].cpu().view(torch.uint8), expected.view(torch.uint8)), name


@pytest.mark.parametrize("copy", [True, False])
def test_run_of_several_types_is_each_tensor_in_its_own_type(save, copy):
    # safetensors writes the widest type first. Both wider views must trim the 33-byte entry.
    tensors = {
        "wide": torch.arange(2, dtype=torch.float64),
        "half": torch.arange(6, dtype=torch.int16).view(2, 3),
        "bytes": torch.arange(5, dtype=torch.uint8),
        "none": torch.zeros((0, 4), dtype=torch.float64)
    }
    with safe_open(save(tensors), device=0, copy=copy) as loader:
        loaded = {name: tensor.cpu() for name, tensor in loader.tensors()}
    assert loaded.keys() == tensors.keys()
    for name, expected in tensors.items():
        assert loaded[name].dtype == expected.dtype and torch.equal(loaded[name], expected), name


def test_copies_do_not_share_memory(small):
    path, tensors = small
    with safe_open(path, device=0, copy=True) as loader:
        loaded = dict(loader.tensors())
    extents = sorted((tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes) for tensor in loaded.values())
    assert len(extents) == len(tensors)
    assert all(end <= next_begin for (_, end), (next_begin, _) in zip(extents, extents[1:])), extents


def test_copies_outlive_a_buffer_smaller_than_the_file(large):
    path, tensors, device_buffer_size = large
    with safe_open(path, device=0, copy=True, device_buffer_size=device_buffer_size) as loader:
        loaded = dict(loader.tensors())
    assert loaded.keys() == tensors.keys()
    for name, tensor in loaded.items():
        assert torch.equal(tensors[name], tensor.cpu()), name


def test_views_are_of_the_loaders_buffer(large):
    path, tensors, device_buffer_size = large
    where, kept = set(), {}
    with safe_open(path, 0, copy=False, device_buffer_size=device_buffer_size) as loader:
        for name, view in loader.tensors():
            where.add(view.data_ptr())
            kept[name] = view.clone()
    assert len(where) == 1
    assert kept.keys() == tensors.keys()
    for name, tensor in kept.items():
        assert torch.equal(tensors[name], tensor.cpu()), name


def test_view_is_valid_until_the_next_one_is_asked_for(small, monkeypatch):
    path, tensors = small
    monkeypatch.setattr(loader_module.buffer_sizing, "MAX_ENTRY_SIZE", 0)
    reader = torch.cuda.Stream(device=0)
    given_back = []
    with safe_open(path, 0, copy=False) as loader:
        native_loader = type(loader._native_loader)
        release = native_loader.release

        def release_after_the_reader(self, tensor_index):
            assert reader.query()
            given_back.append(loader.keys()[tensor_index])
            release(self, tensor_index)

        monkeypatch.setattr(native_loader, "release", release_after_the_reader)
        views = loader.tensors()
        with torch.cuda.stream(reader):
            first_name, first = next(views)
            first_read = first.clone()
            assert not given_back
            second_name, second = next(views)
            second_read = second.clone()
            assert given_back == [first_name]
    assert reader.query()
    assert torch.equal(first_read.cpu(), tensors[first_name])
    assert torch.equal(second_read.cpu(), tensors[second_name])
    with pytest.raises(RuntimeError, match=r"tensors\(\) called after safe_open was closed"):
        next(views)


def test_closed_loader_gives_no_tensors(small):
    with safe_open(small[0], device=0) as loader:
        pass
    with pytest.raises(RuntimeError, match=r"tensors\(\) called after safe_open was closed"):
        next(loader.tensors())


@gpus(2)
@pytest.mark.parametrize("deferred", [False, True])
def test_callers_device_stays_current(small, deferred):
    path, tensors = small
    initial_load = not deferred

    def assert_device(expected):
        assert torch.cuda.current_device() == expected

    with torch.cuda.device(0):
        loader = safe_open(path, 1, load_now=initial_load)
        assert_device(0)
        with loader:
            assert_device(0)
            for name, tensor in loader.tensors():
                assert tensor.device == torch.device("cuda", 1)
                assert_device(0)
                assert torch.equal(tensors[name], tensor.cpu()), name
            if initial_load:
                torch.cuda.set_device(1)
        assert_device(1 if initial_load else 0)


@gpus(2)
def test_dropped_loader_closes_on_its_own_device(small, monkeypatch):
    with torch.cuda.device(0):
        loader = safe_open(small[0], 1)
        native_loader = type(loader._native_loader)
        original_close = native_loader.close
        seen_devices = []

        def close_on_current(native):
            seen_devices.append(torch.cuda.current_device())
            original_close(native)

        monkeypatch.setattr(native_loader, "close", close_on_current)
        del loader
        assert seen_devices == [1]
        assert torch.cuda.current_device() == 0


@gpus(2)
def test_failed_open_leaves_the_callers_device_current(small):
    path, _ = small
    with torch.cuda.device(0):
        loader = safe_open(path, 1, load_now=False)
        os.truncate(path, 0)
        with pytest.raises(RuntimeError, match="extends beyond the end of"):
            with loader:
                pytest.fail("open succeeded")
        current = torch.cuda.current_device()
        assert current == 0


@pytest.mark.parametrize("backend", list(Backend), ids=lambda backend: backend.name)
def test_leaving_before_the_tensors_are_taken(backend, tmp_path, request):
    directory = request.getfixturevalue("uring_path") if backend is Backend.URING else tmp_path
    run_ranks(leave_early, backend.name, directory, ranks=1, timeout=60)


def leave_early(backend, directory):
    torch.set_num_threads(1)
    tensors = {f"t{index:02}": torch.full((192 * 1024 + 5,), index, dtype=torch.uint8) for index in range(36)}
    path = os.path.join(directory, "unfinished.safetensors")
    save_file(tensors, path)
    for taken in (0, 1):
        with safe_open(path,
                       0,
                       backend=Backend[backend],
                       chunk_size=64 * 1024,
                       io_depth=32,
                       device_buffer_size=4 * MIB,
                       copy=True) as loader:
            for _, (name, tensor) in zip(range(taken), loader.tensors()):
                assert torch.equal(tensors[name], tensor.cpu()), name
