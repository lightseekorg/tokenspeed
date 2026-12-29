"""Mapped and staged reads from memory-backed files."""

import os
import tempfile

import pytest
from safetensors.torch import save_file
import torch

from futuretensor import _C
from futuretensor import safe_open

from support import gpus

pytestmark = gpus(1)
MIB = 1 << 20


@pytest.fixture(name="memory_directory")
def memory_directory_fixture():
    if not os.path.isdir("/dev/shm") or not _C.is_file_in_memory("/dev/shm"):
        pytest.skip("no tmpfs at /dev/shm")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        yield directory


def load_and_compare(path, expected, **kwargs):
    with safe_open(path, device=0, **kwargs) as loader:
        loaded = dict(loader.tensors())
    assert loaded.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(loaded[name].cpu(), tensor), name
    return loader


def staged_bytes(loader):
    """How many bytes were read into staging; the tensors copied from a mapping are not."""
    return loader.load_stats()["read_bytes"]


def test_file_in_memory_is_loaded_bit_exact(memory_directory):
    expected = {f"small{index}": torch.arange(48, dtype=torch.float32).add(index) for index in range(7)}
    expected["large"] = torch.arange(34 * MIB, dtype=torch.int32)
    expected["odd"] = torch.arange(3, dtype=torch.int8)
    path = os.path.join(memory_directory, "memory.safetensors")
    save_file(expected, path)
    load_and_compare(path, expected)


def test_mappings_larger_than_the_pin_limit(memory_directory):
    # The outer tensors touch six segments under a three-segment pin limit.
    # Loading the middle tensor last forces a segment to be pinned again.
    expected = {name: torch.arange(34 * MIB, dtype=torch.int32) for name in ("large0", "large2")}
    expected["large1"] = torch.arange(33 * MIB, dtype=torch.int32)
    expected["small"] = torch.arange(64, dtype=torch.int32)
    path = os.path.join(memory_directory, "memory.safetensors")
    save_file(expected, path)
    staged = staged_bytes(load_and_compare(path, expected, staging_buffer_size=144 * MIB))
    if staged >= 132 * MIB:
        pytest.skip("the device cannot pin a file mapping here: every tensor was staged")
    assert 0 < staged < MIB
