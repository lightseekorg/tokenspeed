"""Tensor offsets, alignment and ordering across files."""

import os

import pytest
import torch
import torch.distributed as dist

from futuretensor import Backend
from futuretensor import safe_open

from support import gpus
from support import rank_of_group
from support import run_ranks
from support import write_safetensors

KIB = 1 << 10
# (file layouts, filters). Exercise empty selection once per backend and rank count.
LAYOUTS = [
    ([(4 * KIB, [48 * KIB]), (5 * KIB, [64 * KIB])], (None, ["n00"], [])),
    ([(4 * KIB, [0, 4 * KIB, 0, 4 * KIB, 0])], (None,)),
    ([(4 * KIB, [0, 8 * KIB, 0, 8 * KIB, 0])], (None, ["n00", "n02", "n04"])),
    ([(4 * KIB, [0]), (5 * KIB, [0, 0])], (None, ["n00", "n02"])),
    ([(5 * KIB, [1, 0, 5 * KIB - 2, 40 * KIB + 1, 0])], (None, ["n00", "n02", "n04"])),
]


def write_layout(directory, layout):
    """Write the files and return their paths and the tensors in them, every byte of a tensor being its number."""
    paths, tensors = [], {}
    for number, (data_offset, sizes) in enumerate(layout):
        header, data = {}, b""
        for size in sizes:
            name = f"n{len(tensors):02}"
            fill = len(tensors) % 127
            kind = "I8" if size else "F32"
            header[name] = {"data_offsets": [len(data), len(data) + size], "dtype": kind, "shape": [size]}
            tensors[name] = torch.full((size,), fill, dtype=torch.int8 if size else torch.float32)
            data += bytes([fill]) * size
        paths.append(
            write_safetensors(os.path.join(directory, f"{number}.safetensors"),
                              dict(reversed(header.items())),
                              data,
                              header_size=data_offset - 8))
        assert os.path.getsize(paths[-1]) == data_offset + len(data)
    return paths, tensors


def load_distributed(backend, directory):
    with rank_of_group("nccl", timeout=None) as (rank, _):
        directory = os.path.join(directory, f"rank{rank}")
        os.mkdir(directory)
        load_as_rank(backend, rank, dist.group.WORLD, directory)


def load_as_rank(backend, rank, group, directory):
    for layout, filters in LAYOUTS:
        paths, tensors = write_layout(directory, layout)
        for tensor_filter in filters:
            selected = tensors if tensor_filter is None else {name: tensors[name] for name in tensor_filter}
            with safe_open(paths,
                           rank,
                           process_group=group,
                           tensor_filter=tensor_filter,
                           backend=Backend[backend],
                           io_depth=8,
                           device_buffer_size=2 * 65536,
                           chunk_size=4096) as loader:
                assert sorted(loader.keys()) == sorted(tensors)
                assert loader.selected_tensor_size == sum(tensor.nbytes for tensor in selected.values())
                loaded = dict(loader.tensors())
            assert loaded.keys() == selected.keys()
            for name, tensor in loaded.items():
                assert tensor.dtype == selected[name].dtype and torch.equal(tensor.cpu(), selected[name]), name
        for path in paths:
            os.remove(path)


@gpus(1)
@pytest.mark.parametrize("backend, ranks", [("MMAP", 1), ("URING", 1), pytest.param("URING", 2, marks=gpus(2))])
def test_layouts_load_bit_exact(backend, ranks, tmp_path, request):
    directory = request.getfixturevalue("uring_path") if backend == "URING" else tmp_path
    if ranks == 1:
        load_as_rank(backend, 0, None, directory)
    else:
        run_ranks(load_distributed, backend, directory, ranks=ranks)
