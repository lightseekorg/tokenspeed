"""Row selection across partition boundaries and empty rank ranges."""

import os

import pytest
from safetensors.torch import load_file
from safetensors.torch import save_file
import torch
import torch.distributed as dist

from futuretensor import Backend
from futuretensor import safe_open
from futuretensor._runtime import loading as loader_module

from support import gpus
from support import rank_of_group
from support import run_ranks

# 28 bytes to the row: a part of 4096 bytes holds 146 rows, and the table has seven parts.
ROWS, PART_SIZE, ROWS_PER_PART = 1000, 4096, 146
BOUNDARIES = [0, 2 * ROWS_PER_PART, 501, 501, ROWS]


@pytest.fixture(name="table")
def table_fixture(backend, request):
    directory = request.getfixturevalue("uring_path" if backend == "URING" else "tmp_path")
    generator = torch.Generator().manual_seed(7)
    tensors = {
        "before": torch.arange(37, dtype=torch.int16),
        "table": torch.randint(-2**31, 2**31 - 1, (ROWS, 7), dtype=torch.int32, generator=generator),
        "after": torch.arange(5, dtype=torch.float32)
    }
    path = os.path.join(directory, "table.safetensors")
    save_file(tensors, path)
    return path, tensors


def load_rows(path, tensors, backend, begin, end, **arguments):
    """Load rows [begin, end) of the table and the other tensors whole, and check each against what was saved."""
    rows = torch.zeros(end - begin, dtype=torch.bool)
    whole = set()
    with safe_open(path, backend=Backend[backend], row_ranges={"table": (begin, end)}, **arguments) as loader:
        assert loader.get_tensor_metadata("table") == (torch.int32, (ROWS, 7))
        for name, first_row, tensor in loader.parts():
            if name != "table":
                assert first_row == 0 and torch.equal(tensor.cpu(), tensors[name]), name
                whole.add(name)
                continue
            last_row = first_row + tensor.shape[0]
            assert begin <= first_row < last_row <= end and tensor.shape[0] <= ROWS_PER_PART
            assert torch.equal(tensor.cpu(), tensors["table"][first_row:last_row]), first_row
            assert not rows[first_row - begin:last_row - begin].any()
            rows[first_row - begin:last_row - begin] = True
    assert rows.all() and whole == {"before", "after"}


@gpus(1)
@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("backend", ["URING", "MMAP"])
def test_one_rank_takes_the_rows_of_its_range(backend, copy, table, monkeypatch):
    monkeypatch.setattr(loader_module, "ROW_RANGE_PART_SIZE", PART_SIZE)
    path, tensors = table
    load_rows(path, tensors, backend, 130, 601, device=0, copy=copy)


@gpus(4)
@pytest.mark.parametrize("backend", ["URING", "MMAP"])
def test_four_ranks_take_the_table_between_them(backend, table):
    path, _ = table
    run_ranks(load_rows_as_a_rank, path, backend, ranks=4, timeout=120)


def load_rows_as_a_rank(path, backend):
    torch.set_num_threads(1)
    loader_module.ROW_RANGE_PART_SIZE = PART_SIZE
    with rank_of_group("nccl", timeout=None) as (rank, device):
        load_rows(path,
                  load_file(path),
                  backend,
                  BOUNDARIES[rank],
                  BOUNDARIES[rank + 1],
                  device=device,
                  process_group=dist.group.WORLD)
