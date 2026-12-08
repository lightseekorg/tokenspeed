# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Padding the stopped requests' rows of a batch's block tables."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import pad_stopped_table_rows
from tokenspeed_kernel.ops.metadata.stopped_rows import _pad_stopped_table_rows_kernel
from utils import assert_no_triton_compile


def _inputs(pool, tables, batch, columns, dtype, device, seed):
    generator = torch.Generator().manual_seed(seed)
    stopped = torch.rand(pool, generator=generator) < 0.4
    slots = torch.randperm(pool, generator=generator)[:batch]
    values = torch.randint(
        0, 1000, (tables, batch, columns), generator=generator, dtype=dtype
    )
    return stopped.to(device), slots.to(device), values.to(device)


def _expected(stopped, slots, values):
    """A stopped request's row reads -1 in every table; the others are kept."""
    expected = values.clone()
    for row, slot in enumerate(slots.tolist()):
        if stopped[slot]:
            expected[:, row, :] = -1
    return expected


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("pool", "tables", "batch", "columns"),
    ((9, 1, 1, 2), (65, 2, 8, 2), (300, 3, 64, 1), (300, 2, 257, 5)),
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_pad_sets_only_the_stopped_requests_rows(
    device, pool, tables, batch, columns, dtype
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    stopped, slots, values = _inputs(
        pool, tables, batch, columns, dtype, device, pool + batch
    )
    expected = _expected(stopped.cpu(), slots.cpu(), values.cpu())
    flags = stopped.clone()

    pad_stopped_table_rows(stopped, slots, values)

    assert torch.equal(values.cpu(), expected)
    assert torch.equal(stopped, flags)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pad_writes_tables_inside_one_upload_and_nothing_around_them(device):
    """The runtime's tables are views laid end to end inside a larger upload."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    stopped, slots, values = _inputs(20, 2, 6, 2, torch.int32, device, 5)
    upload = torch.full((7 + values.numel() + 9,), 5, dtype=torch.int32, device=device)
    upload[7 : 7 + values.numel()] = values.reshape(-1)
    stacked = upload[7 : 7 + values.numel()].view(2, 6, 2)

    pad_stopped_table_rows(stopped, slots, stacked)

    assert torch.equal(
        stacked.cpu(), _expected(stopped.cpu(), slots.cpu(), values.cpu())
    )
    assert (upload[:7] == 5).all() and (upload[7 + values.numel() :] == 5).all()


def test_pad_compiles_once_across_batches_and_table_shapes():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pad_stopped_table_rows(*_inputs(20, 2, 2, 2, torch.int32, "cuda", 0))
    with assert_no_triton_compile(_pad_stopped_table_rows_kernel):
        for pool, tables, batch, columns in (
            (20, 1, 1, 2),
            (65, 2, 16, 2),
            (300, 3, 37, 4),
            (300, 2, 64, 1),
        ):
            pad_stopped_table_rows(
                *_inputs(pool, tables, batch, columns, torch.int32, "cuda", batch)
            )


def test_pad_reaches_a_row_past_int32_elements():
    """A request times the tables' row stride is computed in int64."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    elements = 2**31 + 64
    if torch.cuda.get_device_properties(0).total_memory < 3 * 4 * elements:
        pytest.skip("needs a GPU that holds the 8 GiB table with room to spare")
    storage = torch.empty(elements, dtype=torch.int32, device="cuda")
    tables = storage.as_strided((1, 5, 2), (0, 2**29, 1))
    for row in range(5):
        tables[0, row] = 3
    stopped = torch.tensor([False, True, False], device="cuda")
    slots = torch.tensor([0, 2, 0, 2, 1], device="cuda")

    pad_stopped_table_rows(stopped, slots, tables)

    assert tables[0].tolist() == [[3, 3], [3, 3], [3, 3], [3, 3], [-1, -1]]


def test_pad_rejects_layouts_it_cannot_index():
    stopped = torch.zeros(8, dtype=torch.bool)
    slots = torch.arange(2)
    tables = torch.zeros((1, 2, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="stopped must be"):
        pad_stopped_table_rows(stopped.int(), slots, tables)
    with pytest.raises(ValueError, match="req_pool_indices must be"):
        pad_stopped_table_rows(stopped, slots.int(), tables)
    with pytest.raises(ValueError, match="tables must be"):
        pad_stopped_table_rows(stopped, slots, tables[0])
    with pytest.raises(ValueError, match="tables must be"):
        pad_stopped_table_rows(stopped, slots, tables.float())
