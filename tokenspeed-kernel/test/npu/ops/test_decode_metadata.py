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

"""Ascend coverage for fused decode and verify metadata."""

import pytest
import torch
from tokenspeed_kernel.numerics.torch.metadata import torch_prepare_decode_tables
from tokenspeed_kernel.ops.metadata import (
    broadcast_block_lengths,
    expand_k_row_lengths,
    gather_last_accepted_rows,
)
from tokenspeed_kernel.ops.metadata.decode_tables import prepare_decode_tables


@pytest.fixture
def npu():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("Ascend NPU required")
    return torch.device("npu")


def test_prepare_decode_tables_across_chunks(npu):
    sources = tuple(
        torch.tensor([[gid + 1, 0, 6], [-1, 5, 0]], dtype=torch.int32)
        for gid in range(5)
    )
    lengths = torch.tensor([17, 33, 1], dtype=torch.int32)
    ratios = (1, 2, 1, 2, 2)
    atom_pages = (1, 4, 1, 2, 4)
    pages = (3, 6, 3, 6, 5)
    page_sizes = (16, 8, 16, 8, 8)

    def outputs(device):
        tables = torch.full((5, 3, 8), -9, device=device, dtype=torch.int32)
        slots = torch.full((5, 12), -9, device=device, dtype=torch.int64)
        targets = tuple(
            (
                (
                    torch.empty(3, device=device, dtype=torch.int32),
                    torch.empty((3, count), device=device, dtype=torch.int32),
                    4,
                )
                if group in (1, 4)
                else None
            )
            for group, count in enumerate(pages)
        )
        return tables, slots, targets

    ref_tables, ref_slots, ref_targets = outputs("cpu")
    torch_prepare_decode_tables(
        sources,
        ref_tables,
        ref_slots,
        lengths,
        2,
        4,
        ratios,
        atom_pages,
        pages,
        page_sizes,
        ref_targets,
    )
    tables, slots, targets = outputs(npu)
    prepare_decode_tables(
        tuple(source.to(npu) for source in sources),
        tables,
        slots,
        lengths.to(npu),
        actual_bs=2,
        tokens_per_req=4,
        ratios=ratios,
        atom_pages_per_block=atom_pages,
        pages=pages,
        page_sizes=page_sizes,
        targets=targets,
    )

    assert torch.equal(tables.cpu(), ref_tables)
    assert torch.equal(slots.cpu(), ref_slots)
    for group in (1, 4):
        assert torch.equal(targets[group][0].cpu(), ref_targets[group][0])
        assert torch.equal(targets[group][1].cpu(), ref_targets[group][1])


@pytest.mark.parametrize("causal", [False, True])
def test_block_end_lengths(npu, causal):
    lengths = torch.tensor([2, 5, 105], device=npu, dtype=torch.int64)
    rows = torch.empty(3, device=npu, dtype=torch.int32)
    entries = torch.empty((3, 3), device=npu, dtype=torch.int32)

    broadcast_block_lengths(
        lengths, 3, 100, causal=causal, rows_out=rows, entries_out=entries
    )

    assert rows.tolist() == [3, 5, 100]
    backoff = [2, 1, 0] if causal else [0, 0, 0]
    assert entries.tolist() == [[n - d for d in backoff] for n in [3, 5, 100]]


def test_gather_last_accepted_rows_from_strided_input(npu):
    wide = torch.arange(11 * 12, dtype=torch.float32).reshape(11, 12).to(npu)
    rows = wide[:, 3:9]
    accepted = torch.tensor([0, 3, 6], device=npu, dtype=torch.int32)
    out = torch.empty((3, 8), device=npu, dtype=rows.dtype)[:, 1:7]

    result = gather_last_accepted_rows(rows, accepted, rows_per_request=4, out=out)

    assert result is out
    torch.testing.assert_close(out.cpu(), rows.cpu()[[0, 6, 10]], rtol=0, atol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_expand_verify_lengths(npu, causal):
    context = torch.tensor([7, 13], device=npu, dtype=torch.int64)
    verify = torch.tensor([1, 10], device=npu, dtype=torch.int32) if causal else None
    rows = torch.empty(8, device=npu, dtype=torch.int64)
    causal_rows = torch.empty(8, device=npu, dtype=torch.int32) if causal else None

    expand_k_row_lengths(context, verify, k=4, context_out=rows, causal_out=causal_rows)

    assert rows.tolist() == [7, 7, 7, 7, 13, 13, 13, 13]
    if causal:
        assert causal_rows.tolist() == [0, 0, 0, 1, 7, 8, 9, 10]
