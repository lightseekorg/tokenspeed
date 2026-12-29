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

"""The window's slots must equal the chain of tensor ops they replace."""

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.metadata import causal_window_slots
from tokenspeed_kernel.ops.metadata.window_slots import _causal_window_slots_kernel
from tokenspeed_kernel.platform import ArchVersion
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]
GEOMETRY = {"page_size": 64, "window": 128, "width": 512}


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_window_slots_dispatch(
    h100_platform, b200_platform, mi350_platform, mi450_platform, dtype
):
    signature = format_signature(lengths=dense_tensor_format(dtype))
    for platform in (h100_platform, b200_platform, mi350_platform, mi450_platform):
        selected = select_kernel(
            "metadata", "causal_window_slots", signature, platform=platform
        )
        assert selected.name == "triton_causal_window_slots"
    ascend = replace(
        h100_platform,
        vendor="ascend",
        arch_version=ArchVersion(9, 1),
        device_name="Ascend",
    )
    fallback = select_kernel(
        "metadata", "causal_window_slots", signature, platform=ascend
    )
    assert fallback.name == "torch_causal_window_slots"


def _reference(page_table, requests, ends):
    """Each row's slots, token by token."""
    slots = torch.full((len(ends), GEOMETRY["width"]), -1, dtype=torch.int32)
    for row, (request, end) in enumerate(zip(requests, ends, strict=True)):
        tokens = range(max(end - GEOMETRY["window"], 0), end)
        slots[row, : len(tokens)] = torch.tensor(
            [int(page_table[request, t // 64]) * 64 + t % 64 for t in tokens]
        )
    counts = [min(end, GEOMETRY["window"]) for end in ends]
    return slots, torch.tensor(counts, dtype=torch.int32)


def _page_table(requests, pages=1024):
    g = torch.Generator().manual_seed(requests)
    # A view with a wider stride, as a cache group's table is.
    table = torch.randint(0, 1 << 20, (requests, pages + 8), generator=g)
    return table.to(torch.int32)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("k", [1, 4, 6, 8])
@pytest.mark.parametrize(
    "lengths",
    [[1], [2], [127], [128], [129], [192], [50_004], [65_536]]
    + [[1, 64, 65, 128, 131, 132, 191, 193, 1000, 4096, 50_001, 50_500, 7, 3, 9, 256]],
)
def test_verify_rows_match_the_reference(device, dtype, k, lengths):
    table = _page_table(len(lengths))
    slots, counts = causal_window_slots(
        table.to(device)[:, :1024],
        torch.tensor(lengths, dtype=dtype, device=device),
        k=k,
        row_requests=None,
        **GEOMETRY,
    )
    requests = [r for r in range(len(lengths)) for _ in range(k)]
    ends = [max(n - (k - 1 - t), 1) for n in lengths for t in range(k)]
    want_slots, want_counts = _reference(table, requests, ends)
    assert slots.dtype == counts.dtype == torch.int32
    assert torch.equal(slots.cpu(), want_slots)
    assert torch.equal(counts.cpu(), want_counts)


@pytest.mark.parametrize("device", DEVICES)
def test_prefill_rows_read_their_own_request(device):
    table = _page_table(3)
    requests = [2] * 70 + [0] * 3 + [1] * 200
    ends = [*range(1, 71), *range(4094, 4097), *range(60_000, 60_200)]
    slots, counts = causal_window_slots(
        table.to(device)[:, :1024],
        torch.tensor(ends, dtype=torch.int32, device=device),
        k=1,
        row_requests=torch.tensor(requests, dtype=torch.int32, device=device),
        **GEOMETRY,
    )
    want_slots, want_counts = _reference(table, requests, ends)
    assert torch.equal(slots.cpu(), want_slots)
    assert torch.equal(counts.cpu(), want_counts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("k", [1, 4])
def test_window_slots_graph_reads_updated_lengths(k):
    signature = format_signature(lengths=dense_tensor_format(torch.int32))
    selected = select_kernel("metadata", "causal_window_slots", signature)
    assert selected.name == "triton_causal_window_slots"
    table = _page_table(2)
    pages = table.cuda()[:, :1024]
    lengths = torch.tensor([63, 129], dtype=torch.int32, device="cuda")

    def launch():
        return causal_window_slots(pages, lengths, k=k, row_requests=None, **GEOMETRY)

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        slots, counts = launch()
    lengths.copy_(torch.tensor([131, 65], dtype=torch.int32, device="cuda"))
    graph.replay()
    ends = [n - k + 1 + t for n in (131, 65) for t in range(k)]
    want_slots, want_counts = _reference(table, [0] * k + [1] * k, ends)
    assert torch.equal(slots.cpu(), want_slots)
    assert torch.equal(counts.cpu(), want_counts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("explicit_rows", [False, True])
def test_batch_shapes_reuse_one_compiled_kernel(explicit_rows):
    def launch(requests, k, start=0):
        table = _page_table(requests + start, pages=1024 + start).cuda()
        lengths = torch.arange(requests + start, dtype=torch.int32, device="cuda")
        causal_window_slots(
            table[start:, :1024],
            lengths[start:] + 500,
            k=k,
            row_requests=(
                lengths[:requests].repeat_interleave(k) if explicit_rows else None
            ),
            **GEOMETRY,
        )

    launch(2, 4)
    with assert_no_triton_compile(_causal_window_slots_kernel):
        # Cross the 16-element alignment boundary (stride 1032 -> 1040).
        launch(2, 4, start=8)
        for requests, k, start in ((1, 1, 0), (1, 4, 1), (16, 4, 0), (16, 1, 3)):
            launch(requests, k, start)


def test_wrong_shapes_are_rejected():
    table, lengths = _page_table(2), torch.tensor([7, 3])

    def launch(table=table, lengths=lengths, row_requests=None, **sizes):
        causal_window_slots(
            table, lengths, k=2, row_requests=row_requests, **(GEOMETRY | sizes)
        )

    with pytest.raises(ValueError, match="page_table must be int32"):
        launch(table=table.long())
    with pytest.raises(ValueError, match="exceed 2 requests"):
        launch(lengths=torch.arange(3))
    with pytest.raises(ValueError, match="dense int32/int64"):
        launch(lengths=lengths.float())
    with pytest.raises(ValueError, match=r"dense int32 \[4\]"):
        launch(row_requests=torch.zeros(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="power of two"):
        launch(width=100)
