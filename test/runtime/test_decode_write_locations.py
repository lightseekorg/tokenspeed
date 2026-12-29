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

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.layers.attention.backends.paged.write_locations import (
    _decode_locs_kernel,
    _decode_locs_npu_kernel,
    decode_write_locations,
    window_write_locations,
)
from tokenspeed.runtime.utils.triton import triton


@pytest.fixture(params=["cpu", "cuda", "npu"])
def device(request):
    if request.param == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        return torch.device("cuda:0")
    if request.param == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("NPU unavailable")
        return torch.device("npu:0")
    return torch.device("cpu")


@pytest.mark.parametrize("width", [1, 8, 9, 129])
@pytest.mark.parametrize("window", [False, True], ids=["decode", "window"])
def test_decode_write_locations_matches_slot_rule(device, width, window):
    # Use enough group/request pairs to reuse AIV programs when the grid caps
    # at the vector core count. Use strided table rows and output groups.
    page_sizes = (1, 3, 64, 128)
    starts = [-3, 0, 2, 63, 127, 129, 190, 2**31 - 2] * 4 + [3]
    bs = len(starts)
    entries = [
        [
            [2**25 - 1, 2**25 + req + g, -1, 0] if req < bs - 1 else [0] * 4
            for req in range(bs)
        ]
        for g in range(len(page_sizes))
    ]
    tables_storage = torch.full((len(page_sizes), bs, 7), -123, dtype=torch.int32)
    tables_storage[..., :4] = torch.tensor(entries, dtype=torch.int32)
    tables = tables_storage.to(device)[..., :4]
    sizes = torch.tensor(page_sizes, device=device, dtype=torch.int32)
    inputs = torch.tensor(
        starts if window else [min(start + width, 2**31 - 1) for start in starts],
        dtype=torch.int32,
    )
    lengths = inputs.to(device)
    cap = bs * width + 3
    storage = torch.full(
        (len(page_sizes), cap + 2), -7, dtype=torch.int64, device=device
    )
    locations = storage[:, :cap]
    write_locations = window_write_locations if window else decode_write_locations
    write_locations(tables, sizes, lengths, locations, bs, width)

    expected = torch.full(storage.shape, -7, dtype=torch.int64)
    for g, page_size in enumerate(page_sizes):
        slots = []
        for req, length in enumerate(inputs.tolist()):
            start = length if window else length - width
            for step in range(width):
                # Negative positions clamp to zero. Padded requests have
                # all-null table rows, so they still resolve to dummy slot 0.
                page_idx, page_off = divmod(max(start + step, 0), page_size)
                page = entries[g][req][page_idx] if page_idx < 4 else 0
                slots.append(page * page_size + page_off if page > 0 else 0)
        expected[g, : bs * width] = torch.tensor(slots, dtype=torch.int64)
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)

    interpret = device.type == "cpu" and os.getenv("TRITON_INTERPRET") == "1"
    if device.type == "npu" or interpret:
        legacy = torch.full_like(locations, -7)
        _decode_locs_kernel[(len(page_sizes), triton.cdiv(bs * width, 128))](
            tables,
            sizes,
            lengths,
            legacy,
            tables.stride(0),
            tables.stride(1),
            tables.shape[2],
            legacy.stride(0),
            bs * width,
            width,
            width if window else 0,
            BLOCK=128,
        )
        torch.testing.assert_close(legacy.cpu(), locations.cpu(), rtol=0, atol=0)
    if interpret:
        tiled = torch.full_like(storage, -7)
        _decode_locs_npu_kernel[(3,)](
            tables,
            sizes,
            lengths,
            tiled,
            tables.stride(0),
            tables.stride(1),
            tables.shape[2],
            tiled.stride(0),
            len(page_sizes) * bs,
            bs,
            width,
            width if window else 0,
            BLOCK_TPR=min(128, triton.next_power_of_2(width)),
        )
        torch.testing.assert_close(tiled, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "write_locations", [decode_write_locations, window_write_locations]
)
def test_empty_decode_keeps_output(device, write_locations):
    out = torch.full((2, 3), -7, device=device, dtype=torch.int64)
    write_locations(
        torch.empty((2, 0, 3), dtype=torch.int32, device=device),
        torch.tensor([1, 64], dtype=torch.int32, device=device),
        torch.empty(0, dtype=torch.int32, device=device),
        out,
        0,
        8,
    )
    assert out.tolist() == [[-7] * 3, [-7] * 3]


@pytest.mark.parametrize(
    "write_locations", [decode_write_locations, window_write_locations]
)
def test_decode_with_zero_page_columns(device, write_locations):
    bs, width = 2, 129
    tables = torch.empty((2, bs, 0), dtype=torch.int32, device=device)
    page_sizes = torch.tensor([3, 64], dtype=torch.int32, device=device)
    lengths = torch.tensor([0, 2**31 - 2], dtype=torch.int32, device=device)
    out = torch.full((2, bs * width + 3), -7, dtype=torch.int64, device=device)

    write_locations(tables, page_sizes, lengths, out, bs, width)

    assert out.tolist() == [[0] * (bs * width) + [-7] * 3] * 2


@pytest.mark.parametrize("width", [1, 8])
def test_decode_tail_with_wide_page_rows(device, width):
    # One live row, no spare length entry. A 128-lane tail must not address
    # the next request even when the row stride is large.
    pages = 524288
    tables = torch.full((2, 1, pages), -1, dtype=torch.int32, device=device)
    tables[:, 0, 0] = 9
    tables[:, 0, -1] = 7
    sizes = torch.tensor([1, 3], dtype=torch.int32, device=device)
    starts = torch.tensor([pages - 1], dtype=torch.int32, device=device)
    out = torch.full((2, width + 3), -7, dtype=torch.int64, device=device)
    window_write_locations(tables, sizes, starts, out, 1, width)
    assert out.tolist() == [
        [7] + [0] * (width - 1) + [-7] * 3,
        [0] * width + [-7] * 3,
    ]


def test_npu_decode_reuses_compilation_within_token_bucket():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU unavailable")
    if not hasattr(_decode_locs_npu_kernel, "_do_compile"):
        pytest.skip("installed Triton-Ascend does not expose the compile hook")
    device = torch.device("npu:0")
    helper = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    page_sizes = torch.tensor([64, 128], dtype=torch.int32, device=device)

    def run(bs, width, num_pages, write_locations):
        tables = torch.ones((2, bs, num_pages), dtype=torch.int32, device=device)
        starts = torch.zeros(bs, dtype=torch.int32, device=device)
        if write_locations is decode_write_locations:
            starts.fill_(width)
        out = torch.empty((2, bs * width), dtype=torch.int64, device=device)
        write_locations(tables, page_sizes, starts, out, bs, width)
        assert out[:, :width].tolist() == [
            list(range(64, 64 + width)),
            list(range(128, 128 + width)),
        ]

    run(1, 8, 4, decode_write_locations)
    with utils.assert_no_triton_compile(_decode_locs_npu_kernel):
        run(3, 7, 5, window_write_locations)
        run(71, 8, 16, decode_write_locations)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
