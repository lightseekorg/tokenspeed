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

"""Black-box acceptance tests for router.draft_write_locations_uniform on NPU eager + graph."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend runtime is not installed")
pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend NPU"),
]


def _cpu_uniform_slots(
    table: torch.Tensor,
    page_size: int,
    cache_start: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    bs = cache_start.shape[0]
    steps = torch.arange(num_tokens, dtype=torch.int64)
    pos = cache_start.cpu().to(torch.int64).unsqueeze(1) + steps
    max_num_pages = table.shape[1]
    page_idx = (pos // page_size).clamp_max(max_num_pages - 1)
    overflow = (pos // page_size) >= max_num_pages
    pages = table.cpu()[:bs].to(torch.int64).gather(1, page_idx)
    locs = pages * page_size + pos % page_size
    locs = torch.where(overflow | (pages <= 0), torch.zeros_like(locs), locs)
    return locs.reshape(-1)


@pytest.mark.parametrize("bs", [1, 2, 4, 8])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("num_tokens", [1, 8])
def test_draft_write_locations_uniform_eager_and_graph(
    bs: int, page_size: int, num_tokens: int
):
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
        DraftHistoryView,
    )

    device = torch.device("npu:0")
    max_num_pages = 4
    table = torch.tensor(
        [
            [3, 7, 0, -1] if i % 2 == 0 else [11 + i, 12 + i, 13 + i, 14 + i]
            for i in range(bs)
        ],
        dtype=torch.int32,
        device=device,
    )
    router = CacheGroupRouter.__new__(CacheGroupRouter)
    view = DraftHistoryView(
        table=table,
        page_size=page_size,
        max_tokens=max_num_pages * page_size,
    )
    router.draft_history_view = lambda: view

    # Include page boundary (page_size - 2), zero/hole page (2 * page_size), and overflow.
    starts_list = [
        page_size - 2,
        2 * page_size - 1,
        max_num_pages * page_size - 2,
        0,
        page_size + 3,
        max_num_pages * page_size + 5,
        2 * page_size + 1,
        page_size - 1,
    ][:bs]
    cache_start = torch.tensor(starts_list, dtype=torch.int32, device=device)
    out_eager = torch.full((bs * num_tokens + 4,), -9, dtype=torch.int64, device=device)
    router.draft_write_locations_uniform(out_eager, cache_start, num_tokens)

    expected = _cpu_uniform_slots(table, page_size, cache_start, num_tokens)
    assert torch.equal(out_eager[: bs * num_tokens].cpu(), expected)
    assert out_eager[bs * num_tokens :].cpu().tolist() == [-9, -9, -9, -9]

    # Capture and replay inside NPUGraph with mutated cache_start values.
    out_graph = torch.full((bs * num_tokens + 4,), -9, dtype=torch.int64, device=device)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        router.draft_write_locations_uniform(out_graph, cache_start, num_tokens)

    for shift in (1, page_size, 2 * page_size):
        cache_start.copy_(
            torch.tensor([(s + shift) % (max_num_pages * page_size + 8) for s in starts_list],
                         dtype=torch.int32)
        )
        out_graph[bs * num_tokens :].fill_(-9)
        graph.replay()
        expected_replay = _cpu_uniform_slots(table, page_size, cache_start, num_tokens)
        assert torch.equal(out_graph[: bs * num_tokens].cpu(), expected_replay)
        assert out_graph[bs * num_tokens :].cpu().tolist() == [-9, -9, -9, -9]
