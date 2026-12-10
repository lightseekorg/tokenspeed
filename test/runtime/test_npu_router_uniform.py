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

"""Tests for CacheGroupRouter.draft_write_locations_uniform on CPU & NPU (eager + graph)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
    CacheGroupGeometry,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

FULL = "full_attention"


class _LeafStub(CachePoolBinding):
    kernel_page_size = 128
    max_num_pages = 4
    verify_floor = 1

    def __init__(self):
        self._init_pool_binding()

    def init_cuda_graph_state(self, max_bs):
        pass

    def refresh_decode_metadata(self, *args, **kwargs):
        pass

    def validate_cache_group_read_range(self, cache_pool, group_id):
        pass

    def decode_buffer_targets(self, bs):
        return None

    def set_request_slots(self, req_pool_indices):
        pass

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs):
        pass


def _make_draft_router(*, rows: int = 8, device: str = "cpu") -> CacheGroupRouter:
    router = CacheGroupRouter(
        None, is_draft=True, spec_num_tokens=4, device=device, consumed_group_ids=None
    )
    router.bind(
        CacheGroupGeometry(
            granularities={FULL: 128},
            attn_kinds={FULL: "full_history"},
            full_history_group_id=FULL,
            row_geometry={FULL: (128, 1)},
            windows={FULL: None},
        ),
        {FULL: _LeafStub()},
    )
    router.set_cache_pool(
        make_mha_pool_for_groups(
            (CacheGroupSpec(FULL, "full_history", 128, 1, replayable=False),),
            device=device,
        )
    )
    router.init_cuda_graph_state(rows)
    return router


def _refresh_table(router: CacheGroupRouter, bs: int, actual_bs: int, table: torch.Tensor):
    router.refresh_decode_metadata(
        bs,
        actual_bs,
        torch.arange(bs, dtype=torch.int32, device=router.device),
        torch.ones(bs, dtype=torch.int32, device=router.device),
        forward_mode=ForwardMode.DECODE,
        block_tables={FULL: table} if table is not None else {},
    )


def _reference_uniform_slots(
    table: torch.Tensor, cache_start: torch.Tensor, page_size: int, num_tokens: int
) -> torch.Tensor:
    bs = cache_start.shape[0]
    if bs == 0 or num_tokens == 0:
        return torch.empty(0, dtype=torch.int64)
    steps = torch.arange(num_tokens, dtype=torch.int64)
    pos = cache_start.cpu().to(torch.int64).unsqueeze(1) + steps
    max_num_pages = table.shape[1]
    page_idx = (pos // page_size).clamp_max(max(0, max_num_pages - 1))
    overflow = (pos // page_size) >= max_num_pages
    pages = (
        table[:bs].cpu().to(torch.int64).gather(1, page_idx)
        if max_num_pages > 0
        else torch.zeros_like(pos)
    )
    locs = pages * page_size + pos % page_size
    locs = torch.where(overflow | (pages <= 0), torch.zeros_like(locs), locs)
    return locs.reshape(-1)


def test_draft_write_locations_uniform_cpu_boundaries():
    router = _make_draft_router(rows=4, device="cpu")
    large_page = (1 << 31) // 128 + 3
    table = torch.tensor(
        [
            [5, 0, -2, 9],
            [large_page, 11, 0, 12],
            [3, 4, 5, 6],
            [0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    _refresh_table(router, 4, 3, table)
    # Row 0 crosses page 0->1 (null page 0), row 1 crosses int64 large_page->11,
    # row 2 overflows past 4 pages (pos 510..517), row 3 is scrubbed padding (null).
    starts = torch.tensor([126, 126, 510, 0], dtype=torch.int32)
    out = torch.full((4 * 8 + 3,), -9, dtype=torch.int64)
    result = router.draft_write_locations_uniform(out, starts, 8)
    assert result is out
    expected = _reference_uniform_slots(router.draft_history_view().table, starts, 128, 8)
    assert torch.equal(out[:32], expected)
    assert (out[32:] == -9).all()

    # Zero-token edge case leaves out untouched.
    out_zero = torch.full((4,), -5, dtype=torch.int64)
    router.draft_write_locations_uniform(out_zero, starts, 0)
    assert (out_zero == -5).all()

    # Invalid dtype raises ValueError.
    with pytest.raises(ValueError, match="int64"):
        router.draft_write_locations_uniform(
            torch.empty(32, dtype=torch.int32), starts, 8
        )


def test_draft_write_locations_uniform_dispatches_npu_kernel(monkeypatch):
    import tokenspeed.runtime.execution.cache_loc_kernel as clk

    router = _make_draft_router(rows=2, device="cpu")
    fake_table = SimpleNamespace(is_cuda=False, device=SimpleNamespace(type="npu"))
    monkeypatch.setattr(
        router,
        "draft_history_view",
        lambda: SimpleNamespace(table=fake_table, page_size=128, max_tokens=512),
    )
    mock_kernel = Mock()
    monkeypatch.setattr(clk, "compute_out_cache_loc_uniform", mock_kernel)
    out = torch.empty(16, dtype=torch.int64)
    starts = torch.tensor([4, 9], dtype=torch.int32)
    res = router.draft_write_locations_uniform(out, starts, 8)
    assert res is out
    mock_kernel.assert_called_once_with(
        out_cache_loc_ptr=out,
        uniform_input_length=8,
        cache_start=starts,
        page_table=fake_table,
        page_size=128,
    )


@pytest.mark.parametrize("graph_mode", [False, True])
def test_draft_write_locations_uniform_npu_eager_and_graph(graph_mode: bool):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch_npu.npu.is_available():
        pytest.skip("requires Ascend NPU")

    device = f"npu:{torch_npu.npu.current_device()}"
    router = _make_draft_router(rows=4, device=device)
    large_page = (1 << 31) // 128 + 5
    table0 = torch.tensor(
        [
            [7, 0, 12, 15],
            [large_page, 8, -1, 10],
            [2, 3, 4, 5],
            [6, 7, 8, 9],
        ],
        dtype=torch.int32,
        device=device,
    )
    _refresh_table(router, 4, 3, table0)
    starts = torch.tensor([125, 126, 508, 0], dtype=torch.int32, device=device)
    out = torch.full((4 * 8 + 4,), -7, dtype=torch.int64, device=device)

    if not graph_mode:
        res = router.draft_write_locations_uniform(out, starts, 8)
        assert res.data_ptr() == out.data_ptr()
        expected = _reference_uniform_slots(
            router.draft_history_view().table, starts, 128, 8
        )
        assert torch.equal(out[:32].cpu(), expected)
        assert (out[32:].cpu() == -7).all()
        return

    # Warmup outside capture, then capture and replay with updated table & starts.
    router.draft_write_locations_uniform(out, starts, 8)
    torch_npu.npu.synchronize()
    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        router.draft_write_locations_uniform(out, starts, 8)

    table1 = torch.tensor(
        [
            [19, 20, 0, 22],
            [31, 0, 33, 34],
            [41, 42, 43, 44],
        ],
        dtype=torch.int32,
        device=device,
    )
    for step, (actual_bs, new_starts, tbl) in enumerate(
        [
            (3, [127, 254, 511, 10], table1),
            (2, [0, 128, 500, 5], table0[:2]),
            (0, [0, 0, 0, 0], None),
        ]
    ):
        _refresh_table(router, 4, actual_bs, tbl)
        starts.copy_(torch.tensor(new_starts, dtype=torch.int32, device=device))
        out.fill_(-7)
        graph.replay()
        torch_npu.npu.synchronize()
        expected = _reference_uniform_slots(
            router.draft_history_view().table, starts, 128, 8
        )
        assert torch.equal(out[:32].cpu(), expected), f"mismatch on replay {step}"
        assert (out[32:].cpu() == -7).all()
