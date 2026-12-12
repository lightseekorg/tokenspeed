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

"""Tests for CacheGroupRouter.draft_write_locations_uniform NPU dispatch."""

from __future__ import annotations

from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
    CacheGroupGeometry,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

FULL = "full_attention"


class _LeafStub(CachePoolBinding):
    kernel_page_size, max_num_pages, verify_floor = 128, 4, 1

    def __init__(self):
        self._init_pool_binding()

    init_cuda_graph_state = refresh_decode_metadata = (
        validate_cache_group_read_range
    ) = set_request_slots = init_forward_metadata_capture_cuda_graph = (
        lambda self, *a, **kw: None
    )

    def decode_buffer_targets(self, bs):
        return None


def _make_draft_router(rows: int, device: str) -> CacheGroupRouter:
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


def test_draft_write_locations_uniform_dispatches_npu_kernel(monkeypatch):
    import tokenspeed.runtime.execution.cache_loc_kernel as clk

    router = _make_draft_router(2, "cpu")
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
    assert router.draft_write_locations_uniform(out, starts, 8) is out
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
    router = _make_draft_router(4, device)
    large_page = (1 << 31) // 128 + 5
    table = torch.tensor(
        [[7, 0, 12, 15], [large_page, 8, -1, 10], [2, 3, 4, 5], [6, 7, 8, 9]],
        dtype=torch.int32,
        device=device,
    )
    router.refresh_decode_metadata(
        4,
        3,
        torch.arange(4, dtype=torch.int32, device=device),
        torch.ones(4, dtype=torch.int32, device=device),
        forward_mode=ForwardMode.DECODE,
        block_tables={FULL: table},
    )
    starts = torch.tensor([125, 126, 508, 0], dtype=torch.int32, device=device)
    out = torch.full((36,), -7, dtype=torch.int64, device=device)
    if graph_mode:
        router.draft_write_locations_uniform(out, starts, 8)
        torch_npu.npu.synchronize()
        graph = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(graph):
            router.draft_write_locations_uniform(out, starts, 8)
        starts.copy_(
            torch.tensor([127, 254, 511, 10], dtype=torch.int32, device=device)
        )
        out.fill_(-7)
        graph.replay()
        torch_npu.npu.synchronize()
    else:
        router.draft_write_locations_uniform(out, starts, 8)

    pos = starts.cpu().to(torch.int64).unsqueeze(1) + torch.arange(8, dtype=torch.int64)
    pidx = (pos // 128).clamp_max(3)
    pg = router.draft_history_view().table[:4].cpu().to(torch.int64).gather(1, pidx)
    expected = torch.where(
        ((pos // 128) >= 4) | (pg <= 0), torch.zeros_like(pos), pg * 128 + pos % 128
    ).reshape(-1)
    assert torch.equal(out[:32].cpu(), expected)
    assert (out[32:].cpu() == -7).all()
