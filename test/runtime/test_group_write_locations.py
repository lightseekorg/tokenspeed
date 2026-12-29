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

"""Write-location seams the router suite does not pin.

test_cache_group_router.py owns the core slot math and the router's
publication discipline; this file keeps the residue that still adds value:
hole / overflow routing edge cases of the pure functions, the MTP re-anchor
(``update_draft_forward_metadata`` + recompute over the same stacks), and
the base backend's refusal to serve write locations it does not own.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
    GroupTableSpec,
    GroupTableStacks,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.backends.paged.write_locations import (
    _gather_slots,
    decode_write_locations,
    extend_write_locations,
    window_write_locations,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

FULL = "full_attention"
SWA = "sliding_attention"


class TestWindowWriteLocationsTest:
    def test_window_writes_its_slots_from_its_start(self):
        # Pages [3, 5, 0] (P=4): windows inside, across, over the hole, past the table and at the int32 limit.
        tables = torch.tensor([3, 5, 0], dtype=torch.int32).expand(2, 5, 3).contiguous()
        page_sizes = torch.tensor([4, 4], dtype=torch.int32)
        starts = torch.tensor([0, 2, 6, 10, 2**31 - 2], dtype=torch.int32)
        expected = {
            1: [12, 14, 22, 0, 0],
            4: [12, 13, 14, 15, 14, 15, 20, 21, 22, 23] + [0] * 10,
        }
        npu = getattr(torch, "npu", None)
        devices = (
            ["cpu"]
            + (["cuda"] if torch.cuda.is_available() else [])
            + (["npu"] if npu is not None and npu.is_available() else [])
        )
        for device in devices:
            for n, slots in expected.items():
                out = torch.full((2, 24), -7, dtype=torch.int64, device=device)
                window_write_locations(
                    tables.to(device),
                    page_sizes.to(device),
                    starts.to(device),
                    out,
                    5,
                    n,
                )
                assert out[:, : 5 * n].tolist() == [slots, slots], (device, n)
                assert bool((out[:, 5 * n :] == -7).all()), (device, n)


class TestHoleOverflowRoutingTest:
    """Holes (page id <= 0) and positions past the table route to slot 0,
    the zero-initialized dummy page that never aliases a live request."""

    def test_decode_position_in_a_hole_routes_to_slot_zero(self):
        # Front hole at column 0 (P=2): seq_len 2 -> pos 1 -> page 0 -> slot 0;
        # seq_len 5 -> pos 4 -> real page 7 -> 14.
        tables = torch.tensor([[[0, 5, 7, 0]]], dtype=torch.int32)
        page_sizes = torch.tensor([2], dtype=torch.int32)
        out = torch.zeros((1, 2), dtype=torch.int64)
        decode_write_locations(
            tables, page_sizes, torch.tensor([2], dtype=torch.int32), out, 1, 1
        )
        assert (int(out[0, 0])) == (0)
        decode_write_locations(
            tables, page_sizes, torch.tensor([5], dtype=torch.int32), out, 1, 1
        )
        assert (int(out[0, 0])) == (14)

    def test_ragged_minus_one_entry_routes_to_slot_zero(self):
        # A raw -1 (ragged pad that never went through the fill) is a hole too.
        tables = torch.tensor([[[3, -1]]], dtype=torch.int32)
        page_sizes = torch.tensor([2], dtype=torch.int32)
        out = torch.zeros((1, 1), dtype=torch.int64)
        decode_write_locations(
            tables, page_sizes, torch.tensor([4], dtype=torch.int32), out, 1, 1
        )
        assert (int(out[0, 0])) == (0)

    def test_extend_span_crossing_hole_and_table_end(self):
        # P=2, width 2, pages [3, 0]: positions 2,3 hit the hole, 4.. overflow.
        tables = torch.tensor([[[3, 0]]], dtype=torch.int32)
        page_sizes = torch.tensor([2], dtype=torch.int32)
        prefix = torch.tensor([1], dtype=torch.int32)
        new = torch.tensor([4], dtype=torch.int32)
        locs = extend_write_locations(
            tables, page_sizes, prefix, new, 4, torch.empty((1, 4), dtype=torch.int64)
        )
        # pos 1 -> page 3 slot 1 = 7; pos 2, 3 -> hole page 0 -> 0; pos 4 ->
        # page index 2 >= width -> 0.
        assert (locs[0].tolist()) == ([7, 0, 0, 0])

    def test_gather_slots_with_zero_page_columns(self):
        table = torch.empty((2, 0), dtype=torch.int32)
        req = torch.tensor([0, 1], dtype=torch.int64)
        pos = torch.tensor([0, 5], dtype=torch.int64)
        assert _gather_slots(table, req, pos, 4).tolist() == [0, 0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_int64_write_slots_across_kernel_page_boundary(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    stacks = GroupTableStacks(
        [GroupTableSpec(FULL, 128, 64, 4, 2)],
        max_bs=2,
        max_tokens_per_req=2,
        max_extend_tokens=1,
        device=device,
    )
    # The two raw IDs and their expanded 64-token page IDs fit int32.
    # The trailing write window crosses 2**31 between its two tokens.
    page = (1 << 31) // 128
    table = torch.tensor([[page - 1, page]], dtype=torch.int32, device=device)
    lengths = torch.tensor([129, 1], dtype=torch.int32, device=device)
    expected = [(1 << 31) - 1, 1 << 31]
    stacks.fill_decode(2, 1, {FULL: table}, lengths, 2, targets={})
    locations = stacks.decode_locations(FULL, 2, 2)
    assert locations.dtype == torch.int64
    assert locations.tolist() == expected + [0, 0]
    stacks.decode_locs.zero_()
    stacks.compute_decode_locations(2, lengths, 2)
    assert locations.tolist() == expected + [0, 0]
    prefix = torch.tensor([127], dtype=torch.int32, device=device)
    extent = torch.tensor([2], dtype=torch.int32, device=device)
    assert stacks.extend_locations(prefix, extent, 2)[FULL].tolist() == expected
    assert stacks.padded_extend_span(FULL, 3).tolist() == expected + [0]


class _StubLeaf(PagedAttentionBackend):
    """Buffer-only leaf (no kernels) for the router re-anchor test."""

    def __init__(self, kernel_page_size: int, *, is_draft: bool):
        config = SimpleNamespace(
            device="cpu",
            dtype=torch.float16,
            is_draft=is_draft,
            speculative_num_draft_tokens=1,
            context_len=24,
        )
        component = SimpleNamespace(
            num_attention_heads=8, num_kv_heads=8, attn_tp_size=1, head_dim=16
        )
        super().__init__(config, component, kernel_page_size=kernel_page_size)

    def init_cuda_graph_state(self, max_bs):
        self.seq_lens_buf = torch.zeros((max_bs,), dtype=torch.int32)
        self.page_table_buf = torch.zeros(
            (max_bs, self.max_num_pages), dtype=torch.int32
        )

    @property
    def decode_seq_lens_buffer(self):
        return self.seq_lens_buf

    def init_forward_metadata(self, *args, **kwargs):
        pass

    def refresh_decode_metadata(
        self,
        bs,
        actual_bs,
        seq_lens,
        page_table,
        *,
        num_extends=0,
        for_graph_replay=False,
    ):
        self.page_table_buf[:bs].copy_(page_table)
        self.seq_lens_buf[:bs].copy_(seq_lens[:bs].clamp_min(self.verify_floor))

    def forward_decode(self, *args, **kwargs):
        raise NotImplementedError

    def forward_extend(self, *args, **kwargs):
        raise NotImplementedError


class TestMtpReanchorTest:
    """Vanilla MTP re-anchors the draft rows to the committed frontier:
    ``update_draft_forward_metadata`` republishes the frontier into every
    leaf's seq-lens buffer, and the next recompute over the SAME stacks
    derives the decode window from it."""

    def _router(self):
        leaves = {
            FULL: _StubLeaf(4, is_draft=True),
            SWA: _StubLeaf(2, is_draft=True),
        }
        router = CacheGroupRouter(
            lambda gid, grain: leaves[gid],
            is_draft=True,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=None,
        )
        pool = make_mha_pool_for_groups(
            (
                CacheGroupSpec(FULL, "full_history", 4, 1, replayable=False),
                CacheGroupSpec(SWA, "sliding_window", 4, 1, 4, replayable=False),
            ),
            device="cpu",
        )
        router.set_cache_pool(pool)
        router.init_cuda_graph_state(4)
        return router, leaves

    def test_reanchor_updates_leaf_seq_lens_and_recompute_follows(self):
        router, leaves = self._router()
        raw = torch.tensor([[5, 6, 7], [9, 8, 3]], dtype=torch.int32)
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([9, 7], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={FULL: raw, SWA: raw},
        )
        frontier = torch.tensor([6, 9], dtype=torch.int32)
        router.update_draft_forward_metadata(frontier)
        for leaf in leaves.values():
            assert (leaf.seq_lens_buf[:2].tolist()) == ([6, 9])
        # Recompute over the unchanged stacks: the decode window is now the
        # frontier's last position, not the pre-verify one.
        router.stacks.compute_decode_locations(2, frontier, 1)
        # FULL (P=4): pos 5 -> page 6 slot 1 = 25; pos 8 -> page 3 slot 0 = 12.
        assert (router.stacks.decode_locations(FULL, 2, 1).tolist()) == ([25, 12])
        # SWA (P=2, raw grain 4 -> ratio 2): pos 5 -> kernel page 12 slot 1 =
        # 25; pos 8 -> kernel page 6 slot 0 = 12 (same slots: page-size
        # invariant math over aliasing tables).
        assert (router.stacks.decode_locations(SWA, 2, 1).tolist()) == ([25, 12])


class TestBaseWriteLocationsDefaultTest:
    """A backend that owns no paged write locations must refuse the accessor
    loudly — there is no caller-supplied fallback vector anymore."""

    def test_default_write_locations_raises(self):
        from tokenspeed.runtime.layers.attention.backends.base import (
            AttentionBackend,
        )

        class _MinimalBackend(AttentionBackend):
            pass

        backend = _MinimalBackend.__new__(_MinimalBackend)  # skip __init__
        with pytest.raises((NotImplementedError), match=("write locations")):
            backend.write_locations(
                SimpleNamespace(group_id="full_attention"), ForwardMode.DECODE
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))


class TestInt64WriteSlots:
    def test_stacked_slots_refresh_and_pad_without_replacing_decode_storage(self):
        stacks = GroupTableStacks(
            [GroupTableSpec("history", 128, 128, 2, 1)],
            max_bs=1,
            max_tokens_per_req=4,
            max_extend_tokens=4,
            device="cpu",
        )
        stacks.fill(1, 1, {"history": torch.tensor([[17, 18]], dtype=torch.int32)})
        lengths = torch.tensor([2], dtype=torch.int32)
        stacks.compute_decode_locations(1, lengths, 1)
        view = stacks.decode_locations("history", 1, 1)
        pointer = view.data_ptr()
        assert view.dtype == torch.int64 and view.tolist() == [17 * 128 + 1]
        one = torch.ones(1, dtype=torch.int32)
        stacks.extend_locations(one, one, 1)
        stacks.append_decode_rows(0, 1)
        padded = stacks.padded_extend_span("history", 4)
        assert padded.dtype == torch.int64
        assert padded.tolist() == [17 * 128 + 1, 17 * 128 + 1, 0, 0]
        fresh = stacks.extend_locations(one, torch.full_like(one, 5), 5)["history"]
        assert fresh.dtype == torch.int64
        assert fresh.tolist() == [17 * 128 + offset for offset in range(1, 6)]
        assert stacks.padded_extend_span("history", 7).tolist() == fresh.tolist() + [
            0,
            0,
        ]
        stacks.tables[0, 0, 0].fill_(19)
        lengths.fill_(3)
        stacks.compute_decode_locations(1, lengths, 1)
        assert view.data_ptr() == pointer and view.tolist() == [19 * 128 + 2]


class TestHostPageSizeMirror:
    @pytest.mark.parametrize("device", ["cpu", "npu"])
    @pytest.mark.parametrize("width", [1, 4])
    def test_stacks_avoid_scalar_reads_and_replay_changed_lengths(self, device, width):
        from torch.utils._python_dispatch import TorchDispatchMode

        from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
            GroupTableSpec,
            GroupTableStacks,
        )

        if device == "npu":
            pytest.importorskip("torch_npu")
            if not torch.npu.is_available():
                pytest.skip("NPU unavailable")
            torch.npu.set_device(0)

        class NoScalarReads(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten._local_scalar_dense.default:
                    raise AssertionError("device page-size scalar read")
                return func(*args, **(kwargs or {}))

        specs = [GroupTableSpec("a", 2, 2, 3, 1), GroupTableSpec("b", 4, 4, 3, 1)]
        stacks = GroupTableStacks(
            specs, max_bs=3, max_tokens_per_req=4, max_extend_tokens=8, device=device
        )
        assert stacks.page_sizes_cpu == (2, 4)
        tables = torch.tensor([3, 0, -1], dtype=torch.int32).expand(2, 3, 3).clone()
        stacks.tables.copy_(tables.to(device))
        lengths = torch.tensor([3, 7, 2**31 - 2], dtype=torch.int32, device=device)
        # Only the Torch fallback reads a scalar when the mirror is absent.
        if device == "cpu":
            with (
                pytest.raises(AssertionError, match="page-size scalar"),
                NoScalarReads(),
            ):
                decode_write_locations(
                    stacks.tables,
                    stacks.page_sizes,
                    lengths,
                    stacks.decode_locs,
                    3,
                    width,
                )

        def compute():
            with NoScalarReads():
                stacks.compute_decode_locations(3, lengths, width)

        def check():
            expected = torch.empty((2, 3 * width), dtype=torch.int64)
            decode_write_locations(
                tables, torch.tensor([2, 4]), lengths.cpu(), expected, 3, width
            )
            torch.testing.assert_close(
                stacks.decode_locs[:, : 3 * width].cpu(), expected
            )

        compute()
        check()
        if device == "npu":
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                compute()
            lengths.copy_(torch.tensor([1, 3, 8], dtype=torch.int32, device=device))
            graph.replay()
            torch.npu.synchronize()
            check()
        with NoScalarReads():
            stacks.compute_window_locations(3, lengths, width)
        expected = torch.empty((2, 3 * width), dtype=torch.int64)
        window_write_locations(
            tables, torch.tensor([2, 4]), lengths.cpu(), expected, 3, width
        )
        torch.testing.assert_close(stacks.decode_locs[:, : 3 * width].cpu(), expected)

    @pytest.mark.parametrize("mirror", [(2,), (2, 0), (2, True), [2, 4]])
    def test_invalid_host_page_sizes_are_rejected(self, mirror):
        with pytest.raises(ValueError, match="host page sizes"):
            decode_write_locations(
                torch.ones((2, 1, 2), dtype=torch.int32),
                torch.tensor([2, 4]),
                torch.tensor([2]),
                torch.empty((2, 1), dtype=torch.int64),
                1,
                1,
                page_sizes_cpu=mirror,
            )


@pytest.mark.parametrize("device_name", ["cpu", "cuda", "npu"])
@pytest.mark.parametrize(
    ("num_pages", "expected"),
    [(0, [[0, 0, 0], [0, 0, 0]]), (4, [[7, 0, 0], [21, 22, 23]])],
)
def test_extend_write_locations_at_page_table_end(device_name, num_pages, expected):
    if device_name == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        device = torch.device("cuda:0")
    elif device_name == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("NPU unavailable")
        device = torch.device("npu:0")
    else:
        device = torch.device("cpu")
    tables = torch.full((2, 1, num_pages), 7, dtype=torch.int32, device=device)
    page_sizes = torch.tensor([1, 3], dtype=torch.int32, device=device)
    prefix = torch.tensor([3], dtype=torch.int32, device=device)
    extent = torch.tensor([3], dtype=torch.int32, device=device)
    out = torch.full((2, 6), -7, dtype=torch.int64, device=device)

    extend_write_locations(tables, page_sizes, prefix, extent, 3, out)

    assert out.tolist() == [row + [-7, -7, -7] for row in expected]


def test_extend_write_locations_matches_cpu_across_page_sizes_and_edge_cases():
    npu = getattr(torch, "npu", None)
    devices = (["cuda"] if torch.cuda.is_available() else []) + (
        ["npu"] if npu is not None and npu.is_available() else []
    )
    if not devices:
        pytest.skip("requires CUDA or NPU")

    page_sizes_tuple = (1, 3, 64, 128, 512)
    num_groups, max_bs, max_pages = len(page_sizes_tuple), 6, 40
    g = torch.Generator().manual_seed(22)
    tables_cpu = torch.randint(
        -1, 500, (num_groups, max_bs, max_pages), dtype=torch.int32, generator=g
    )
    tables_cpu[:, :, 0] = 0
    tables_cpu[:, :, 2] = -5
    page_sizes_cpu = torch.tensor(page_sizes_tuple, dtype=torch.int32)
    prefix_cpu = torch.tensor([0, 13, 127, 4095, 5000, 2**31 - 2], dtype=torch.int32)
    extend_cpu = torch.tensor([5, 0, 500, 1024, 300, 4], dtype=torch.int32)
    total = int(extend_cpu.sum().item())

    expected = torch.full((num_groups, total), -7, dtype=torch.int64)
    extend_write_locations(
        tables_cpu,
        page_sizes_cpu,
        prefix_cpu,
        extend_cpu,
        total,
        expected,
        page_sizes_cpu=page_sizes_tuple,
    )

    for device in devices:
        out = torch.full((num_groups, total), -7, dtype=torch.int64, device=device)
        extend_write_locations(
            tables_cpu.to(device),
            page_sizes_cpu.to(device),
            prefix_cpu.to(device),
            extend_cpu.to(device),
            total,
            out,
            page_sizes_cpu=page_sizes_tuple,
        )
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
