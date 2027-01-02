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

"""The cache-group router and its stacked tables: the one block -> page point.

CPU tensors pin the reference slot math and the router's group bookkeeping
(dispatch, padding, delivery guard, write-location publication); CUDA cases
check the fused triton fills against the same torch reference.
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
import textwrap
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.cache_pool_test_utils import (
    assert_no_alias,
    binding_state,
    make_mha_pool_for_groups,
    reachable_tensors,
    storages_of,
)

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.paged.base import (
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
    CacheGroupGeometry,
)
from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
    GroupTableSpec,
    GroupTableStacks,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
    TreeVerifyInputs,
)
from tokenspeed.runtime.layers.attention.backends.paged.write_locations import (
    decode_write_locations,
    extend_write_locations,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

FULL = "full_attention"
SWA = "sliding_attention"


@pytest.mark.parametrize("width", [1, 16])
def test_beam_mixed_fixture_uses_bound_pool_page_geometry(width):
    from test.runtime.test_beam_triton_attention import (
        _runtime_mixed_round,
        _RuntimeMixedAttention,
    )

    harness = _RuntimeMixedAttention(width, device="cpu")
    description = _runtime_mixed_round(
        width, larger=False, all_fresh=False, first_prefix=0
    )
    harness.prepare(description, seed=23)
    length = description[3][-1]
    positions = torch.arange(length - width, length)
    for gid in harness.groups:
        raw_pages = harness.tables[gid][-1, positions // 16].to(torch.int64)
        expected = raw_pages * 16 + positions % 16
        actual = harness.router.decode_write_locations.by_group[gid][-width:]
        torch.testing.assert_close(actual.to(torch.int64), expected, atol=0, rtol=0)


class TestWriteLocationMathTest:
    """The slot rule over stacked tables, on CPU (the reference)."""

    def _tables(self, device="cpu"):
        # Two groups, kernel pages 4 and 2, three requests, max_num_pages 6.
        tables = torch.tensor(
            [
                [[7, 8, 9, 0, 0, 0], [3, 0, 5, 6, 0, 0], [0, 0, 0, 0, 0, 0]],
                [[2, 4, 6, 8, 10, 12], [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
            ],
            dtype=torch.int32,
            device=device,
        )
        page_sizes = torch.tensor([4, 2], dtype=torch.int32, device=device)
        return tables, page_sizes

    def test_plain_decode_writes_the_last_position(self):
        tables, page_sizes = self._tables()
        seq_lens = torch.tensor([9, 4, 1], dtype=torch.int32)
        out = torch.zeros((2, 8), dtype=torch.int64)
        decode_write_locations(
            tables, page_sizes, seq_lens, out, bs=3, tokens_per_req=1
        )
        # group 0 (P=4): pos 8 -> page 9 slot 0 = 36; pos 3 -> page 3 slot 3 = 15;
        # padded request pos 0 -> page 0 -> dummy slot 0.
        assert (out[0, :3].tolist()) == ([36, 15, 0])
        # group 1 (P=2): pos 8 -> page 10 slot 0 = 20; pos 3 -> page 0 (hole) -> 0.
        assert (out[1, :3].tolist()) == ([20, 0, 0])

    def test_verify_window_is_token_major_and_clamps_padded_requests(self):
        tables, page_sizes = self._tables()
        seq_lens = torch.tensor([9, 1, 1], dtype=torch.int32)
        out = torch.zeros((2, 12), dtype=torch.int64)
        decode_write_locations(
            tables, page_sizes, seq_lens, out, bs=3, tokens_per_req=3
        )
        # request 0 writes positions 6,7,8 -> group 0 page 8 slots 2,3 then
        # page 9 slot 0 -> 34, 35, 36.
        assert (out[0, :3].tolist()) == ([34, 35, 36])
        # A short live request (seq_len 1 < 3) clamps every position at 0.
        assert (out[0, 3:6].tolist()) == ([12, 12, 12])
        # A padded request is all null pages by the fill contract -> slot 0.
        assert (out[0, 6:9].tolist()) == ([0, 0, 0])

    def test_extend_span_is_request_major(self):
        tables, page_sizes = self._tables()
        prefix = torch.tensor([4, 0], dtype=torch.int32)
        new = torch.tensor([5, 2], dtype=torch.int32)
        locs = extend_write_locations(
            tables, page_sizes, prefix, new, 7, torch.empty((2, 7), dtype=torch.int64)
        )
        assert (tuple(locs.shape)) == ((2, 7))
        # request 0, group 0: positions 4..8 -> page 8 slots 0..3, page 9 slot 0.
        assert (locs[0, :5].tolist()) == ([32, 33, 34, 35, 36])
        # request 1, group 1 (P=2): positions 0,1 -> page 1 -> slots 2,3.
        assert (locs[1, 5:].tolist()) == ([2, 3])

    def test_positions_past_the_table_route_to_the_dummy_slot(self):
        tables, page_sizes = self._tables()
        seq_lens = torch.tensor([40], dtype=torch.int32)  # page index 9 >= 6 pages
        out = torch.zeros((2, 4), dtype=torch.int64)
        decode_write_locations(
            tables, page_sizes, seq_lens, out, bs=1, tokens_per_req=1
        )
        assert (out[:, 0].tolist()) == ([0, 0])

    @pytest.mark.skipif(not (torch.cuda.is_available()), reason=("needs CUDA"))
    def test_fused_kernels_match_the_reference(self):
        torch.manual_seed(0)
        g, bs, max_num_pages = 3, 17, 40
        tables = torch.randint(0, 50, (g, bs, max_num_pages), dtype=torch.int32)
        tables[:, :, max_num_pages - 5 :] = 0  # trailing nulls
        tables[1, 3, 2] = -1  # a ragged hole
        page_sizes = torch.tensor([1, 4, 16], dtype=torch.int32)
        seq_lens = torch.randint(1, max_num_pages * 4, (bs,), dtype=torch.int32)
        for n in (1, 4):
            ref = torch.zeros((g, bs * n), dtype=torch.int64)
            decode_write_locations(tables, page_sizes, seq_lens, ref, bs, n)
            out = torch.zeros((g, bs * n), dtype=torch.int64, device="cuda")
            decode_write_locations(
                tables.cuda(), page_sizes.cuda(), seq_lens.cuda(), out, bs, n
            )
            torch.testing.assert_close(out.cpu(), ref)
        prefix = torch.randint(0, 30, (bs,), dtype=torch.int32)
        new = torch.randint(1, 200, (bs,), dtype=torch.int32)
        total = int(new.sum())
        groups = tables.shape[0]
        ref = extend_write_locations(
            tables,
            page_sizes,
            prefix,
            new,
            total,
            torch.empty((groups, total), dtype=torch.int64),
        )
        out = extend_write_locations(
            tables.cuda(),
            page_sizes.cuda(),
            prefix.cuda(),
            new.cuda(),
            total,
            torch.empty((groups, total), dtype=torch.int64, device="cuda"),
        )
        torch.testing.assert_close(out.cpu(), ref)


class TestPersistentExtendSpanTest:
    """The extend span lives in the stack's buffer so a captured prologue can pad
    over it; a span past the buffer is a fresh tensor."""

    def _stacks(self, capacity):
        specs = [
            GroupTableSpec(
                FULL,
                block_granularity=4,
                kernel_page_size=4,
                max_num_pages=3,
                atom_pages_per_block=1,
            )
        ]
        stacks = GroupTableStacks(
            specs,
            max_bs=2,
            max_tokens_per_req=1,
            max_extend_tokens=capacity,
            device="cpu",
        )
        stacks.tables[0, :2] = torch.tensor([[8, 9, 0], [3, 0, 0]], dtype=torch.int32)
        return stacks

    def test_a_fitting_span_is_a_view_with_a_zero_tail(self):
        stacks = self._stacks(capacity=8)
        prefix = torch.tensor([4, 0], dtype=torch.int32)
        new = torch.tensor([3, 2], dtype=torch.int32)
        span = stacks.extend_locations(prefix, new, 5)[FULL]
        assert (span.data_ptr()) == (stacks.extend_locs[0].data_ptr())
        assert (span.tolist()) == ([36, 37, 38, 12, 13])
        assert (stacks.extend_locs[0, 5:].tolist()) == ([0, 0, 0])
        stacks.extend_locations(prefix, torch.tensor([1, 1], dtype=torch.int32), 2)
        assert (stacks.extend_locs[0].tolist()) == ([36, 12, 0, 0, 0, 0, 0, 0])

    def test_a_span_past_the_buffer_is_fresh(self):
        stacks = self._stacks(capacity=3)
        prefix = torch.tensor([4, 0], dtype=torch.int32)
        new = torch.tensor([3, 2], dtype=torch.int32)
        span = stacks.extend_locations(prefix, new, 5)[FULL]
        assert (span.data_ptr()) != (stacks.extend_locs[0].data_ptr())
        assert (span.tolist()) == ([36, 37, 38, 12, 13])

    def test_the_padded_span_widens_over_the_zero_tail(self):
        stacks = self._stacks(capacity=8)
        span = stacks.extend_locations(
            torch.tensor([4, 0], dtype=torch.int32),
            torch.tensor([3, 2], dtype=torch.int32),
            5,
        )[FULL]
        padded = stacks.padded_extend_span(FULL, 8)
        assert (padded.tolist()) == ([36, 37, 38, 12, 13, 0, 0, 0])
        assert (padded.data_ptr()) == (span.data_ptr())
        assert (stacks.padded_extend_span(FULL, 5).tolist()) == (span.tolist())
        with pytest.raises((ValueError), match=("cannot pad to 4 rows")):
            stacks.padded_extend_span(FULL, 4)
        # Past the buffer the forward runs eager: a fresh tensor, zero tail.
        wide = stacks.padded_extend_span(FULL, 9)
        assert (wide.data_ptr()) != (span.data_ptr())
        assert (wide.tolist()) == ([36, 37, 38, 12, 13, 0, 0, 0, 0])

    def test_a_span_past_the_buffer_pads_onto_a_fresh_tail(self):
        stacks = self._stacks(capacity=3)
        stacks.extend_locations(
            torch.tensor([4, 0], dtype=torch.int32),
            torch.tensor([3, 2], dtype=torch.int32),
            5,
        )
        assert (stacks.padded_extend_span(FULL, 8).tolist()) == (
            [36, 37, 38, 12, 13, 0, 0, 0]
        )
        with pytest.raises((ValueError), match=("cannot pad to 4 rows")):
            stacks.padded_extend_span(FULL, 4)

    def test_a_mixed_round_places_its_decode_rows_after_the_span(self):
        """Request 0 extends three tokens; request 1 decodes one at slot 14."""
        stacks = self._stacks(capacity=8)
        span = stacks.extend_locations(
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int32),
            3,
        )[FULL]
        stacks.decode_locs[0, :2] = torch.tensor([39, 14], dtype=torch.int32)
        stacks.append_decode_rows(1, 1)
        padded = stacks.padded_extend_span(FULL, 8)
        assert (padded.data_ptr()) == (span.data_ptr())
        assert (padded.tolist()) == ([36, 37, 38, 14, 0, 0, 0, 0])
        assert (stacks.padded_extend_span(FULL, 4).tolist()) == ([36, 37, 38, 14])
        with pytest.raises((ValueError), match=("cannot pad to 3 rows")):
            stacks.padded_extend_span(FULL, 3)
        # Widening past capacity preserves the decode row as well.
        assert (stacks.padded_extend_span(FULL, 9).tolist()) == (
            [36, 37, 38, 14, 0, 0, 0, 0, 0]
        )
        # A new pure extend drops the decode rows again.
        stacks.extend_locations(
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int32),
            3,
        )
        assert (stacks.padded_extend_span(FULL, 4).tolist()) == ([36, 37, 38, 0])

    def test_mixed_decode_rows_past_the_buffer_pad_onto_a_fresh_tail(self):
        stacks = self._stacks(capacity=3)
        stacks.extend_locations(
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int32),
            3,
        )
        stacks.decode_locs[0, :2] = torch.tensor([39, 14], dtype=torch.int32)
        stacks.append_decode_rows(1, 1)
        assert (stacks.padded_extend_span(FULL, 4).tolist()) == ([36, 37, 38, 14])
        assert (stacks.padded_extend_span(FULL, 6).tolist()) == ([36, 37, 38, 14, 0, 0])

    def test_a_backend_without_a_padded_span_serves_exact_counts_only(self):
        from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend

        backend = object.__new__(AttentionBackend)
        span = torch.tensor([7, 8, 9], dtype=torch.int32)
        backend.forward_write_locations = lambda layer, mode: span
        assert (AttentionBackend.padded_write_locations(backend, None, None, 3)) is (
            span
        )
        with pytest.raises((ValueError), match=("3 write slots for 4 rows")):
            AttentionBackend.padded_write_locations(backend, None, None, 4)


class TestGroupTableStacksTest:
    def _stacks(self, device="cpu", max_bs=4):
        specs = [
            GroupTableSpec(
                FULL,
                block_granularity=4,
                kernel_page_size=4,
                max_num_pages=3,
                atom_pages_per_block=1,
            ),
            GroupTableSpec(
                SWA,
                block_granularity=4,
                kernel_page_size=2,
                max_num_pages=6,
                atom_pages_per_block=2,
            ),
        ]
        return GroupTableStacks(
            specs,
            max_bs=max_bs,
            max_tokens_per_req=2,
            max_extend_tokens=16,
            device=device,
        )

    def test_fill_expands_pads_and_nulls_holes(self):
        stacks = self._stacks()
        raw = {
            FULL: torch.tensor([[5, 6, -1], [9, 0, 2]], dtype=torch.int32),
            SWA: torch.tensor([[5, 6, -1], [9, 0, 2]], dtype=torch.int32),
        }
        stacks.fill(bs=3, actual_bs=2, block_tables=raw)
        assert (stacks.table(FULL, 3).tolist()) == ([[5, 6, 0], [9, 0, 2], [0, 0, 0]])
        # ratio 2: page p -> 2p, 2p+1; holes / ragged pads stay on page 0.
        assert (stacks.table(SWA, 3).tolist()) == (
            [[10, 11, 12, 13, 0, 0], [18, 19, 0, 0, 4, 5], [0, 0, 0, 0, 0, 0]]
        )

    def test_fill_rejects_short_tables(self):
        stacks = self._stacks()
        full = torch.ones((2, 3), dtype=torch.int32)
        with pytest.raises(
            (RuntimeError), match=("has 2 request rows for a live batch of 3")
        ):
            stacks.fill(3, 3, {FULL: full, SWA: full})

    def test_idle_fill_zeroes_every_request(self):
        stacks = self._stacks()
        stacks.tables.fill_(7)
        placeholder = torch.ones((4, 3), dtype=torch.int32)
        stacks.fill(
            bs=4, actual_bs=0, block_tables={FULL: placeholder, SWA: placeholder}
        )
        assert (int(stacks.tables.abs().sum())) == (0)

    def test_decode_and_extend_locations_follow_the_stack(self):
        stacks = self._stacks()
        raw = torch.tensor([[5, 6, 2]], dtype=torch.int32)
        stacks.fill(1, 1, {FULL: raw, SWA: raw})
        stacks.compute_decode_locations(1, torch.tensor([5], dtype=torch.int32), 1)
        # pos 4: full (P=4) page 6 slot 0 = 24; swa (P=2) page 12 slot 0 = 24.
        assert (int(stacks.decode_locations(FULL, 1, 1)[0])) == (24)
        assert (int(stacks.decode_locations(SWA, 1, 1)[0])) == (24)
        locs = stacks.extend_locations(
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int32),
            3,
        )
        assert (locs[FULL].tolist()) == ([22, 23, 24])
        assert (locs[SWA].tolist()) == ([22, 23, 24])

    def test_decode_locations_view_is_address_stable(self):
        stacks = self._stacks()
        a = stacks.decode_locations(FULL, 2, 2)
        b = stacks.decode_locations(FULL, 2, 2)
        assert (a.data_ptr()) == (b.data_ptr())
        with pytest.raises((RuntimeError), match=("sized for 2 tokens")):
            stacks.decode_locations(FULL, 1, 3)

    @pytest.mark.skipif(not (torch.cuda.is_available()), reason=("needs CUDA"))
    def test_cuda_fill_and_extend_compile_once_across_batches(self):
        """Raw tables arrive as row slices at any offset and long extends size a
        fresh span per batch; neither may key a new binary."""
        from unittest.mock import patch

        from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
            _unpack_group_kernel,
            _unpack_packed_groups_kernel,
        )
        from tokenspeed.runtime.layers.attention.backends.paged.write_locations import (
            _extend_locs_kernel,
        )

        base = torch.tensor(
            [[5, 6, 1], [9, 0, 2], [3, 4, 1], [7, 8, 9], [1, 2, 3]], dtype=torch.int32
        )
        cpu, gpu = self._stacks(), self._stacks(device="cuda")

        def run(rows, offset, extend):
            results = []
            for stacks, table in ((cpu, base), (gpu, base.cuda())):
                raw = table[offset : offset + rows]
                # Packed views and a lone copy take the two kernels.
                swa = raw if extend % 2 else raw.clone()
                stacks.fill(rows, rows, {FULL: raw, SWA: swa})
                lens = torch.full((rows,), extend, dtype=torch.int32)
                locs = stacks.extend_locations(
                    torch.zeros_like(lens).to(table.device),
                    lens.to(table.device),
                    rows * extend,
                )
                results.append(
                    [
                        stacks.tables[:, :rows].cpu(),
                        *(locs[g].cpu() for g in (FULL, SWA)),
                    ]
                )
            for want, got in zip(*results):
                assert torch.equal(want, got)

        # Spans past max_extend_tokens (16) take a fresh tensor strided by the total.
        run(2, 0, 9)
        run(2, 0, 8)
        kernels = (
            _unpack_group_kernel,
            _unpack_packed_groups_kernel,
            _extend_locs_kernel,
        )
        with (
            patch.object(
                kernels[0], "_do_compile", wraps=kernels[0]._do_compile
            ) as unpack,
            patch.object(
                kernels[1], "_do_compile", wraps=kernels[1]._do_compile
            ) as packed,
            patch.object(
                kernels[2], "_do_compile", wraps=kernels[2]._do_compile
            ) as extend,
        ):
            for rows, offset, length in ((1, 1, 1), (2, 1, 9), (4, 0, 8), (3, 1, 11)):
                run(rows, offset, length)
        assert (unpack.call_count, packed.call_count, extend.call_count) == (0, 0, 0)

    @pytest.mark.skipif(not (torch.cuda.is_available()), reason=("needs CUDA"))
    def test_cuda_fill_matches_torch_reference(self):
        torch.manual_seed(1)
        stacks_cuda = self._stacks("cuda", max_bs=8)
        stacks_ref = self._stacks("cuda", max_bs=8)
        bs, num_blocks = 5, 3
        # Bridge layout: per-group views of one packed storage (holes -1/0).
        packed = torch.randint(
            -1, 20, (2 * bs * num_blocks,), dtype=torch.int32, device="cuda"
        )
        full = packed[: bs * num_blocks].view(bs, num_blocks)
        swa = packed[bs * num_blocks :].view(bs, num_blocks)
        raw = {FULL: full, SWA: swa}
        stacks_cuda.fill(7, 5, raw)
        stacks_ref._fill_torch(7, 5, [full, swa])
        torch.testing.assert_close(stacks_cuda.tables, stacks_ref.tables)
        # Non-shared storage and a strided source take the same kernel path.
        stacks_cuda.tables.zero_()
        stacks_cuda.fill(7, 5, {FULL: full.clone(), SWA: swa.clone()})
        torch.testing.assert_close(stacks_cuda.tables, stacks_ref.tables)

    @pytest.mark.skipif(not (torch.cuda.is_available()), reason=("needs CUDA"))
    def test_cuda_fill_reads_any_packed_order_and_in_place_padding(self):
        from unittest.mock import patch

        from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
            _unpack_packed_groups_kernel,
        )

        torch.manual_seed(2)
        stacks_cuda = self._stacks("cuda", max_bs=8)
        stacks_ref = self._stacks("cuda", max_bs=8)

        def fill(bs, swa_cols, other_cols, full_cols):
            # The upload packs another router's group between this router's
            # two, in the other order; a stopped request's row is -1.
            packed = torch.randint(
                -1, 20, (bs * (swa_cols + other_cols + full_cols),), dtype=torch.int32
            ).cuda()
            swa = packed[: bs * swa_cols].view(bs, swa_cols)
            full = packed[bs * (swa_cols + other_cols) :].view(bs, full_cols)
            full[1].fill_(-1)
            for stacks in (stacks_cuda, stacks_ref):
                stacks.tables.fill_(7)
            stacks_cuda.fill(7, bs - 1, {FULL: full, SWA: swa})
            stacks_ref._fill_torch(7, bs - 1, [full, swa])
            assert torch.equal(stacks_cuda.tables, stacks_ref.tables)
            assert not stacks_cuda.tables[0, 1].any()

        fill(5, 2, 4, 3)
        compile_ = _unpack_packed_groups_kernel._do_compile
        with patch.object(
            _unpack_packed_groups_kernel, "_do_compile", wraps=compile_
        ) as packed:
            for bs, swa_cols, other_cols, full_cols in (
                (4, 1, 16, 2),
                (6, 3, 1, 1),
                (3, 2, 0, 16),
            ):
                fill(bs, swa_cols, other_cols, full_cols)
        assert packed.call_count == 0

    @pytest.mark.skipif(not (torch.cuda.is_available()), reason=("needs CUDA"))
    def test_cuda_stacks_compile_their_packed_fill_before_serving(self):
        from unittest.mock import patch

        from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
            _unpack_packed_groups_kernel,
        )

        # A geometry no other test builds, so only the construction compiles it.
        specs = [
            GroupTableSpec(
                "a",
                block_granularity=8,
                kernel_page_size=8,
                max_num_pages=5,
                atom_pages_per_block=1,
            ),
            GroupTableSpec(
                "b",
                block_granularity=8,
                kernel_page_size=2,
                max_num_pages=9,
                atom_pages_per_block=4,
            ),
            GroupTableSpec(
                "c",
                block_granularity=8,
                kernel_page_size=4,
                max_num_pages=7,
                atom_pages_per_block=2,
            ),
        ]
        stacks = GroupTableStacks(
            specs, max_bs=4, max_tokens_per_req=1, max_extend_tokens=0, device="cuda"
        )
        assert not stacks.tables.any()
        packed = torch.arange(1, 7, dtype=torch.int32, device="cuda")
        tables = {
            gid: packed[2 * i : 2 * i + 2].view(2, 1) for i, gid in enumerate("abc")
        }
        compile_ = _unpack_packed_groups_kernel._do_compile
        with patch.object(
            _unpack_packed_groups_kernel, "_do_compile", wraps=compile_
        ) as compiled:
            stacks.fill(3, 2, tables)
        assert compiled.call_count == 0
        assert stacks.table("a", 3).tolist() == [
            [1, 0, 0, 0, 0],
            [2, 0, 0, 0, 0],
            [0] * 5,
        ]


class _StubLeaf(PagedAttentionBackend):
    """Records what the router hands it; no kernels."""

    def __init__(
        self, kernel_page_size: int, *, is_draft=False, spec=1, context_len=24
    ):
        config = SimpleNamespace(
            device="cpu",
            dtype=torch.float16,
            is_draft=is_draft,
            speculative_num_draft_tokens=spec,
            context_len=context_len,
        )
        component = SimpleNamespace(
            num_attention_heads=8, num_kv_heads=8, attn_tp_size=1, head_dim=16
        )
        super().__init__(config, component, kernel_page_size=kernel_page_size)
        self.calls: list[tuple] = []
        self.page_table_buf = None
        self.seq_lens_buf = None
        self.forward_decode_metadata = None
        self.chunked_prefill_metadata = "chunk-meta"

    def init_cuda_graph_state(self, max_bs):
        self.page_table_buf = torch.zeros(
            (max_bs, self.max_num_pages), dtype=torch.int32
        )
        self.seq_lens_buf = torch.zeros((max_bs,), dtype=torch.int32)

    @property
    def decode_seq_lens_buffer(self):
        return self.seq_lens_buf

    def init_forward_metadata(
        self, bs, num_extends, seq_lens, page_table, forward_mode, **kw
    ):
        self.calls.append(("init", bs, num_extends, page_table.clone(), forward_mode))
        self.last_init_kwargs = kw

    def set_request_slots(self, req_pool_indices):
        self.calls.append(("slots", req_pool_indices.clone()))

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
        self.forward_decode_metadata = SimpleNamespace(
            page_table=self.page_table_buf[:bs], seq_lens=self.seq_lens_buf[:bs]
        )
        self.calls.append(("refresh", bs, actual_bs, num_extends, for_graph_replay))

    def forward_decode(self, q, k, v, layer, out_cache_loc, pool, bs, **kw):
        self.calls.append(("decode", layer.group_id, out_cache_loc))
        return q

    def forward_extend(self, q, k, v, layer, out_cache_loc, pool, bs, **kw):
        self.calls.append(("extend", layer.group_id, out_cache_loc))
        return q


def _geometry():
    return CacheGroupGeometry(
        granularities={FULL: 4, SWA: 4, "linear_attention_0": 8},
        attn_kinds={
            FULL: "full_history",
            SWA: "sliding_window",
            "linear_attention_0": "state",
        },
        full_history_group_id=FULL,
        row_geometry={FULL: (4, 1), SWA: (4, 1)},
        windows={FULL: None, SWA: 4},
    )


def _layer(group_id, layer_id=0):
    return SimpleNamespace(group_id=group_id, layer_id=layer_id)


def _router_pool():
    return make_mha_pool_for_groups(
        (
            CacheGroupSpec(FULL, "full_history", 4, 1, replayable=False),
            CacheGroupSpec(SWA, "sliding_window", 4, 1, 4, replayable=False),
            CacheGroupSpec("linear_attention_0", "state", replayable=False),
        ),
        device="cpu",
    )


class TestCacheGroupRouterTest:
    def _router(self, *, is_draft=False, spec=1):
        leaves = {
            FULL: _StubLeaf(4, is_draft=is_draft, spec=spec),
            SWA: _StubLeaf(2, is_draft=is_draft, spec=spec),
        }
        router = CacheGroupRouter(
            lambda gid, grain: leaves[gid],
            is_draft=is_draft,
            spec_num_tokens=spec,
            device="cpu",
            consumed_group_ids=None,
        )
        router.set_cache_pool(_router_pool())
        router.init_cuda_graph_state(4)
        return router, leaves

    def _tables(self, bs=2):
        base = torch.tensor([[5, 6, -1], [9, 0, 2]], dtype=torch.int32)[:bs]
        return {
            FULL: base,
            SWA: base,
            "linear_attention_0": torch.ones((bs, 2), dtype=torch.int32),
        }

    def test_window_support_is_forwarded_from_the_leaves(self):
        router, leaves = self._router()
        assert not (router.supports_layer_sliding_window)

        for leaf in leaves.values():
            leaf.supports_layer_sliding_window = True
        assert router.supports_layer_sliding_window

        leaves[SWA].supports_layer_sliding_window = False
        assert not (router.supports_layer_sliding_window)

    def test_a_batch_tree_verify_packs_only_where_every_leaf_says_so(self):
        router, leaves = self._router()
        assert not router.packed_tree_verify_supported()

        for leaf in leaves.values():
            leaf.packed_tree_verify_supported = lambda: True
        assert router.packed_tree_verify_supported()

        leaves[SWA].packed_tree_verify_supported = lambda: False
        assert not router.packed_tree_verify_supported()

    def test_rejects_non_history_groups(self):
        router = CacheGroupRouter(
            None,
            is_draft=False,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=None,
        )
        with pytest.raises((ValueError), match=("is a state group")):
            router.bind(_geometry(), {"linear_attention_0": _StubLeaf(8)})

    def test_explicit_groups_do_not_build_indexer_attention_leaves(self):
        created = []

        def create_leaf(group_id, block_granularity):
            created.append(group_id)
            return _StubLeaf(block_granularity)

        groups = (FULL, "qwen4_exp_qsa", "qwen4_exp_qsa_recent")
        pool = make_mha_pool_for_groups(
            tuple(
                CacheGroupSpec(gid, "full_history", 4, 1, replayable=False)
                for gid in groups
            ),
            device="cpu",
        )
        router = CacheGroupRouter(
            create_leaf,
            is_draft=False,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=(FULL,),
        )
        router.set_cache_pool(pool)
        router.init_cuda_graph_state(2)
        # Rebinding must compare the same filtered group set as the first bind.
        router.set_cache_pool(pool)
        router.init_cuda_graph_state(2)
        assert (created) == ([FULL])
        assert (router.stacks.group_ids) == ((FULL,))
        # Delivery belongs to the selected consumer; peer groups are not
        # prerequisites for refreshing attention's own stable metadata.
        router.refresh_decode_metadata(
            2,
            1,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([1, 1], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={FULL: torch.tensor([[2]], dtype=torch.int32)},
        )
        assert (router.stacks.table(FULL, 1)[0, 0].item()) == (2)

    def test_refresh_hands_each_leaf_its_own_kernel_page_table(self):
        router, leaves = self._router()
        seq_lens = torch.tensor([9, 4, 1, 1], dtype=torch.int32)
        router.refresh_decode_metadata(
            4,
            2,
            torch.arange(4, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(),
        )
        assert (leaves[FULL].page_table_buf.tolist()) == (
            [[5, 6, 0, 0, 0, 0], [9, 0, 2, 0, 0, 0], [0] * 6, [0] * 6]
        )
        assert (leaves[SWA].page_table_buf.tolist()) == (
            [
                [10, 11, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0],
                [18, 19, 0, 0, 4, 5, 0, 0, 0, 0, 0, 0],
                [0] * 12,
                [0] * 12,
            ]
        )
        assert (leaves[FULL].calls[-2]) == (("refresh", 4, 2, 0, False))

    def test_refresh_fills_copy_only_leaves_in_one_batched_copy(self):
        class _CopyOnlyLeaf(_StubLeaf):
            def decode_buffer_targets(self, bs):
                return self.seq_lens_buf[:bs], self.page_table_buf[:bs]

            def publish_decode_metadata(self, bs, seq_lens, *, num_extends):
                self.calls.append(("publish", bs, num_extends))

        batched, own = _CopyOnlyLeaf(4), _StubLeaf(2)
        router = CacheGroupRouter(
            lambda gid, grain: {FULL: batched, SWA: own}[gid],
            is_draft=False,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=None,
        )
        router.set_cache_pool(_router_pool())
        router.init_cuda_graph_state(4)
        foreach_copy = torch._foreach_copy_
        launches = []

        def counting_copy(dsts, srcs):
            launches.append(len(dsts))
            foreach_copy(dsts, srcs)

        with mock.patch.object(torch, "_foreach_copy_", counting_copy):
            router.refresh_decode_metadata(
                4,
                2,
                torch.arange(4, dtype=torch.int32),
                torch.tensor([9, 4, 1, 1], dtype=torch.int32),
                forward_mode=ForwardMode.DECODE,
                block_tables=self._tables(),
            )
        assert launches == [2]
        assert batched.seq_lens_buf.tolist() == [9, 4, 1, 1]
        assert batched.page_table_buf.tolist() == (
            [[5, 6, 0, 0, 0, 0], [9, 0, 2, 0, 0, 0], [0] * 6, [0] * 6]
        )
        assert batched.calls[-2] == ("publish", 4, 0)
        # A leaf without targets keeps its own refresh.
        assert own.calls[-2] == ("refresh", 4, 2, 0, False)

    def test_forward_dispatches_by_group_with_group_write_locations(self):
        router, leaves = self._router()
        seq_lens = torch.tensor([9, 4], dtype=torch.int32)
        raw = torch.tensor([[5, 6, 7], [9, 0, 2]], dtype=torch.int32)
        tables = {
            FULL: raw,
            SWA: raw,
            "linear_attention_0": torch.ones((2, 2), dtype=torch.int32),
        }
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )
        q = torch.zeros(2)
        router.forward(
            q, None, None, _layer(SWA), None, ForwardMode.DECODE, 2, save_kv_cache=False
        )
        kind, gid, loc = leaves[SWA].calls[-1]
        assert ((kind, gid)) == (("decode", SWA))
        # Slot math is page-size invariant: pos 8 of request 0 is raw page 7
        # slot 0 (= kernel page 14 slot 0 at P=2) -> 28; pos 3 of request 1 is
        # raw page 9 slot 3 -> 39. Both groups agree because their tables alias.
        assert (loc.tolist()) == ([28, 39])
        assert (loc) is (router.write_locations(_layer(SWA), ForwardMode.DECODE))
        assert (router.write_locations(_layer(FULL), ForwardMode.DECODE).tolist()) == (
            [28, 39]
        )
        assert not (any(c[0] == "decode" for c in leaves[FULL].calls))
        with pytest.raises((KeyError), match=("names cache group 'nope'")):
            router.forward(
                q,
                None,
                None,
                _layer("nope"),
                None,
                ForwardMode.DECODE,
                2,
                save_kv_cache=False,
            )

    def test_ordinary_sparse_prepare_returns_history_writes(self):
        router, leaves = self._router()
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([9, 4], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(),
        )
        layer = _layer(FULL)
        history = router.write_locations(layer, ForwardMode.DECODE)
        selected = torch.tensor([[4096, -1, 4096], [8192, 0, -1]])
        before = selected.clone()
        positions = torch.tensor([8, 3], dtype=torch.int32)
        assert (
            router.prepare_sparse_kv_access(
                layer, selected, positions, forward_mode=ForwardMode.DECODE
            )
        ) is (history)
        assert (
            AttentionBackend.prepare_sparse_kv_access(
                router, layer, selected, positions, forward_mode=ForwardMode.DECODE
            )
        ) is (history)
        assert torch.equal(selected, before)
        q = torch.zeros(2)
        router.forward(
            q, None, None, layer, None, ForwardMode.DECODE, 2, save_kv_cache=False
        )
        assert (leaves[FULL].calls[-1][2]) is (history)

    def test_decode_write_location_views_are_pointer_stable_per_bs(self):
        router, _ = self._router(spec=2)
        seq_lens = torch.tensor([9, 4, 1, 1], dtype=torch.int32)
        tables = self._tables()
        router.refresh_decode_metadata(
            4,
            2,
            torch.arange(4, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )
        first = router.decode_write_locations
        router.refresh_decode_metadata(
            4,
            1,
            torch.arange(4, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(1),
        )
        assert (router.decode_write_locations) is (first)
        assert (tuple(first.by_group[FULL].shape)) == ((8,))
        # Verify window N=2 for request 0 (seq 9): positions 7, 8 -> 6*4+3, 6*4+... no:
        # kernel page for pos 7 is table[0][1]=6 -> 6*4+3=27; pos 8 -> table[0][2]=0 -> dummy.
        assert (first.by_group[FULL][:2].tolist()) == ([27, 0])

    def test_draft_router_owns_decode_locations_too(self):
        # Draft and target routers share the write-location contract: the
        # refresh publishes the window and the forward fetches it (no
        # caller-supplied vector anywhere).
        router, leaves = self._router(is_draft=True)
        seq_lens = torch.tensor([9, 4], dtype=torch.int32)
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(),
        )
        assert (router.decode_write_locations) is not None
        router.forward(
            torch.zeros(2),
            None,
            None,
            _layer(FULL),
            None,
            ForwardMode.DECODE,
            2,
            save_kv_cache=False,
        )
        assert (leaves[FULL].calls[-1][2]) is (
            router.write_locations(_layer(FULL), ForwardMode.DECODE)
        )

    def test_live_decode_without_every_group_table_raises(self):
        router, _ = self._router()
        tables = self._tables()
        del tables[SWA]
        with pytest.raises(
            (RuntimeError), match=("missing cache groups \\['sliding_attention'\\]")
        ):
            router.refresh_decode_metadata(
                2,
                2,
                torch.arange(2, dtype=torch.int32),
                torch.tensor([9, 4], dtype=torch.int32),
                forward_mode=ForwardMode.DECODE,
                block_tables=tables,
            )
        # The idle replay has no live requests and tolerates any placeholder.
        router.refresh_decode_metadata(
            2,
            0,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([1, 1], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={
                FULL: torch.zeros((2, 1), dtype=torch.int32),
                SWA: torch.zeros((2, 1), dtype=torch.int32),
            },
        )

    def test_extend_init_publishes_extend_spans(self):
        router, leaves = self._router()
        seq_lens = torch.tensor([9, 4], dtype=torch.int32)
        prefix = torch.tensor([4, 0], dtype=torch.int32)
        new = torch.tensor([5, 4], dtype=torch.int32)
        router.init_forward_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            ForwardMode.EXTEND,
            block_tables=self._tables(),
            extend_seq_lens=new,
            extend_seq_lens_cpu=new.clone(),
            extend_prefix_lens=prefix,
            extend_prefix_lens_cpu=prefix.clone(),
            extend_replay_lens_cpu=torch.zeros_like(prefix),
            extend_prompt_lens_cpu=prefix + new,
            extend_with_prefix=True,
            query_shard=None,
            block_tables_cpu={},
        )
        kind, bs, num_extends, page_table, mode = leaves[FULL].calls[-2]
        assert ((kind, bs, num_extends, mode)) == (("init", 2, 2, ForwardMode.EXTEND))
        assert (page_table.tolist()) == ([[5, 6, 0, 0, 0, 0], [9, 0, 2, 0, 0, 0]])
        # The prefix flag rides along with the extend lengths to every leaf:
        # FlashMLA sizes its paged-prefix plan by it, and a dropped flag
        # overran that plan in-kernel (chunked prefill IMA).
        for leaf in leaves.values():
            assert (leaf.last_init_kwargs["extend_with_prefix"]) is (True)
            assert (leaf.last_init_kwargs["extend_prefix_lens"]) is (prefix)
        locs = router.write_locations(_layer(FULL), ForwardMode.EXTEND)
        # req 0 positions 4..8 over pages [5,6,0]: 24,25,26,27, then page 0 -> 0.
        # req 1 positions 0..3 over page 9: 36..39.
        assert (locs.tolist()) == ([24, 25, 26, 27, 0, 36, 37, 38, 39])
        router.forward(
            torch.zeros(9),
            torch.zeros(9),
            torch.zeros(9),
            _layer(FULL),
            None,
            ForwardMode.EXTEND,
            2,
            save_kv_cache=False,
        )
        assert (leaves[FULL].calls[-1][2]) is (locs)
        no_extends = torch.zeros(0, dtype=torch.int32)
        with pytest.raises((RuntimeError), match=("serves extend/mixed/idle")):
            router.init_forward_metadata(
                2,
                0,
                torch.arange(2, dtype=torch.int32),
                seq_lens,
                ForwardMode.DECODE,
                block_tables=self._tables(),
                extend_seq_lens=no_extends,
                extend_seq_lens_cpu=no_extends,
                extend_prefix_lens=no_extends,
                extend_prefix_lens_cpu=no_extends,
                extend_replay_lens_cpu=torch.zeros_like(no_extends),
                extend_prompt_lens_cpu=no_extends + no_extends,
                extend_with_prefix=False,
                query_shard=None,
                block_tables_cpu={},
            )

    def test_page_sharded_leaves_get_the_host_table_on_extend_rows(self):
        """A KVP page-sharded group's leaf gets the host page table on a pure
        extend or a MIXED round, prefix or not: the DSA leaf bounds each rank's
        owned index pages from it, and a mixed round's extend rows plan the KVP
        history prefill as a pure extend's do. Other groups never get it."""
        router, leaves = self._router()
        # configure_runtime marks the groups whose shard count exceeds one.
        router._page_sharded_groups = frozenset({FULL})
        tables = self._tables()

        def init(mode, num_extends, prefix_lens):
            new = torch.tensor([5, 4], dtype=torch.int32)[:num_extends]
            prefix = torch.tensor(prefix_lens, dtype=torch.int32)
            router.init_forward_metadata(
                2,
                num_extends,
                torch.arange(2, dtype=torch.int32),
                torch.tensor([9, 4], dtype=torch.int32),
                mode,
                block_tables=tables,
                extend_seq_lens=new,
                extend_seq_lens_cpu=new.clone(),
                extend_prefix_lens=prefix,
                extend_prefix_lens_cpu=prefix.clone(),
                extend_replay_lens_cpu=torch.zeros_like(prefix),
                extend_prompt_lens_cpu=prefix + new,
                extend_with_prefix=bool(prefix.any()),
                query_shard=None,
                block_tables_cpu={gid: table.clone() for gid, table in tables.items()},
            )
            return {
                gid: leaf.last_init_kwargs["page_table_cpu"]
                for gid, leaf in leaves.items()
            }

        for prefix in ([0, 0], [4, 0]):
            received = init(ForwardMode.EXTEND, 2, prefix)
            # The host mirror of the extend rows' kernel pages (holes are 0).
            assert received[FULL].tolist() == [[5, 6, 0], [9, 0, 2]]
            assert received[SWA] is None
        for prefix in ([0], [4]):
            received = init(ForwardMode.MIXED, 1, prefix)
            assert received[FULL].tolist() == [[5, 6, 0]]
            assert received[SWA] is None

    def test_extend_init_rejects_bounded_replay_rows(self):
        """Paged leaves write every input row unconditionally, so a replayed
        prefix (rows the hit already holds) must fail loud instead of being
        rewritten into shared pages."""
        router, _ = self._router()
        seq_lens = torch.tensor([9, 4], dtype=torch.int32)
        prefix = torch.tensor([4, 0], dtype=torch.int32)
        new = torch.tensor([5, 4], dtype=torch.int32)
        with pytest.raises((RuntimeError), match=("cannot mask bounded-replay")):
            router.init_forward_metadata(
                2,
                2,
                torch.arange(2, dtype=torch.int32),
                seq_lens,
                ForwardMode.EXTEND,
                block_tables=self._tables(),
                extend_seq_lens=new,
                extend_seq_lens_cpu=new.clone(),
                extend_prefix_lens=prefix,
                extend_prefix_lens_cpu=prefix.clone(),
                extend_replay_lens_cpu=torch.tensor([2, 0], dtype=torch.int32),
                extend_prompt_lens_cpu=prefix + new,
                extend_with_prefix=True,
                query_shard=None,
                block_tables_cpu={},
            )

    def test_mixed_round_slices_decode_requests_after_the_extend_requests(self):
        router, leaves = self._router(spec=1)
        # Request 0 extends (prefix 4, 5 new tokens), request 1 decodes at
        # seq 4.
        seq_lens = torch.tensor([9, 4], dtype=torch.int32)
        router.init_forward_metadata(
            2,
            1,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            ForwardMode.MIXED,
            block_tables=self._tables(),
            extend_seq_lens=torch.tensor([5], dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor([5], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([4], dtype=torch.int32),
            extend_prefix_lens_cpu=torch.tensor([4], dtype=torch.int32),
            extend_replay_lens_cpu=torch.zeros_like(
                torch.tensor([4], dtype=torch.int32)
            ),
            extend_prompt_lens_cpu=torch.tensor([4], dtype=torch.int32)
            + torch.tensor([5], dtype=torch.int32),
            extend_with_prefix=True,
            query_shard=None,
            block_tables_cpu={},
        )
        assert (router.write_locations(_layer(FULL), ForwardMode.EXTEND).tolist()) == (
            [24, 25, 26, 27, 0]
        )
        # Decode request 1: pos 3 on page 9 -> 39.
        assert (router.write_locations(_layer(FULL), ForwardMode.DECODE).tolist()) == (
            [39]
        )
        # The prologue's slots for the whole forward: extend rows, decode rows,
        # then padding; wider than the (here empty) buffer, so a fresh tensor.
        assert (
            router.padded_write_locations(_layer(FULL), ForwardMode.MIXED, 6).tolist()
        ) == ([24, 25, 26, 27, 0, 39])
        assert (
            router.padded_write_locations(_layer(FULL), ForwardMode.MIXED, 8).tolist()
        ) == ([24, 25, 26, 27, 0, 39, 0, 0])
        router.forward(
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            _layer(FULL),
            None,
            ForwardMode.DECODE,
            1,
            save_kv_cache=False,
        )
        assert (leaves[FULL].calls[-1][2].tolist()) == ([39])

    def test_a_narrower_tree_verify_writes_its_windows_first_slots(self):
        """One request verifying the first rows of its tree window (the
        EAGLE-Harness verify width buckets, down to the root alone) writes
        those rows' window slots; without a bound tree the rows must cover the
        window."""
        router, _ = self._router(spec=4)
        refresh = dict(forward_mode=ForwardMode.DECODE, block_tables=self._tables(bs=1))
        router.refresh_decode_metadata(
            1,
            1,
            torch.arange(1, dtype=torch.int32),
            torch.tensor([9], dtype=torch.int32),
            **refresh,
        )
        with pytest.raises(ValueError, match="4 decode write slots for 2 rows"):
            router.padded_write_locations(_layer(FULL), ForwardMode.DECODE, 2)
        router.bind_tree_verify(
            TreeVerifyInputs(
                torch.zeros(16, dtype=torch.int64),
                4,
                torch.zeros((4, 4), dtype=torch.int32),
            )
        )
        window = router.write_locations(_layer(FULL), ForwardMode.DECODE)
        # Positions 5..8: page 6 slots 1..3, then the unmapped page (dummy 0).
        assert window.tolist() == [25, 26, 27, 0]
        narrow = router.padded_write_locations(_layer(FULL), ForwardMode.DECODE, 2)
        assert narrow.tolist() == [25, 26]
        assert narrow.data_ptr() == window.data_ptr()

        # Two requests: each one's leading slots, request-major.
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([9, 12], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(bs=2),
        )
        window = router.write_locations(_layer(FULL), ForwardMode.DECODE)
        # Request 1, positions 8..11: page 2 slots 0..3.
        assert window.tolist() == [25, 26, 27, 0, 8, 9, 10, 11]
        narrow = router.padded_write_locations(_layer(FULL), ForwardMode.DECODE, 4)
        assert narrow.tolist() == [25, 26, 8, 9]
        # One row each (an EAGLE-Harness W=0 round): a dense vector, as the
        # prologue requires.
        roots = router.padded_write_locations(_layer(FULL), ForwardMode.DECODE, 2)
        assert roots.tolist() == [25, 8] and roots.is_contiguous()
        with pytest.raises(ValueError, match="8 decode write slots for 3 rows"):
            router.padded_write_locations(_layer(FULL), ForwardMode.DECODE, 3)

    def test_a_graph_padded_mixed_round_records_the_persistent_buffer(self):
        router, _ = self._router(spec=1)
        router.init_cuda_graph_state(4, max_extend_tokens=8)
        five, four = (torch.tensor([n], dtype=torch.int32) for n in (5, 4))
        router.init_forward_metadata(
            2,
            1,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([9, 4], dtype=torch.int32),
            ForwardMode.MIXED,
            block_tables=self._tables(),
            extend_seq_lens=five,
            extend_seq_lens_cpu=five.clone(),
            extend_prefix_lens=four,
            extend_prefix_lens_cpu=four.clone(),
            extend_replay_lens_cpu=torch.zeros_like(four),
            extend_prompt_lens_cpu=four + five,
            extend_with_prefix=True,
            query_shard=None,
            block_tables_cpu={},
        )
        padded = router.padded_write_locations(_layer(FULL), ForwardMode.MIXED, 8)
        assert (padded.tolist()) == ([24, 25, 26, 27, 0, 39, 0, 0])
        assert (padded.data_ptr()) == (router.stacks.extend_locs[0].data_ptr())

    def test_draft_step_zero_local_decode_writes_the_full_extend_span(self):
        router, leaves = self._router(is_draft=True, spec=1)
        seq_lens = torch.tensor([9], dtype=torch.int32)
        extend_seq_lens = torch.tensor([5], dtype=torch.int32)
        extend_prefix_lens = torch.tensor([4], dtype=torch.int32)
        router.init_forward_metadata(
            1,
            1,
            torch.arange(1, dtype=torch.int32),
            seq_lens,
            ForwardMode.EXTEND,
            block_tables=self._tables(1),
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens.clone(),
            extend_prefix_lens=extend_prefix_lens,
            extend_prefix_lens_cpu=extend_prefix_lens.clone(),
            extend_replay_lens_cpu=torch.zeros_like(extend_prefix_lens),
            extend_prompt_lens_cpu=extend_prefix_lens + extend_seq_lens,
            extend_with_prefix=True,
            query_shard=None,
            block_tables_cpu={},
        )
        router.refresh_decode_metadata(
            1,
            1,
            torch.arange(1, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(1),
            num_extends=1,
        )
        router.forward(
            torch.zeros(1),
            torch.zeros(5),
            torch.zeros(5),
            _layer(FULL),
            None,
            ForwardMode.DECODE,
            1,
            save_kv_cache=False,
        )
        assert (leaves[FULL].calls[-1][2].tolist()) == ([24, 25, 26, 27, 0])

    def test_draft_step_zero_one_token_extend_ignores_q_k_shape_equality(self):
        router, leaves = self._router(is_draft=True, spec=1)
        seq_lens = torch.tensor([5], dtype=torch.int32)
        one = torch.ones(1, dtype=torch.int32)
        prefix = torch.tensor([4], dtype=torch.int32)
        router.init_forward_metadata(
            1,
            1,
            torch.arange(1, dtype=torch.int32),
            seq_lens,
            ForwardMode.EXTEND,
            block_tables=self._tables(1),
            extend_seq_lens=one,
            extend_seq_lens_cpu=one.clone(),
            extend_prefix_lens=prefix,
            extend_prefix_lens_cpu=prefix.clone(),
            extend_replay_lens_cpu=torch.zeros_like(prefix),
            extend_prompt_lens_cpu=prefix + one,
            extend_with_prefix=True,
            query_shard=None,
            block_tables_cpu={},
        )
        router.refresh_decode_metadata(
            1,
            1,
            torch.arange(1, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(1),
            num_extends=1,
        )
        q = torch.zeros(1)
        router.forward_decode(q, q, q, _layer(FULL), None, 1, save_kv_cache=False)
        assert (leaves[FULL].calls[-1][2].tolist()) == ([24])

    def _mixed_draft_router(self):
        """A draft router after a MIXED round's refresh: request 0 extends five
        tokens, request 1 decodes one verify row."""
        router, leaves = self._router(is_draft=True, spec=1)
        seq_lens = torch.tensor([9, 4], dtype=torch.int32)
        extend_seq_lens = torch.tensor([5], dtype=torch.int32)
        extend_prefix_lens = torch.tensor([4], dtype=torch.int32)
        router.init_forward_metadata(
            2,
            1,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            ForwardMode.MIXED,
            block_tables=self._tables(),
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens.clone(),
            extend_prefix_lens=extend_prefix_lens,
            extend_prefix_lens_cpu=extend_prefix_lens.clone(),
            extend_replay_lens_cpu=torch.zeros_like(extend_prefix_lens),
            extend_prompt_lens_cpu=extend_prefix_lens + extend_seq_lens,
            extend_with_prefix=True,
            query_shard=None,
            block_tables_cpu={},
        )
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(),
            num_extends=1,
        )
        return router, leaves

    def test_draft_step_zero_mixed_decode_composes_both_windows(self):
        router, leaves = self._mixed_draft_router()
        router.forward(
            torch.zeros(2),
            torch.zeros(6),
            torch.zeros(6),
            _layer(FULL),
            None,
            ForwardMode.DECODE,
            2,
            save_kv_cache=False,
        )
        assert (leaves[FULL].calls[-1][2].tolist()) == ([24, 25, 26, 27, 0, 39])

        later = router.publish_draft_step_locations(
            cache_start=torch.tensor([4, 0], dtype=torch.int32), num_tokens=1
        )
        router.forward(
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2),
            _layer(FULL),
            None,
            ForwardMode.DECODE,
            2,
            save_kv_cache=False,
        )
        assert (leaves[FULL].calls[-1][2].data_ptr()) == (later.data_ptr())
        assert (later.tolist()) == ([24, 36])

    def test_draft_step_zero_mixed_dispatch_writes_every_row(self):
        """Eagle3 prepares a MIXED round's step 0 in the round's own mode."""
        router, _ = self._mixed_draft_router()
        slots = router.forward_write_locations(_layer(FULL), ForwardMode.MIXED)
        assert (slots.tolist()) == ([24, 25, 26, 27, 0, 39])

    def test_capture_seeds_with_idle_rows_then_calls_leaf_capture_hooks(self):
        router, leaves = self._router()
        placeholder = {
            FULL: torch.ones((4, 3), dtype=torch.int32),
            SWA: torch.ones((4, 3), dtype=torch.int32),
        }
        router.init_forward_metadata_capture_cuda_graph(
            4,
            torch.arange(4, dtype=torch.int32),
            torch.ones(4, dtype=torch.int32),
            ForwardMode.DECODE,
            block_tables=placeholder,
        )
        assert (leaves[FULL].calls[-2]) == (("refresh", 4, 0, 0, True))
        assert (int(leaves[FULL].page_table_buf.abs().sum())) == (0)
        assert (router.decode_write_locations.by_group[SWA].tolist()) == ([0, 0, 0, 0])

    def test_request_slots_reach_every_leaf_after_each_metadata_build(self):
        # The one side channel beyond page_table/seq_lens: leaves owning
        # per-request side state (DSA's KPool tails) learn this forward's
        # pool slots after the build that could have reset them.
        router, leaves = self._router()
        req = torch.tensor([7, 3], dtype=torch.int32)
        seq = torch.tensor([5, 9], dtype=torch.int32)
        router.refresh_decode_metadata(
            2,
            2,
            req,
            seq,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(),
            num_extends=0,
            for_graph_replay=False,
        )
        for leaf in leaves.values():
            kinds = [c[0] for c in leaf.calls]
            assert (kinds[-2:]) == (["refresh", "slots"])
            assert (leaf.calls[-1][1].tolist()) == ([7, 3])

    def test_single_group_model_surface_proxies_to_the_sole_leaf(self):
        leaf = _StubLeaf(4)
        router = CacheGroupRouter(
            None,
            is_draft=False,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=None,
        )
        router.bind(_geometry(), {FULL: leaf})
        assert (router.chunked_prefill_metadata) == ("chunk-meta")
        multi, _ = self._router()
        with pytest.raises((RuntimeError), match=("single attention cache group")):
            _ = multi.chunked_prefill_metadata

    def test_dsa_query_shard_surface_proxies_to_the_sole_leaf(self):
        """A DSA model's own selection over KVP pages reaches the leaf's
        sharded-extend plan and index-K history gather through the router."""
        leaf = _StubLeaf(4)
        meta = object()
        gathered = (object(), None)
        calls = []
        leaf.require_query_shard_metadata = lambda: meta
        leaf.gather_history_index_k = lambda layer_id, pool, group: (
            calls.append((layer_id, pool, group)) or gathered
        )
        router = CacheGroupRouter(
            None,
            is_draft=False,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=None,
        )
        router.bind(_geometry(), {FULL: leaf})
        assert (router.require_query_shard_metadata()) is (meta)
        pool, group = object(), object()
        assert (router.gather_history_index_k(3, pool, group)) is (gathered)
        assert (calls) == ([(3, pool, group)])
        multi, _ = self._router()
        with pytest.raises((RuntimeError), match=("single attention cache group")):
            multi.require_query_shard_metadata()

    def test_draft_write_locations_ride_the_history_stack(self):
        """The drafters' in-graph slot math reads the router's address-stable
        full-history table in the stack: page-size invariant vs the raw table,
        and the view survives refreshes at the same address (the capture
        contract the deleted DraftPageStaging carried)."""
        router, _ = self._router(is_draft=True)
        raw = torch.tensor([[5, 6, 2], [9, 3, 7]], dtype=torch.int32)
        tables = {
            FULL: raw,
            SWA: raw,
            "linear_attention_0": torch.ones((2, 2), dtype=torch.int32),
        }
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([9, 4], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )
        view = router.draft_history_view()
        assert (view.page_size) == (4)  # FULL leaf kernel page
        # FULL leaf: max_num_pages = ceil(context_len 24 / kernel page 4) = 6.
        assert (view.max_tokens) == (6 * 4)
        out = torch.zeros(4, dtype=torch.int64)
        router.draft_write_locations_uniform(
            out, cache_start=torch.tensor([4, 7], dtype=torch.int32), num_tokens=2
        )
        # Raw-table math (P=4): req0 pos 4,5 -> raw page 6 slots 0,1 = 24,25;
        # req1 pos 7 -> page 3 slot 3 = 15, pos 8 -> page 7 slot 0 = 28.
        assert (out.tolist()) == ([24, 25, 15, 28])
        # Address stability across refreshes: the same storage is rewritten.
        ptr = view.table.data_ptr()
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([9, 4], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )
        assert (router.draft_history_view().table.data_ptr()) == (ptr)

    def test_mtp_missing_prefix_preserves_each_groups_landed_pages(self):
        router, _ = self._router(is_draft=True, spec=4)
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            torch.tensor([4, 4], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(),
        )
        starts = torch.tensor([-2, 0], dtype=torch.int32)
        router.publish_draft_step_locations(starts, 4)
        views = router.decode_write_locations.by_group
        saved = {gid: locs.clone() for gid, locs in views.items()}
        missing = torch.tensor([True, True, True, False, False, False, False, False])
        router.mask_draft_write_locations(missing)
        for gid in (FULL, SWA):
            assert torch.equal(views[gid], saved[gid].masked_fill(missing, 0))
            assert views[gid][3] == saved[gid][2] + 1
        router.publish_draft_step_locations(starts, 4)
        for gid in (FULL, SWA):
            assert torch.equal(views[gid], saved[gid])

    def test_draft_hooks_fan_out_to_every_leaf(self):
        router, leaves = self._router()
        router.advance_draft_forward_metadata(torch.tensor([3, 5], dtype=torch.int32))
        for leaf in leaves.values():
            assert (leaf.seq_lens_buf[:2].tolist()) == ([3, 5])
        router.update_draft_forward_metadata(torch.tensor([7, 7], dtype=torch.int32))
        assert (leaves[SWA].seq_lens_buf[:2].tolist()) == ([7, 7])
        assert (router.child_backends()) == ((leaves[FULL], leaves[SWA]))

    def test_mtp_frontier_reaches_each_leaf_through_its_own_hook(self):
        """The MTP re-anchor is dispatched to the leaf's
        ``update_draft_forward_metadata``: a leaf with per-row metadata (DSA)
        re-expands its k-row shape there, while the leaf default is the plain
        seq_lens edit, so leaves without an override keep today's behavior."""

        class _KRowLeaf(_StubLeaf):
            def __init__(self, kernel_page_size):
                super().__init__(kernel_page_size)
                self.frontiers: list[list[int]] = []

            def update_draft_forward_metadata(self, frontier):
                self.frontiers.append(frontier.tolist())

        leaves = {FULL: _KRowLeaf(4), SWA: _StubLeaf(2)}
        router = CacheGroupRouter(
            lambda gid, grain: leaves[gid],
            is_draft=True,
            spec_num_tokens=4,
            device="cpu",
            consumed_group_ids=None,
        )
        router.set_cache_pool(_router_pool())
        router.init_cuda_graph_state(4)

        router.update_draft_forward_metadata(torch.tensor([7, 3], dtype=torch.int32))

        assert (leaves[FULL].frontiers) == ([[7, 3]])
        assert (leaves[FULL].seq_lens_buf[:2].tolist()) == ([0, 0])
        assert (leaves[SWA].seq_lens_buf[:2].tolist()) == ([7, 3])

    def test_every_metadata_build_clears_the_sparse_topk_share(self):
        """The sparse layers' shared selection is per forward: extend init,
        decode refresh and capture seeding each start it empty, so a "shared"
        layer can never consume the previous forward's top-k."""
        router, _ = self._router()
        share = router.sparse_topk
        assert (share) is (router.sparse_topk), "one share per node"

        def publish():
            share.prefill, share.decode = object(), object()

        publish()
        seq_lens = torch.tensor([9, 4], dtype=torch.int32)
        new = torch.tensor([3, 1], dtype=torch.int32)
        prefix = torch.zeros(2, dtype=torch.int32)
        router.init_forward_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            ForwardMode.EXTEND,
            block_tables=self._tables(),
            extend_seq_lens=new,
            extend_seq_lens_cpu=new.clone(),
            extend_prefix_lens=prefix,
            extend_prefix_lens_cpu=prefix.clone(),
            extend_replay_lens_cpu=torch.zeros_like(prefix),
            extend_prompt_lens_cpu=prefix + new,
            extend_with_prefix=False,
            query_shard=None,
            block_tables_cpu={},
        )
        assert ((share.prefill, share.decode)) == ((None, None))

        publish()
        router.refresh_decode_metadata(
            2,
            2,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self._tables(),
        )
        assert ((share.prefill, share.decode)) == ((None, None))

        publish()
        router.init_forward_metadata_capture_cuda_graph(
            2,
            torch.arange(2, dtype=torch.int32),
            torch.ones(2, dtype=torch.int32),
            ForwardMode.DECODE,
            block_tables=self._tables(),
        )
        assert ((share.prefill, share.decode)) == ((None, None))

        # The drafter's in-loop seq_lens edit is not a new forward: it leaves
        # the share it just attached alone.
        publish()
        kept = (share.prefill, share.decode)
        router.advance_draft_forward_metadata(torch.ones(2, dtype=torch.int32))
        assert ((share.prefill, share.decode)) == (kept)


def _spec(
    group_id,
    granularity=4,
    attn_kind="full_history",
    rows_per_page=None,
    entry_stride_tokens=None,
    sliding_window_tokens=None,
):
    return CacheGroupSpec(
        group_id=group_id,
        attn_kind=attn_kind,
        rows_per_page=(
            None
            if attn_kind == "state"
            else (rows_per_page if rows_per_page is not None else granularity)
        ),
        entry_stride_tokens=(
            None
            if attn_kind == "state"
            else (entry_stride_tokens if entry_stride_tokens is not None else 1)
        ),
        sliding_window_tokens=sliding_window_tokens,
        replayable=False,
    )


def _pool(*specs):
    return make_mha_pool_for_groups(tuple(specs), device="cpu")


class TestCacheGroupRouterRebindTest:
    """A same-geometry rebind must keep the leaves it already initialised."""

    def _router(self):
        built = []

        def factory(group_id, granularity):
            leaf = _StubLeaf(granularity)
            built.append(group_id)
            return leaf

        router = CacheGroupRouter(
            factory,
            is_draft=False,
            spec_num_tokens=1,
            device="cpu",
            consumed_group_ids=None,
        )
        return router, built

    def test_same_geometry_rebind_keeps_leaves_and_their_state(self):
        router, built = self._router()
        specs = (
            _spec(FULL),
            _spec(SWA),
            _spec("linear_attention_0", attn_kind="state"),
        )
        router.set_cache_pool(_pool(*specs))
        assert (sorted(built)) == (sorted([FULL, SWA]))
        first = dict(router.leaves)
        counter = object()
        router.register_step_counter(counter)
        router._stacks = object()
        router.decode_write_locations = object()

        bigger = _pool(*specs)  # a different pool object, the same published geometry
        router.set_cache_pool(bigger)

        assert (len(built)) == (2), "leaves must not be rebuilt"
        assert (router._stacks) is None
        assert (router.decode_write_locations) is None
        assert (router._extend_write_locations) is None
        assert (router._decode_views) == ({})
        assert (router._decode_request_offset) == (0)
        for gid, leaf in router.leaves.items():
            assert (leaf) is (first[gid])
            assert (leaf.step_counter) is (counter)
            assert (leaf.cache_pool) is (bigger)
        assert (router.cache_pool) is (bigger)

    def test_changed_geometry_rebind_is_rejected(self):
        router, built = self._router()
        original = _pool(_spec(FULL), _spec(SWA))
        router.set_cache_pool(original)
        first = dict(router.leaves)

        with pytest.raises((RuntimeError)):
            router.set_cache_pool(_pool(_spec(FULL, granularity=8), _spec(SWA)))

        assert (len(built)) == (2)
        assert (router.leaves) == (first)
        assert (router.cache_pool) is (original)
        router.set_cache_pool(original)
        assert (router.leaves) == (first)

    def test_same_span_but_different_row_geometry_is_rejected(self):
        """Equal products do not make two published row geometries identical."""
        router, _ = self._router()
        original = _pool(
            _spec(FULL, granularity=4, rows_per_page=4, entry_stride_tokens=1),
        )
        changed = _pool(
            _spec(FULL, granularity=4, rows_per_page=2, entry_stride_tokens=2),
        )
        router.set_cache_pool(original)

        with pytest.raises((RuntimeError), match=("different geometry")):
            router.set_cache_pool(changed)

        assert (router.cache_pool) is (original)

    def test_reordered_full_history_groups_match_a_fresh_bind(self):
        """Spec declaration order is not published geometry."""
        probe_specs = (_spec(FULL), _spec("full_history_1"))
        real_specs = tuple(reversed(probe_specs))
        rebound, _ = self._router()
        rebound.set_cache_pool(_pool(*probe_specs))

        rebound.set_cache_pool(_pool(*real_specs))

        fresh, _ = self._router()
        fresh.set_cache_pool(_pool(*real_specs))
        assert (rebound.geometry) == (fresh.geometry)
        assert (rebound.geometry.full_history_group_id) == (
            fresh.geometry.full_history_group_id
        )

    def test_rebind_rejects_a_changed_sliding_window(self):
        """The window length is part of the scheduler's cache-group contract."""
        router, _ = self._router()
        original = _pool(
            _spec(FULL, attn_kind="full_history"),
            _spec(SWA, attn_kind="sliding_window", sliding_window_tokens=128),
        )
        changed = _pool(
            _spec(FULL, attn_kind="full_history"),
            _spec(SWA, attn_kind="sliding_window", sliding_window_tokens=256),
        )
        router.set_cache_pool(original)

        with pytest.raises((RuntimeError), match=("different geometry")):
            router.set_cache_pool(changed)

        assert (router.cache_pool) is (original)

    def test_rebind_rejects_a_changed_group_attn_kind(self):
        """A group's attention kind is part of its published contract."""
        router, _ = self._router()
        original = _pool(
            _spec(FULL, attn_kind="full_history"),
            _spec(SWA, attn_kind="sliding_window", sliding_window_tokens=128),
        )
        changed = _pool(
            _spec(FULL, attn_kind="full_history"),
            _spec(SWA, attn_kind="full_history"),
        )
        router.set_cache_pool(original)

        with pytest.raises((RuntimeError), match=("different geometry")):
            router.set_cache_pool(changed)

        assert (router.cache_pool) is (original)

    def test_the_alias_gate_sees_through_modules(self):
        """Registered side backends are nn.Modules; a view they keep must be found."""
        slab = torch.zeros(4, 4)

        class _Side(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._verify_scratch = slab[1:3]

        node = SimpleNamespace(indexer_backend=_Side())
        assert (len(reachable_tensors(node))) == (1)
        with pytest.raises((AssertionError), match=("indexer_backend")):
            assert_no_alias(node, storages_of(slab))

    def test_a_rebound_router_matches_a_fresh_one_field_by_field(self):
        specs = (_spec(FULL), _spec(SWA))
        rebound, _ = self._router()
        rebound.set_cache_pool(_pool(*specs))
        rebound.init_cuda_graph_state(2)
        old_tensors = [
            t
            for node in (rebound, *rebound.leaves.values())
            for t in reachable_tensors(node)
        ]
        old = storages_of(*old_tensors)
        # A served round's per-forward state, which the rebind must forget.
        rebound._decode_views[(1, 1)] = object()
        rebound.decode_write_locations = object()
        rebound._extend_write_locations = {FULL: torch.zeros(1)}
        rebound._decode_request_offset = 3
        rebound.set_cache_pool(_pool(*specs))
        rebound.init_cuda_graph_state(2)
        fresh, _ = self._router()
        fresh.set_cache_pool(_pool(*specs))
        fresh.init_cuda_graph_state(2)

        assert (binding_state(rebound)) == (binding_state(fresh))
        for node in (rebound, *rebound.leaves.values()):
            assert_no_alias(node, old)
        assert (len(old_tensors)) >= (2 * len(rebound.leaves))

    def test_metadata_before_the_re_init_fails_loudly(self):
        router, _ = self._router()
        specs = (_spec(FULL), _spec(SWA))
        router.set_cache_pool(_pool(*specs))
        router.init_cuda_graph_state(2)

        router.set_cache_pool(_pool(*specs))

        with pytest.raises((RuntimeError), match=("init_cuda_graph_state must run")):
            router.stacks

    def test_rebound_leaves_are_as_unbound_as_fresh_ones(self):
        """Graph buffers and views only come back with init_cuda_graph_state."""
        router, _ = self._router()
        specs = (_spec(FULL), _spec(SWA))
        router.set_cache_pool(_pool(*specs))
        router.init_cuda_graph_state(2)
        for leaf in router.leaves.values():
            leaf._decode_views_by_bs[1] = object()
            leaf._prefix_history = object()

        router.set_cache_pool(_pool(*specs))

        for leaf in router.leaves.values():
            assert (leaf.page_table_buf) is None
            assert (leaf.seq_lens_buf) is None
            assert (leaf._decode_views_by_bs) == ({})
            assert (leaf._prefix_history) is None


class TestPagedLeafRebindTest:
    """Rebinding drops forward/graph views, including state owned by a base class."""

    def _optional_slots(self, backend_cls):
        slots = set()
        for owner in backend_cls.__mro__:
            # Common paged state has separate rebind coverage above. Include
            # intermediate owners such as MLAMetadataBackend in the leaf check.
            if owner is PagedAttentionBackend:
                break
            init = owner.__dict__.get("__init__")
            if init is None:
                continue
            tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Attribute)
                    and isinstance(node.target.value, ast.Name)
                    and node.target.value.id == "self"
                    and ast.unparse(node.annotation).endswith("| None")
                ):
                    slots.add(node.target.attr)
        return slots

    def _check(self, backend_cls, expected, **publish_reads):
        slots = self._optional_slots(backend_cls)
        assert slots
        assert sorted(slots) == sorted(expected)
        leaf = backend_cls.__new__(backend_cls)
        leaf._init_pool_binding()
        leaf.cache_pool = object()
        for name, value in publish_reads.items():
            setattr(leaf, name, value)
        stale = object()
        for name in expected:
            setattr(leaf, name, stale)
        pool = object()

        leaf.set_cache_pool(pool)

        assert (leaf.cache_pool) is (pool)
        for name in expected:
            _pytest_obj_1 = getattr(leaf, name)
            _pytest_msg_2 = name
            assert _pytest_obj_1 is None, _pytest_msg_2

    def test_mha_leaf_forgets_the_previous_forward(self):
        from tokenspeed.runtime.layers.attention.backends.paged.mha import (
            MHAAttnBackend,
        )

        self._check(
            MHAAttnBackend,
            [
                "decode_schedule_buf",
                "forward_decode_metadata",
                "forward_extend_metadata",
                "_packed_seq_lens_buf",
                "_block_end_lens",
            ],
        )

    def test_msa_leaf_forgets_the_previous_forward(self):
        from tokenspeed.runtime.layers.attention.backends.paged.msa import (
            MSAAttnBackend,
        )

        self._check(
            MSAAttnBackend, ["forward_decode_metadata", "forward_extend_metadata"]
        )

    def test_mla_leaf_forgets_the_previous_forward(self):
        from tokenspeed.runtime.layers.attention.backends.paged.mla import (
            MLAAttnBackend,
        )

        self._check(
            MLAAttnBackend,
            [
                "forward_decode_metadata",
                "forward_prefill_metadata",
                "chunked_prefill_metadata",
                "_block_page_table_buf",
                "_block_seq_lens_buf",
            ],
        )

    def test_trtllm_mha_leaf_forgets_the_previous_forward(self):
        from tokenspeed.runtime.layers.attention.backends.paged.trtllm import (
            TRTLLMMHAAttnBackend,
        )

        self._check(
            TRTLLMMHAAttnBackend,
            [
                "forward_prefill_metadata",
                "forward_decode_metadata",
                "spec_cache_seqlens_buf",
            ],
        )

    def test_trtllm_mla_leaf_forgets_the_previous_forward(self):
        from tokenspeed.runtime.layers.attention.backends.paged.trtllm_mla import (
            TRTLLMMLABackend,
        )

        self._check(
            TRTLLMMLABackend,
            [
                "forward_decode_metadata",
                "forward_prefill_metadata",
                "chunked_prefill_metadata",
            ],
        )

    @pytest.mark.skipif(
        not (torch.version.hip is None), reason=("FlashInfer wrappers are NVIDIA-only")
    )
    def test_flashmla_leaf_forgets_the_previous_forward(self):
        from tokenspeed.runtime.layers.attention.backends.paged.flashmla import (
            FlashMLABackend,
        )

        self._check(
            FlashMLABackend,
            [
                "forward_decode_metadata",
                "forward_prefill_metadata",
                "chunked_prefill_metadata",
                "_decode_tile_metadata",
                "kvp_block_granularity",
                "kvp_virtual_block_count",
                "dcp_metadata",
                "_dcp_visible_lens_buf",
                "_dcp_query_offsets",
                "_dcp_page_table_rows",
                "_dcp_kernel_seq_lens",
            ],
            workspace_buffer=torch.empty(1 << 20, dtype=torch.uint8, device="cuda"),
            indices_updater_prefill=SimpleNamespace(prefill_wrapper_ragged=None),
        )

    def test_trtllm_leaf_forgets_the_verify_views(self):
        from tokenspeed.runtime.layers.attention.backends.paged.trtllm import (
            TRTLLMMHAAttnBackend,
        )

        leaf = TRTLLMMHAAttnBackend.__new__(TRTLLMMHAAttnBackend)
        leaf._init_pool_binding()
        leaf._verify_views_by_bs = {1: object()}
        leaf.set_cache_pool(object())
        assert (leaf._verify_views_by_bs) == ({})

    @pytest.mark.skipif(
        not (torch.version.hip is None), reason=("FlashInfer wrappers are NVIDIA-only")
    )
    def test_flashmla_leaf_forgets_the_tile_keepalives(self):
        from tokenspeed.runtime.layers.attention.backends.paged.flashmla import (
            FlashMLABackend,
        )

        leaf = FlashMLABackend.__new__(FlashMLABackend)
        leaf._init_pool_binding()
        leaf.cache_pool = object()
        leaf._decode_tile_metadata_keepalive = [object()]
        leaf.workspace_buffer = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
        leaf.prefill_wrapper_ragged = leaf.prefill_wrapper_paged = object()
        leaf.indices_updater_prefill = SimpleNamespace(prefill_wrapper_ragged=object())
        leaf.set_cache_pool(object())
        assert (leaf._decode_tile_metadata_keepalive) == ([])
        assert (leaf.prefill_wrapper_paged) is not (leaf.prefill_wrapper_ragged)
        assert (leaf.indices_updater_prefill.prefill_wrapper_ragged) is (
            leaf.prefill_wrapper_ragged
        )

    def test_cutedsl_mla_leaf_forgets_the_previous_forward(self):
        from tokenspeed.runtime.layers.attention.backends.paged.tokenspeed_mla import (
            CuteDSLMLABackend,
        )

        self._check(
            CuteDSLMLABackend,
            [
                "forward_decode_metadata",
                "forward_prefill_metadata",
                "chunked_prefill_metadata",
                "_block_page_table_buf",
                "_block_seq_lens_buf",
                "_decode_split_kvs_buf",
                "_decode_split_offsets_buf",
                "_decode_split_tasks_buf",
                "_decode_split_tasks_storage",
                "_dcp",
            ],
        )

    def test_dsa_forgets_the_prefill_page_table_alias(self):
        from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

        backend = DSABackend.__new__(DSABackend)
        backend._init_pool_binding()
        backend._dense_backend = SimpleNamespace(
            validate_cache_pool=lambda pool: None,
            set_cache_pool=lambda pool: None,
            _bind=lambda pool: None,
        )
        backend._prefill_page_table = object()
        backend.kpool_runtime = SimpleNamespace(prefill_plan=object())
        backend.kpool_runtime.reset_forward = lambda req_pool_indices: setattr(
            backend.kpool_runtime, "prefill_plan", None
        )
        pool = object()

        backend.set_cache_pool(pool)

        assert (backend.cache_pool) is (pool)
        assert (backend._prefill_page_table) is None
        assert (backend.kpool_runtime.prefill_plan) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
