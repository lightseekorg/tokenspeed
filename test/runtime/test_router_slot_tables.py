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

"""Slot-indexed persistent block tables and incremental delta H2D for CacheGroupRouter."""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.cache_pool_test_utils import (  # noqa: E402
    assert_no_alias,
    binding_state,
    reachable_tensors,
    storages_of,
)

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.engine.scheduler_utils import (  # noqa: E402
    packed_block_tables_from_forward_op,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (  # noqa: E402
    BatchBlockTables,
    CacheBatchMetadata,
)
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (  # noqa: E402
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.base import (  # noqa: E402
    PagedAttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import (  # noqa: E402
    CacheGroupRouter,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (  # noqa: E402
    CacheRuntimeContract,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
)

FULL = "full_attention"
SWA = "sliding_attention"
STATE = "linear_attention"


class _SlotForwardOp:
    """Minimal scheduler forward op exporting windows, spans, and pool slots."""

    def __init__(self, slots, windows, spans) -> None:
        self.request_pool_indices = list(slots)
        self._windows = windows
        self._spans = spans

    def block_table_windows(self):
        return self._windows

    def block_table_spans(self):
        return self._spans


class _StubLeaf(PagedAttentionBackend):
    """Minimal paged leaf exercising copy-only decode buffer targets."""

    def __init__(
        self,
        *,
        kernel_page_size: int,
        max_num_pages: int,
        device: str,
        floor: int = 1,
    ) -> None:
        self.kernel_page_size = kernel_page_size
        self.max_num_pages = max_num_pages
        self.device = torch.device(device)
        self.spec_num_tokens = 1
        self._floor = floor
        self.page_table_buf = None
        self.seq_lens_buf = None
        self._decode_views_by_bs = {}
        self.published = []
        self.last_request_slots = None
        self._init_pool_binding()

    @property
    def decode_seq_lens_floor(self) -> int:
        return self._floor

    def validate_cache_group_read_range(self, cache_pool, group_id: str) -> None:
        del cache_pool, group_id

    def init_cuda_graph_state(self, max_bs: int) -> None:
        self.page_table_buf = torch.zeros(
            (max_bs, self.max_num_pages), dtype=torch.int32, device=self.device
        )
        self.seq_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=self.device
        )
        self._decode_views_by_bs = {}

    def decode_buffer_targets(self, bs: int):
        return (self.seq_lens_buf[:bs], self.page_table_buf[:bs])

    def publish_decode_metadata(
        self, bs: int, seq_lens: torch.Tensor, *, num_extends: int = 0
    ) -> None:
        self.published.append((bs, num_extends))

    def init_forward_metadata_capture_cuda_graph(
        self, bs: int, seq_lens: torch.Tensor, page_table: torch.Tensor, **kwargs
    ) -> None:
        del bs, seq_lens, page_table, kwargs

    def set_request_slots(self, slots: torch.Tensor) -> None:
        self.last_request_slots = slots

    def init_forward_metadata(self, *args, **kwargs) -> None:
        raise NotImplementedError

    def refresh_decode_metadata(self, *args, **kwargs) -> None:
        raise NotImplementedError

    def forward_extend(self, *args, **kwargs):
        raise NotImplementedError

    def forward_decode(self, *args, **kwargs):
        raise NotImplementedError


class _StubPool:
    """Minimal cache pool publishing cache_group_specs and atom strides."""

    def __init__(self, specs: tuple[CacheGroupSpec, ...], atom_mult: dict[str, int]):
        class _Arena:
            offload = None

            def __init__(self, s):
                self.cache_group_specs = s

        self.arena = _Arena(specs)
        self.paged_group_ids = tuple(
            s.group_id for s in specs if s.attn_kind != "state"
        )
        self._gran = {
            s.group_id: s.block_granularity for s in specs if s.attn_kind != "state"
        }
        self._atom_mult = atom_mult

    def atom_pages_per_block(self, gid: str, page_size: int, *, write_slot_dtype):
        del write_slot_dtype
        return (self._gran[gid] // page_size) * self._atom_mult.get(gid, 1)


def _two_group_specs() -> tuple[CacheGroupSpec, ...]:
    return (
        CacheGroupSpec(
            group_id=FULL,
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        ),
        CacheGroupSpec(
            group_id=SWA,
            attn_kind="sliding_window",
            rows_per_page=4,
            entry_stride_tokens=1,
            sliding_window_tokens=16,
            shard_count=1,
            replayable=True,
        ),
    )


def _make_router(
    device: str,
    *,
    max_bs: int = 4,
    num_slots: int = 16,
    spec_num_tokens: int = 2,
    specs: tuple[CacheGroupSpec, ...] | None = None,
) -> tuple[CacheGroupRouter, _StubPool]:
    if specs is None:
        specs = _two_group_specs()
    atom_mult = {FULL: 2, SWA: 1}
    pool = _StubPool(specs, atom_mult)

    def factory(gid: str, gran: int) -> _StubLeaf:
        page_size = 4 if gid == FULL else 2
        return _StubLeaf(
            kernel_page_size=page_size,
            max_num_pages=64,
            device=device,
            floor=2 if gid == FULL else 1,
        )

    router = CacheGroupRouter(
        factory,
        is_draft=False,
        spec_num_tokens=spec_num_tokens,
        device=device,
        consumed_group_ids=None,
    )
    router.set_cache_pool(pool)
    router.init_cuda_graph_state(
        max_bs,
        incremental_slot_count=num_slots,
        max_tokens_per_req=spec_num_tokens,
        overlap_schedule_depth=1,
    )
    return router, pool


def _contract_for(specs: tuple[CacheGroupSpec, ...]) -> CacheRuntimeContract:
    return CacheRuntimeContract(
        prefix_granularity=8,
        num_lcm_blocks=127,
        token_capacity=127 * 8,
        group_specs=specs,
        group_page_counts={s.group_id: 128 for s in specs},
        group_packing={s.group_id: 1 for s in specs},
    )


def _assert_matches_dense(
    slot_router: CacheGroupRouter,
    dense_router: CacheGroupRouter,
    op: _SlotForwardOp,
    admission_ids: list[int],
    contract: CacheRuntimeContract,
    *,
    padded_bs: int,
    seq_lens: torch.Tensor,
    device: str,
) -> BatchBlockTables:
    actual_bs = len(op.request_pool_indices)
    req_slots = torch.zeros((padded_bs,), dtype=torch.int64, device=device)
    req_slots[:actual_bs] = torch.tensor(
        op.request_pool_indices, dtype=torch.int64, device=device
    )

    slot_tables = slot_router.prepare_incremental_decode_tables(op, admission_ids)
    slot_meta = CacheBatchMetadata.from_forward_op(
        op,
        device=device,
        contract=contract,
        num_requests=actual_bs,
        validate_page_ids=False,
        host_tables=False,
        slot_tables=slot_tables,
    )
    slot_bt = slot_meta.tables(active_forward_op=op)
    slot_router.refresh_decode_metadata(
        padded_bs,
        actual_bs,
        req_slots,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=slot_bt,
        for_graph_replay=True,
    )

    dense_meta = CacheBatchMetadata.from_forward_op(
        op,
        device=device,
        contract=contract,
        num_requests=actual_bs,
        validate_page_ids=False,
        host_tables=False,
    )
    dense_bt = dense_meta.tables(active_forward_op=op)
    dense_router.refresh_decode_metadata(
        padded_bs,
        actual_bs,
        req_slots,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=dense_bt,
        for_graph_replay=True,
    )

    torch.testing.assert_close(
        slot_router.stacks.tables, dense_router.stacks.tables, atol=0, rtol=0
    )
    torch.testing.assert_close(
        slot_router.stacks.decode_locs, dense_router.stacks.decode_locs, atol=0, rtol=0
    )
    for gid in slot_router.group_ids:
        torch.testing.assert_close(
            slot_router.leaves[gid].page_table_buf,
            dense_router.leaves[gid].page_table_buf,
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            slot_router.leaves[gid].seq_lens_buf,
            dense_router.leaves[gid].seq_lens_buf,
            atol=0,
            rtol=0,
        )
    return slot_bt


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_zero_h2d_unchanged_and_exact_delta_upload_lifecycle(device):
    """Verify 0 H2D on steady decode and exact deltas across every transition."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    specs = _two_group_specs()
    contract = _contract_for(specs)
    slot_router, _ = _make_router(device, max_bs=4, num_slots=16, specs=specs)
    dense_router, _ = _make_router(device, max_bs=4, num_slots=0, specs=specs)
    slot_router.warmup_decode_kernels()

    recorded_runs: list[tuple[list[list[int]], list[int]]] = []
    from tokenspeed.runtime.layers.attention.backends import slot_tables as slot_mod

    orig_update = slot_mod.update_slot_block_tables

    def spy_update(slot_tables, runs, values):
        recorded_runs.append((runs.cpu().tolist(), values.cpu().tolist()))
        return orig_update(slot_tables, runs, values)

    with patch.object(slot_mod, "update_slot_block_tables", side_effect=spy_update):
        # Step 1: initial admission of two requests in slots 3 and 11.
        op1 = _SlotForwardOp(
            slots=[3, 11],
            windows={
                FULL: (np.array([[10, 11, 12], [20, 21, -1]], dtype=np.int32), 3),
                SWA: (np.array([[30, 31, 32], [40, 41, -1]], dtype=np.int32), 3),
            },
            spans={
                FULL: np.array([[0, 3], [0, 2]], dtype=np.int32),
                SWA: np.array([[0, 3], [0, 2]], dtype=np.int32),
            },
        )
        seq_lens = torch.tensor([20, 12, 1, 1], dtype=torch.int32, device=device)
        bt1 = _assert_matches_dense(
            slot_router,
            dense_router,
            op1,
            [101, 102],
            contract,
            padded_bs=4,
            seq_lens=seq_lens,
            device=device,
        )
        assert len(bt1) == 0  # No dense tables uploaded!
        assert set(bt1.slot_tables) == {FULL, SWA}
        assert len(recorded_runs) == 1
        assert len(recorded_runs[0][0]) == 4  # 2 groups x 2 slots

        # Step 2: unchanged pages (steady-state decode) -> ZERO H2D, ZERO scatter!
        recorded_runs.clear()
        seq_lens = torch.tensor([22, 14, 1, 1], dtype=torch.int32, device=device)
        with patch.object(
            torch.Tensor, "to", side_effect=AssertionError("unexpected H2D copy")
        ):
            st2 = slot_router.prepare_incremental_decode_tables(op1, [101, 102])
            packed2 = packed_block_tables_from_forward_op(
                op1,
                device,
                host_tables=False,
                num_reqs=2,
                expected_group_ids=(FULL, SWA),
                skip_group_ids=frozenset(st2),
            )
        assert packed2.tables == {}
        assert recorded_runs == []
        _assert_matches_dense(
            slot_router,
            dense_router,
            op1,
            [101, 102],
            contract,
            padded_bs=4,
            seq_lens=seq_lens,
            device=device,
        )
        assert recorded_runs == []

        # Step 3: slot 3 crosses a page boundary in FULL (+1 page) and slides
        # window in SWA (released 0->1, pages 3->4); slot 11 unchanged.
        recorded_runs.clear()
        op3 = _SlotForwardOp(
            slots=[3, 11],
            windows={
                FULL: (
                    np.array([[10, 11, 12, 13], [20, 21, -1, -1]], dtype=np.int32),
                    4,
                ),
                SWA: (
                    np.array([[31, 32, 33], [40, 41, -1]], dtype=np.int32),
                    4,
                ),
            },
            spans={
                FULL: np.array([[0, 4], [0, 2]], dtype=np.int32),
                SWA: np.array([[1, 4], [0, 2]], dtype=np.int32),
            },
        )
        seq_lens = torch.tensor([26, 15, 1, 1], dtype=torch.int32, device=device)
        _assert_matches_dense(
            slot_router,
            dense_router,
            op3,
            [101, 102],
            contract,
            padded_bs=4,
            seq_lens=seq_lens,
            device=device,
        )
        assert len(recorded_runs) == 1
        runs3, vals3 = recorded_runs[0]
        # Exactly 3 runs: FULL write col 3 (1 val), SWA clear col 0, SWA write col 3 (1 val).
        assert sorted(runs3) == sorted(
            [
                [0, 3, 3, 1, 0],
                [1, 3, 0, 1, -1],
                [1, 3, 3, 1, 1],
            ]
        )
        assert vals3 == [13, 33]

        # Step 4: CoW split / interior page replacement on same admission (slot 11).
        recorded_runs.clear()
        op4 = _SlotForwardOp(
            slots=[3, 11],
            windows={
                FULL: (
                    np.array([[10, 11, 12, 13], [20, 99, -1, -1]], dtype=np.int32),
                    4,
                ),
                SWA: (
                    np.array([[31, 32, 33], [40, 41, -1]], dtype=np.int32),
                    4,
                ),
            },
            spans={
                FULL: np.array([[0, 4], [0, 2]], dtype=np.int32),
                SWA: np.array([[1, 4], [0, 2]], dtype=np.int32),
            },
        )
        _assert_matches_dense(
            slot_router,
            dense_router,
            op4,
            [101, 102],
            contract,
            padded_bs=4,
            seq_lens=seq_lens,
            device=device,
        )
        assert len(recorded_runs) == 1
        assert recorded_runs[0] == ([[0, 11, 1, 1, 0]], [99])

        # Step 5: slot 3 reused by a NEW admission (201) with fewer pages (2)
        # AND slot 11 shrinks on the SAME admission (102: 2 -> 1 page).
        recorded_runs.clear()
        op5 = _SlotForwardOp(
            slots=[3, 11],
            windows={
                FULL: (np.array([[50, 51], [20, -1]], dtype=np.int32), 2),
                SWA: (np.array([[60, 61], [40, -1]], dtype=np.int32), 2),
            },
            spans={
                FULL: np.array([[0, 2], [0, 1]], dtype=np.int32),
                SWA: np.array([[0, 2], [0, 1]], dtype=np.int32),
            },
        )
        seq_lens = torch.tensor([10, 4, 1, 1], dtype=torch.int32, device=device)
        _assert_matches_dense(
            slot_router,
            dense_router,
            op5,
            [201, 102],
            contract,
            padded_bs=4,
            seq_lens=seq_lens,
            device=device,
        )
        assert len(recorded_runs) == 1
        # Slot 3 stale cols [2, 4) in FULL & SWA cleared; slot 11 col [1, 2) cleared!
        assert slot_router._slot_block_tables[0, 3, :4].tolist() == [50, 51, 0, 0]
        assert slot_router._slot_block_tables[1, 3, :4].tolist() == [60, 61, 0, 0]
        assert slot_router._slot_block_tables[0, 11, :4].tolist() == [20, 0, 0, 0]
        assert slot_router._slot_block_tables[1, 11, :4].tolist() == [40, 0, 0, 0]

        # Step 6: discontinuous sliding-window jump on slot 3: [0, 2) -> [8, 10).
        recorded_runs.clear()
        op6 = _SlotForwardOp(
            slots=[3],
            windows={
                FULL: (np.array([[50, 51]], dtype=np.int32), 2),
                SWA: (np.array([[70, 71]], dtype=np.int32), 10),
            },
            spans={
                FULL: np.array([[0, 2]], dtype=np.int32),
                SWA: np.array([[8, 10]], dtype=np.int32),
            },
        )
        seq_lens = torch.tensor([36, 1, 1, 1], dtype=torch.int32, device=device)
        _assert_matches_dense(
            slot_router,
            dense_router,
            op6,
            [201],
            contract,
            padded_bs=4,
            seq_lens=seq_lens,
            device=device,
        )
        assert slot_router._slot_block_tables[1, 3, :12].tolist() == [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            70,
            71,
            0,
            0,
        ]


def test_empty_windows_and_reused_scheduler_arrays():
    router, _ = _make_router("cpu", max_bs=4, num_slots=12, specs=_two_group_specs())
    spans = np.zeros((1, 2), dtype=np.int32)
    windows = {gid: (np.empty((1, 0), dtype=np.int32), 3) for gid in (FULL, SWA)}
    op = _SlotForwardOp([3], windows, {FULL: spans, SWA: spans})
    tables = router.prepare_incremental_decode_tables(op, [17])
    assert set(tables) == {FULL, SWA}
    assert router.prepare_incremental_decode_tables(op, [17]) is tables

    for gid in windows:
        windows[gid] = (np.array([[11, 12]], dtype=np.int32), 3)
    spans[0] = (1, 3)
    router.prepare_incremental_decode_tables(op, [17])
    assert tables[FULL].slot_table[3, :3].tolist() == [0, 11, 12]
    windows[FULL][0][0, 1] = 29
    router.prepare_incremental_decode_tables(op, [17])
    assert tables[FULL].slot_table[3, :3].tolist() == [0, 11, 29]
    assert tables[SWA].slot_table[3, :3].tolist() == [0, 11, 12]

    spans[0] = (2, 2)
    router.prepare_incremental_decode_tables(op, [17])
    assert tables[FULL].slot_table[3, :3].tolist() == [0, 0, 0]


def test_router_slot_tables_rebind_and_shared_draft_init():
    """Rebind drops old slot tables with zero aliases; shared draft keeps them."""
    specs = _two_group_specs()
    router, pool1 = _make_router("cpu", max_bs=4, num_slots=12, specs=specs)
    initial_table = router._slot_block_tables
    assert initial_table is not None

    # Shared draft_attn_backend is attn_backend calls init_cuda_graph_state a
    # second time with incremental_slot_count omitted (0); keep existing tables.
    router.init_cuda_graph_state(4)
    assert router._slot_block_tables is initial_table

    # Rebind to a new pool: old slot tables must be dropped cleanly.
    old_tensors = [
        t for node in (router, *router.leaves.values()) for t in reachable_tensors(node)
    ]
    old = storages_of(*old_tensors)
    pool2 = _StubPool(specs, {FULL: 2, SWA: 1})
    router.set_cache_pool(pool2)
    assert router._slot_block_tables is None
    router.init_cuda_graph_state(
        4, incremental_slot_count=12, max_tokens_per_req=2, overlap_schedule_depth=1
    )

    fresh, _ = _make_router("cpu", max_bs=4, num_slots=12, specs=specs)
    assert binding_state(router) == binding_state(fresh)
    for node in (router, *router.leaves.values()):
        assert_no_alias(node, old)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_hybrid_backend_uses_slot_tables_for_paged_and_dense_for_state(device):
    """HybridLinearAttnBackend puts paged groups in slot_tables and keeps state dense."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    specs = (
        CacheGroupSpec(
            group_id=FULL,
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        ),
        CacheGroupSpec(
            group_id=STATE,
            attn_kind="state",
            rows_per_page=None,
            entry_stride_tokens=None,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        ),
    )
    contract = _contract_for(specs)
    paged_router, _ = _make_router(
        device, max_bs=4, num_slots=16, spec_num_tokens=1, specs=specs
    )

    class _StubStateBackend:
        cache_consumer_attn_kinds = frozenset({"state"})

        def __init__(self) -> None:
            self.seen_state_tables = []

        def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
            del max_bs, kwargs

        def refresh_decode_metadata(
            self, bs, actual_bs, req_pool_indices, seq_lens, *, block_tables, **kwargs
        ) -> None:
            del bs, actual_bs, req_pool_indices, seq_lens, kwargs
            self.seen_state_tables.append(block_tables[STATE].clone())

    state_backend = _StubStateBackend()
    hybrid = HybridLinearAttnBackend(paged_router, state_backend, full_attn_layers=[0])

    op = _SlotForwardOp(
        slots=[2, 7],
        windows={
            FULL: (np.array([[10, 11], [20, -1]], dtype=np.int32), 2),
            STATE: (np.array([[0, 5], [0, 9]], dtype=np.int32), 2),
        },
        spans={
            FULL: np.array([[0, 2], [0, 1]], dtype=np.int32),
            STATE: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    slot_tables = hybrid.prepare_incremental_decode_tables(op, [11, 12])
    assert set(slot_tables) == {FULL}
    meta = CacheBatchMetadata.from_forward_op(
        op,
        device=device,
        contract=contract,
        num_requests=2,
        validate_page_ids=False,
        host_tables=False,
        slot_tables=slot_tables,
    )
    bt = meta.tables(active_forward_op=op)
    assert set(bt) == {STATE}
    assert set(bt.slot_tables) == {FULL}

    # RuntimeStates.masked_state_tables must mask stopped state rows in place
    # while preserving slot_tables for CacheGroupRouter.
    states = RuntimeStates(
        req_pool_size=15,
        input_vocab_size=32,
        vocab_size=32,
        output_length=1,
        device=device,
    )
    states.stopped[7] = True
    req_slots = torch.tensor([2, 7, 0, 0], dtype=torch.int64, device=device)
    bt = states.masked_state_tables(bt, req_slots[:2], (STATE,))
    assert isinstance(bt, BatchBlockTables)
    assert set(bt.slot_tables) == {FULL}

    seq_lens = torch.tensor([12, 5, 1, 1], dtype=torch.int32, device=device)
    hybrid.refresh_decode_metadata(
        4,
        2,
        req_slots,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=bt,
        for_graph_replay=True,
    )
    assert state_backend.seen_state_tables[-1].cpu().tolist() == [[0, 5], [-1, -1]]
    assert paged_router.stacks.table(FULL, 4)[:, :4].cpu().tolist() == [
        [40, 41, 44, 45],
        [80, 81, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_router_warmup_prevents_serving_triton_compiles():
    """After warmup_decode_kernels, steady/delta/idle refreshes compile 0 kernels."""
    from tokenspeed_kernel.ops.metadata.decode_tables import (
        _decode_tables_kernel,
        _update_slot_block_tables_kernel,
    )

    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    if kernel_test_dir not in sys.path:
        sys.path.insert(0, kernel_test_dir)
    from utils import assert_no_triton_compile

    specs = _two_group_specs()
    contract = _contract_for(specs)
    router, _ = _make_router("cuda", max_bs=8, num_slots=32, specs=specs)
    router.warmup_decode_kernels()

    with assert_no_triton_compile(
        _decode_tables_kernel, _update_slot_block_tables_kernel
    ):
        for step, (slots, pages_a, pages_b, padded_bs) in enumerate(
            [
                ([3], [10, 11], [30, 31], 1),
                ([3], [10, 11], [30, 31], 4),
                ([3, 19], [10, 11, 12], [31, 32], 4),
                ([3, 19], [10, 11, 12, 13], [31, 32, 33], 8),
            ]
        ):
            bs = len(slots)
            w_full = np.full((bs, len(pages_a)), -1, dtype=np.int32)
            w_full[0] = pages_a
            if bs > 1:
                w_full[1, :2] = [20, 21]
            w_swa = np.full((bs, len(pages_b)), -1, dtype=np.int32)
            w_swa[0] = pages_b
            if bs > 1:
                w_swa[1, :2] = [40, 41]
            spans_full = np.array(
                [[0, len(pages_a)]] + ([[0, 2]] if bs > 1 else []), dtype=np.int32
            )
            spans_swa = np.array(
                [[step // 2, step // 2 + len(pages_b)]] + ([[0, 2]] if bs > 1 else []),
                dtype=np.int32,
            )
            op = _SlotForwardOp(
                slots=slots,
                windows={
                    FULL: (w_full, len(pages_a)),
                    SWA: (w_swa, step // 2 + len(pages_b)),
                },
                spans={FULL: spans_full, SWA: spans_swa},
            )
            adms = [100 + i for i in range(bs)]
            st = router.prepare_incremental_decode_tables(op, adms)
            meta = CacheBatchMetadata.from_forward_op(
                op,
                device="cuda",
                contract=contract,
                num_requests=bs,
                validate_page_ids=False,
                host_tables=False,
                slot_tables=st,
            )
            req_slots = torch.zeros((padded_bs,), dtype=torch.int64, device="cuda")
            req_slots[:bs] = torch.tensor(slots, dtype=torch.int64, device="cuda")
            seq_lens = torch.full((padded_bs,), 16, dtype=torch.int32, device="cuda")
            router.refresh_decode_metadata(
                padded_bs,
                bs,
                req_slots,
                seq_lens,
                forward_mode=ForwardMode.DECODE,
                block_tables=meta.tables(active_forward_op=op),
                for_graph_replay=True,
            )
        # Idle replay (actual_bs == 0) must also not recompile.
        router.refresh_decode_metadata(
            4,
            0,
            torch.zeros((4,), dtype=torch.int64, device="cuda"),
            torch.ones((4,), dtype=torch.int32, device="cuda"),
            forward_mode=ForwardMode.DECODE,
            block_tables={},
            for_graph_replay=True,
        )
