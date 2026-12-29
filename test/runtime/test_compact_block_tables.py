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

import gc
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

ts = pytest.importorskip("tokenspeed_engine.scheduler")
torch = pytest.importorskip("torch")


def _scheduler(*, mixed: bool = False):
    cfg = ts.SchedulerConfig()
    cfg.prefix_granularity = 2
    cfg.num_device_pages = 32
    cfg.num_host_pages = 0
    cfg.num_snapshot_pages = 1
    cfg.max_scheduled_tokens = 64
    cfg.max_batch_size = 8
    cfg.max_resident_requests = 8
    cfg.enable_l3_storage = False
    cfg.disable_l2_cache = True
    cfg.disable_prefix_cache = True
    cfg.enable_mixed_prefill_decode = mixed
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="full",
            block_granularity=2,
            total_pages=32,
            attn_kind=ts.AttnKind.Full,
        ),
        ts.CacheGroupConfig(
            group_id="swa",
            block_granularity=2,
            total_pages=32,
            attn_kind=ts.AttnKind.SlidingWindow,
            sliding_window_tokens=4,
        ),
        ts.CacheGroupConfig(
            group_id="state",
            block_granularity=0,
            total_pages=32,
            attn_kind=ts.AttnKind.State,
        ),
    ]
    return ts.Scheduler(cfg)


def _submit(scheduler, request_id: str, tokens: list[int]) -> None:
    spec = ts.RequestSpec()
    spec.request_id = request_id
    spec.tokens = tokens
    scheduler.submit_requests([spec])


def _advance(scheduler, request_id: str, tokens: list[int]) -> None:
    event = ts.ForwardEvent.ExtendResult()
    event.request_id = request_id
    event.tokens = tokens
    execution_event = ts.ExecutionEvent()
    execution_event.add_event(event)
    scheduler.advance(execution_event)


def _forward_op(plan):
    assert plan.forward
    return plan.forward[0]


def _decode_op(*, stop_token: int, include_prefill: bool = False):
    scheduler = _scheduler(mixed=True)
    _submit(scheduler, "decode", list(range(1, 9)))
    _forward_op(scheduler.next_execution_plan())
    for token in range(9, stop_token + 1):
        _advance(scheduler, "decode", [token])
        if include_prefill and token == stop_token:
            _submit(scheduler, "new-prefill", [17, 18, 19, 20])
        plan = scheduler.next_execution_plan()
    return _forward_op(plan)


def _assert_packed_matches_absolute(op, result):
    legacy = op.block_tables_arrays()
    assert list(result.tables) == list(legacy)
    assert list(result.tables_cpu) == list(legacy)
    for group_id, expected in legacy.items():
        assert result.tables[group_id].dtype == torch.int32
        assert result.tables[group_id].cpu().tolist() == expected.tolist()
        assert result.tables_cpu[group_id].tolist() == expected.tolist()


def _assert_windows_reconstruct_absolute(op):
    windows = op.block_table_windows()
    spans = op.block_table_spans()
    legacy = op.block_tables_arrays()
    for group_id, expected in legacy.items():
        window, logical_columns = windows[group_id]
        assert window.dtype == np.int32
        assert not window.flags.writeable
        assert logical_columns == expected.shape[1]
        row_spans = spans[group_id].reshape(-1, 2)
        reconstructed = np.full(expected.shape, -1, dtype=np.int32)
        width = window.shape[1]
        for row, (_, pages) in enumerate(row_spans):
            first = max(int(pages) - width, 0)
            reconstructed[row, :first] = 0
            reconstructed[row, first : first + width] = window[row]
        np.testing.assert_array_equal(reconstructed, expected)


def _window_op(window: np.ndarray, columns: int, spans: np.ndarray):
    return SimpleNamespace(
        block_table_windows=lambda: {"full": (window, columns)},
        block_table_spans=lambda: {"full": spans},
    )


def _multi_window_op(groups):
    return SimpleNamespace(
        block_table_windows=lambda: {
            group_id: (window, columns)
            for group_id, (window, columns, _) in groups.items()
        },
        block_table_spans=lambda: {
            group_id: spans for group_id, (_, _, spans) in groups.items()
        },
    )


def test_cpu_packing_expands_real_scheduler_windows_for_full_swa_and_state():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _decode_op(stop_token=16, include_prefill=True)
    _assert_windows_reconstruct_absolute(op)
    assert op.request_ids == ["new-prefill", "decode"]
    assert op.num_extends() == 1
    windows = op.block_table_windows()
    assert set(windows) == {"full", "swa", "state"}
    swa_window, swa_columns = windows["swa"]
    assert swa_window.shape == (2, 3)
    assert swa_columns == 8
    assert op.block_table_spans()["swa"].tolist() == [[0, 3], [6, 8]]

    result = packed_block_tables_from_forward_op(
        op, "cpu", host_tables=True, num_reqs=len(op.request_ids)
    )
    _assert_packed_matches_absolute(op, result)


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_device_packing_keeps_absolute_rows_and_host_mirror(device_type):
    if device_type == "npu":
        pytest.importorskip("torch_npu")
    if not getattr(torch, device_type).is_available():
        pytest.skip(f"{device_type} device unavailable")

    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _decode_op(stop_token=16, include_prefill=True)
    _assert_windows_reconstruct_absolute(op)
    assert op.request_ids == ["new-prefill", "decode"]
    assert op.num_extends() == 1
    swa_window, swa_columns = op.block_table_windows()["swa"]
    assert swa_window.shape == (2, 3)
    assert swa_columns == 8
    assert op.block_table_spans()["swa"].tolist() == [[0, 3], [6, 8]]
    result = packed_block_tables_from_forward_op(
        op, device_type, host_tables=True, num_reqs=len(op.request_ids)
    )
    _assert_packed_matches_absolute(op, result)


@pytest.mark.parametrize("host_tables", [True, False])
def test_npu_small_absolute_upload_and_host_mirror(monkeypatch, host_tables):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("npu device unavailable")

    from tokenspeed.runtime.engine import scheduler_utils

    def _forbid_compact_kernel(*_args, **_kwargs):
        raise AssertionError("NPU packing must not call _expand_packed_windows")

    monkeypatch.setattr(
        scheduler_utils, "_expand_packed_windows", _forbid_compact_kernel
    )

    op = _decode_op(stop_token=16, include_prefill=host_tables)
    legacy = op.block_tables_arrays()
    result = scheduler_utils.packed_block_tables_from_forward_op(
        op, "npu", host_tables=host_tables, num_reqs=len(op.request_ids)
    )
    assert list(result.tables) == list(legacy)
    non_empty_ptrs = {
        tensor.untyped_storage().data_ptr()
        for tensor in result.tables.values()
        if tensor.numel() > 0
    }
    assert len(non_empty_ptrs) == 1
    for group_id, expected in legacy.items():
        assert result.tables[group_id].dtype == torch.int32
        assert result.tables[group_id].cpu().tolist() == expected.tolist()
    if host_tables:
        assert list(result.tables_cpu) == list(legacy)
        for group_id, expected in legacy.items():
            assert result.tables_cpu[group_id].tolist() == expected.tolist()
    else:
        assert result.tables_cpu == {}


def test_decode_window_compacts_long_reclaimed_prefix():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _decode_op(stop_token=10)
    assert op.request_ids == ["decode"]
    assert op.num_extends() == 0
    window, columns = op.block_table_windows()["swa"]
    assert window.shape == (1, 2)
    assert columns == 5
    assert op.block_table_spans()["swa"].tolist() == [[3, 5]]
    legacy = op.block_tables_arrays()["swa"]
    expected = legacy.copy()
    assert not legacy.flags.writeable
    assert legacy.ctypes.data == op.block_tables_arrays()["swa"].ctypes.data
    result = packed_block_tables_from_forward_op(
        op, "cpu", host_tables=True, num_reqs=1
    )
    _assert_packed_matches_absolute(op, result)
    del op
    gc.collect()
    assert np.array_equal(legacy, expected)


def test_packed_views_keep_cpu_mirror_alive_after_plan_release():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    scheduler = _scheduler()
    _submit(scheduler, "prefill", [1, 2, 3, 4])
    plan = scheduler.next_execution_plan()
    op = _forward_op(plan)
    expected = {key: value.copy() for key, value in op.block_tables_arrays().items()}
    packed = packed_block_tables_from_forward_op(
        op, "cpu", host_tables=True, num_reqs=1
    )
    del plan, op
    gc.collect()
    for group_id, table in packed.tables_cpu.items():
        assert table.tolist() == expected[group_id].tolist()


def test_fully_reclaimed_nonzero_width_row_accepts_zero_width_window():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.empty((1, 0), dtype=np.int32),
        4,
        np.array([[4, 4]], dtype=np.int32),
    )
    result = packed_block_tables_from_forward_op(
        op,
        "cpu",
        host_tables=True,
        num_reqs=1,
        expected_group_ids=("full",),
    )
    assert result.tables["full"].tolist() == [[0, 0, 0, 0]]
    assert result.tables_cpu["full"].tolist() == [[0, 0, 0, 0]]


def test_page_bound_rejects_implicit_zero_in_fully_reclaimed_row():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.empty((1, 0), dtype=np.int32),
        4,
        np.array([[4, 4]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="outside -1..-1"):
        packed_block_tables_from_forward_op(
            op,
            "cpu",
            host_tables=True,
            num_reqs=1,
            expected_group_ids=("full",),
            max_page_id=-1,
        )


def test_strict_validation_rejects_negative_page_id():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.array([[-2]], dtype=np.int32),
        1,
        np.array([[0, 1]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="outside -1..8"):
        packed_block_tables_from_forward_op(
            op,
            "cpu",
            host_tables=True,
            num_reqs=1,
            expected_group_ids=("full",),
            max_page_id=8,
        )


def test_strict_validation_rejects_entries_outside_row_span():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.array([[3]], dtype=np.int32),
        1,
        np.array([[0, 0]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="outside its row spans"):
        packed_block_tables_from_forward_op(
            op,
            "cpu",
            host_tables=True,
            num_reqs=1,
            expected_group_ids=("full",),
            max_page_id=8,
        )


def test_invalid_logical_columns_are_rejected():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.array([[3, 4]], dtype=np.int32),
        1,
        np.array([[0, 1]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="invalid absolute columns"):
        packed_block_tables_from_forward_op(
            op,
            "cpu",
            host_tables=True,
            num_reqs=1,
            expected_group_ids=("full",),
        )


def test_logical_columns_must_fit_int32_before_allocation():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.empty((1, 0), dtype=np.int32),
        1 << 31,
        np.array([[0, 0]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match=r"2\*\*31"):
        packed_block_tables_from_forward_op(
            op,
            "cpu",
            host_tables=True,
            num_reqs=1,
            expected_group_ids=("full",),
        )


def test_total_table_elements_must_fit_int32_before_allocation():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    groups = {
        group_id: (
            np.empty((1, 0), dtype=np.int32),
            1 << 30,
            np.array([[0, 0]], dtype=np.int32),
        )
        for group_id in ("first", "second")
    }
    op = _multi_window_op(groups)
    with pytest.raises(ValueError, match=r"2\*\*31"):
        packed_block_tables_from_forward_op(
            op,
            "cpu",
            host_tables=True,
            num_reqs=1,
            expected_group_ids=("first", "second"),
        )


@pytest.mark.parametrize("rows", [1, 2])
def test_ragged_windows_rebuild_absolute_padding(rows):
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.array([[4, 5], [6, -1]], dtype=np.int32)[:rows],
        3,
        np.array([[1, 3], [0, 1]], dtype=np.int32)[:rows],
    )
    result = packed_block_tables_from_forward_op(
        op,
        "cpu",
        host_tables=True,
        num_reqs=rows,
        expected_group_ids=("full",),
        max_page_id=8,
    )
    expected = [[0, 4, 5], [6, -1, -1]][:rows]
    assert result.tables["full"].tolist() == expected
    assert result.tables_cpu["full"].tolist() == expected


def test_window_cannot_omit_a_live_slot():
    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    op = _window_op(
        np.array([[4, 5]], dtype=np.int32),
        3,
        np.array([[0, 3]], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="omits live entries"):
        packed_block_tables_from_forward_op(op, "cpu", host_tables=False)


def test_legacy_and_window_views_are_read_only_and_outlive_the_batch():
    op = _decode_op(stop_token=16, include_prefill=True)
    absolute = op.block_tables_arrays()["swa"]
    window, columns = op.block_table_windows()["swa"]
    assert window.shape[1] < columns == absolute.shape[1]
    absolute_before = absolute.copy()
    window_before = window.copy()
    for view in (absolute, window):
        assert not view.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            view[0, 0] = 0

    del op
    gc.collect()
    np.testing.assert_array_equal(absolute, absolute_before)
    np.testing.assert_array_equal(window, window_before)


def test_ascend_long_reclaimed_window_matches_absolute_table():
    pytest.importorskip("torch_npu")
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    if not current_platform().is_ascend_950:
        pytest.skip("requires Ascend 950")

    # The first row is near the context limit, the second just started.
    # Only the stored suffixes and the row descriptors need to cross the link.
    columns = 524305
    window = np.array([[103, 104, 105], [8, -1, -1]], dtype=np.int32)
    spans = np.array([[columns - 3, columns], [0, 1]], dtype=np.int32)
    op = _window_op(window, columns, spans)
    packed = packed_block_tables_from_forward_op(op, "npu", host_tables=False)
    (table,) = packed.tables.values()
    ref = torch.full((2, columns), -1, dtype=torch.int32)
    ref[0, :-3] = 0
    ref[0, -3:] = torch.tensor([103, 104, 105])
    ref[1, 0] = 8
    torch.testing.assert_close(table.cpu(), ref, atol=0, rtol=0)
    assert packed.tables_cpu == {}


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires an exclusively assigned NPU and the Ascend memory saver",
)
def test_compact_upload_drains_before_release_and_refills_after_resume():
    pytest.importorskip("torch_npu")
    from tokenspeed_kernel.platform import current_platform
    from torch_npu_memory_saver import NpuMemorySaver

    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )

    if not current_platform().is_ascend_950:
        pytest.skip("requires Ascend 950")
    saver = NpuMemorySaver()
    columns = 524305
    with saver.region("weights", enable_cpu_backup=True):
        device_table = torch.empty((1, columns), dtype=torch.int32, device="npu")
    ptr = device_table.data_ptr()
    for page in (17, 41):
        op = _window_op(
            np.array([[page]], dtype=np.int32),
            columns,
            np.array([[columns - 1, columns]], dtype=np.int32),
        )
        step = packed_block_tables_from_forward_op(op, "npu", host_tables=False)
        device_table.copy_(step.tables["full"])
        del step
        torch.npu.synchronize()
        gc.collect()
        torch.npu.empty_cache()
        try:
            saver.pause("weights")
            table_block = next(
                block
                for block in saver.stats()["blocks"]
                if 0 <= ptr - int(block["ptr"], 16) < block["aligned_bytes"]
            )
            assert table_block["tag"] == "weights"
            assert not table_block["mapped"] and not table_block["physical_live"]
            # Graph pools from other forwards can still be resident after
            # releasing weights. Check process-wide occupancy after full release.
            saver.pause()
            stats = saver.stats()
            assert stats["physical_bytes"] == 0
            managed = [
                (int(block["ptr"], 16), block["aligned_bytes"])
                for block in stats["blocks"]
            ]
            assert all(
                any(0 <= seg["address"] - start < size for start, size in managed)
                for seg in torch.npu.memory_snapshot()
            )
        finally:
            saver.resume()
        assert device_table.data_ptr() == ptr
        expected = torch.zeros((1, columns), dtype=torch.int32)
        expected[0, -1] = page
        torch.testing.assert_close(device_table.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_compact_group_ids_preserve_unexpanded_windows_and_validate(device_type):
    """Compact decode groups stay unexpanded in the shared upload."""
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("cuda device unavailable")

    from tokenspeed.runtime.engine.scheduler_utils import (
        packed_block_tables_from_forward_op,
    )
    from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
        CacheBatchMetadata,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
        CacheRuntimeContract,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        CacheGroupSpec,
    )

    op = _decode_op(stop_token=10)
    legacy = op.block_tables_arrays()
    result = packed_block_tables_from_forward_op(
        op,
        device_type,
        host_tables=False,
        num_reqs=1,
        compact_group_ids=frozenset({"swa"}),
    )
    assert set(result.tables) == {"full", "state"}
    assert set(result.compact_windows) == {"swa"}
    cw = result.compact_windows["swa"]
    assert cw.columns == legacy["swa"].shape[1]
    assert cw.first_cols.device.type == device_type
    assert cw.windows.device.type == device_type
    assert cw.first_cols.tolist() == [3]
    assert cw.windows.tolist() == legacy["swa"][:, 3:].tolist()
    for group_id, table in result.tables.items():
        assert table.device.type == device_type
        assert table.tolist() == legacy[group_id].tolist()
    # Non-compact and compact groups share one uploaded storage.
    ptrs = {
        t.untyped_storage().data_ptr()
        for t in (*result.tables.values(), cw.windows, cw.first_cols)
        if t.numel()
    }
    assert len(ptrs) == 1

    # Host tables and compact_group_ids are mutually exclusive; unknown fails.
    with pytest.raises(ValueError, match="host_tables"):
        packed_block_tables_from_forward_op(
            op, device_type, host_tables=True, compact_group_ids=frozenset({"swa"})
        )
    with pytest.raises(ValueError, match="unknown"):
        packed_block_tables_from_forward_op(
            op,
            device_type,
            host_tables=False,
            compact_group_ids=frozenset({"missing"}),
        )

    specs = (
        CacheGroupSpec(
            group_id="full",
            attn_kind="full_history",
            rows_per_page=2,
            entry_stride_tokens=1,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        ),
        CacheGroupSpec(
            group_id="swa",
            attn_kind="sliding_window",
            rows_per_page=2,
            entry_stride_tokens=1,
            sliding_window_tokens=4,
            shard_count=1,
            replayable=True,
        ),
        CacheGroupSpec(
            group_id="state",
            attn_kind="state",
            rows_per_page=None,
            entry_stride_tokens=None,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        ),
    )
    contract = CacheRuntimeContract(
        prefix_granularity=2,
        num_lcm_blocks=31,
        token_capacity=62,
        group_specs=specs,
        group_page_counts={"full": 32, "swa": 32, "state": 32},
        group_packing={"full": 1, "swa": 1, "state": 1},
    )
    metadata = CacheBatchMetadata.from_forward_op(
        op,
        device=device_type,
        contract=contract,
        num_requests=1,
        validate_page_ids=True,
        host_tables=False,
        compact_group_ids=frozenset({"swa"}),
    )
    tables = metadata.tables(active_forward_op=op)
    assert set(tables) == {"full", "state"}
    assert set(tables.compact_windows) == {"swa"}
    for group_id, table in tables.items():
        assert table.device.type == device_type
        assert table.tolist() == legacy[group_id].tolist()
    assert tables.compact_windows["swa"].first_cols.device.type == device_type
    assert tables.compact_windows["swa"].windows.device.type == device_type
    assert tables.compact_windows["swa"].first_cols.tolist() == [3]
    assert (
        tables.compact_windows["swa"].windows.tolist() == legacy["swa"][:, 3:].tolist()
    )
