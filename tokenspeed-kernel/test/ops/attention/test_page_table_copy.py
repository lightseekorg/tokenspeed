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

"""``copy_page_table`` must match a torch oracle: ``out[:live_rows,
:source_cols] == source[:live_rows]`` and every other entry of ``out`` is 0,
even when ``out`` starts out full of stale page IDs. ``source`` itself must
never change."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.mla._triton import page_table
from utils import assert_no_triton_compile

# A page ID that never legitimately appears (page IDs are non-negative), so a
# leftover sentinel in ``out`` is unmistakable.
_STALE = 0x5A5A5A5A


def _oracle(
    source: torch.Tensor, out_shape: tuple[int, int], live_rows: int
) -> torch.Tensor:
    out = torch.zeros(out_shape, dtype=torch.int32)
    out[:live_rows, : source.shape[1]] = source[:live_rows].cpu()
    return out


def _run_and_check(source: torch.Tensor, out: torch.Tensor, live_rows: int):
    source_before = source.clone()
    expected = _oracle(source, tuple(out.shape), live_rows).to(out.device)
    page_table.copy_page_table(source, out, live_rows)
    if out.is_cuda:
        torch.cuda.synchronize()
    assert torch.equal(out, expected)
    assert torch.equal(source, source_before)


@pytest.mark.parametrize(
    ("out_shape", "source_shape", "live_rows"),
    [
        ((64, 524288), (64, 66560), 64),
        ((64, 524288), (64, 66560), 8),
        ((64, 524288), (64, 66560), 1),
        ((64, 524288), (64, 66560), 0),
        ((4, 16), (4, 16), 4),  # source_cols == out_cols
        ((6, 16), (4, 16), 4),  # out has more rows than source
        ((1, 1), (1, 1), 1),
        ((1, 1), (1, 1), 0),
        ((3, 1025), (3, 1), 2),  # out spans more than one 1024 block
    ],
)
def test_cpu_oracle_parity(out_shape, source_shape, live_rows):
    torch.manual_seed(0)
    source = torch.randint(1, 1000, source_shape, dtype=torch.int32)
    out = torch.full(out_shape, _STALE, dtype=torch.int32)
    _run_and_check(source, out, live_rows)


def test_cpu_strided_source_view():
    torch.manual_seed(0)
    # A source whose row stride is larger than its column count (a view into
    # a wider buffer), still contiguous per-column (stride(1) == 1).
    backing = torch.randint(1, 1000, (4, 40), dtype=torch.int32)
    source = backing[:, :16]
    assert source.stride(0) == 40 and source.stride(1) == 1
    out = torch.full((4, 16), _STALE, dtype=torch.int32)
    _run_and_check(source, out, live_rows=3)


def _windowed_oracle(
    windows: torch.Tensor,
    first_cols: torch.Tensor,
    out_shape: tuple[int, int],
    live_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, out_cols = out_shape
    width = windows.shape[1]
    out = torch.zeros(out_shape, dtype=torch.int32)
    spans = torch.zeros((rows, 2), dtype=torch.int32)
    for row in range(live_rows):
        if width <= 0:
            continue
        start = min(max(int(first_cols[row].item()), 0), out_cols)
        end = min(start + width, out_cols)
        if end > start:
            out[row, start:end] = windows[row, : end - start].cpu()
            spans[row, 0] = start
            spans[row, 1] = end
    return out, spans


def _run_windowed_sequence(device: str) -> None:
    torch.manual_seed(7)
    max_rows, out_cols = 8, 512
    out = torch.zeros((max_rows, out_cols), dtype=torch.int32, device=device)
    prev_spans = torch.zeros((max_rows, 2), dtype=torch.int32, device=device)
    # Multi-step sequence covering: initial write, overlapping slide right,
    # disjoint far jump, wide window > BLOCK (128), shrinking batch & live_rows,
    # idle live_rows=0, zero-width window, and regrowing back to max_rows.
    steps = [
        (6, 5, 4, [0, 10, 100, 300, 508]),
        (6, 5, 4, [2, 11, 400, 150, 508]),
        (8, 7, 160, [0, 32, 64, 128, 200, 300, 352]),
        (4, 2, 3, [50, 490]),
        (4, 0, 3, []),
        (8, 6, 0, [10, 20, 30, 40, 50, 60]),
        (8, 8, 5, [0, 1, 200, 500, 127, 255, 383, 507]),
        (8, 0, 1, []),
    ]
    for bs, live_rows, width, starts in steps:
        src_rows = max(live_rows, 1)
        windows = torch.randint(
            1, 1000, (src_rows, width), dtype=torch.int32, device=device
        )
        if width > 0 and live_rows > 0:
            windows[0, -1] = -1  # Preserve invalid trailing sentinel verbatim.
        padded_starts = starts + [0] * (src_rows - len(starts))
        first_cols = torch.tensor(padded_starts, dtype=torch.int32, device=device)
        win_before = windows.clone()
        fc_before = first_cols.clone()

        expected_out, expected_spans = _windowed_oracle(
            windows, first_cols, (bs, out_cols), live_rows
        )
        page_table.update_windowed_page_table(
            windows, first_cols, out[:bs], prev_spans[:bs], live_rows
        )
        if device == "cuda":
            torch.cuda.synchronize()
        assert torch.equal(out[:bs], expected_out.to(device))
        assert torch.equal(prev_spans[:bs], expected_spans.to(device))
        assert torch.equal(windows, win_before)
        assert torch.equal(first_cols, fc_before)


def test_cpu_windowed_update_sequence():
    _run_windowed_sequence("cpu")


def _run_slot_scatter_and_gather_sequence(device: str) -> None:
    """Verify slot scatter and batch gather match a dense reference."""
    num_slots, max_cols, bs = 10, 64, 4
    slot_table = torch.zeros((num_slots, max_cols), dtype=torch.int32, device=device)
    out = torch.full((bs, max_cols), _STALE, dtype=torch.int32, device=device)

    # Step 1: initial multi-run scatter into non-contiguous slots.
    run_slots = torch.tensor([2, 7, 4], dtype=torch.int32, device=device)
    run_starts = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
    run_counts = torch.tensor([3, 5, 2], dtype=torch.int32, device=device)
    run_offsets = torch.tensor([0, 3, 8], dtype=torch.int32, device=device)
    values = torch.tensor(
        [10, 11, 12, 20, 21, 22, 23, 24, 30, 31], dtype=torch.int32, device=device
    )
    page_table.scatter_slot_block_table_runs(
        slot_table, run_slots, run_starts, run_counts, run_offsets, values
    )
    row_slots = torch.tensor([7, 2, 4, 0], dtype=torch.int32, device=device)
    row_pages = torch.tensor([5, 3, 2, 0], dtype=torch.int32, device=device)
    page_table.gather_slot_page_table(
        slot_table, row_slots, row_pages, out, live_rows=3, source_cols=6
    )
    if device == "cuda":
        torch.cuda.synchronize()
    expected = torch.zeros((bs, max_cols), dtype=torch.int32)
    expected[0, :6] = torch.tensor([20, 21, 22, 23, 24, -1], dtype=torch.int32)
    expected[1, :6] = torch.tensor([10, 11, 12, -1, -1, -1], dtype=torch.int32)
    expected[2, :6] = torch.tensor([30, 31, -1, -1, -1, -1], dtype=torch.int32)
    assert torch.equal(out.cpu(), expected)

    # Step 2: incremental CoW rewrite of last page + append on slot 2.
    upd_slots = torch.tensor([2], dtype=torch.int32, device=device)
    upd_starts = torch.tensor([2], dtype=torch.int32, device=device)
    upd_counts = torch.tensor([3], dtype=torch.int32, device=device)
    upd_offsets = torch.tensor([0], dtype=torch.int32, device=device)
    upd_vals = torch.tensor([112, 113, 114], dtype=torch.int32, device=device)
    page_table.scatter_slot_block_table_runs(
        slot_table, upd_slots, upd_starts, upd_counts, upd_offsets, upd_vals
    )
    row_pages_2 = torch.tensor([5, 5, 2, 0], dtype=torch.int32, device=device)
    page_table.gather_slot_page_table(
        slot_table, row_slots, row_pages_2, out, live_rows=2, source_cols=5
    )
    if device == "cuda":
        torch.cuda.synchronize()
    expected2 = torch.zeros((bs, max_cols), dtype=torch.int32)
    expected2[0, :5] = torch.tensor([20, 21, 22, 23, 24], dtype=torch.int32)
    expected2[1, :5] = torch.tensor([10, 11, 112, 113, 114], dtype=torch.int32)
    assert torch.equal(out.cpu(), expected2)


def test_cpu_slot_scatter_and_gather_parity():
    """CPU slot-table scatter and gather match dense reference semantics."""
    _run_slot_scatter_and_gather_sequence("cpu")


if not torch.cuda.is_available():
    pytest.skip("CUDA required for the remaining cases", allow_module_level=True)


@pytest.mark.parametrize(
    ("out_shape", "source_shape", "live_rows"),
    [
        ((64, 524288), (64, 66560), 64),
        ((64, 524288), (64, 66560), 8),
        ((64, 524288), (64, 66560), 1),
        ((64, 524288), (64, 66560), 0),
        ((4, 16), (4, 16), 4),
        ((6, 16), (4, 16), 4),
        ((1, 1), (1, 1), 1),
        ((1, 1), (1, 1), 0),
        ((3, 1025), (3, 1), 2),
    ],
)
def test_cuda_kernel_oracle_parity(out_shape, source_shape, live_rows):
    torch.manual_seed(0)
    source = torch.randint(1, 1000, source_shape, dtype=torch.int32, device="cuda")
    out = torch.full(out_shape, _STALE, dtype=torch.int32, device="cuda")
    _run_and_check(source, out, live_rows)


def test_cuda_strided_source_view():
    torch.manual_seed(0)
    backing = torch.randint(1, 1000, (4, 40), dtype=torch.int32, device="cuda")
    source = backing[:, :16]
    assert source.stride(0) == 40 and source.stride(1) == 1
    out = torch.full((4, 16), _STALE, dtype=torch.int32, device="cuda")
    _run_and_check(source, out, live_rows=3)


def test_cuda_small_shapes():
    for out_shape, source_shape, live_rows in [
        ((1, 1), (1, 1), 0),
        ((1, 1), (1, 1), 1),
        ((2, 3), (1, 3), 1),
        ((2, 3), (1, 3), 0),
    ]:
        torch.manual_seed(1)
        source = torch.randint(1, 1000, source_shape, dtype=torch.int32, device="cuda")
        out = torch.full(out_shape, _STALE, dtype=torch.int32, device="cuda")
        _run_and_check(source, out, live_rows)


def test_no_recompile_across_rows_live_rows_and_cols():
    # Warm up before asserting: the DSV4.1 BS64 shape first.
    source = torch.randint(1, 1000, (64, 66560), dtype=torch.int32, device="cuda")
    out = torch.full((64, 524288), _STALE, dtype=torch.int32, device="cuda")
    page_table.copy_page_table(source, out, 64)
    torch.cuda.synchronize()

    with assert_no_triton_compile(page_table._copy_page_table_kernel):
        for rows, cols, source_cols, live_rows in (
            (1, 1024, 1024, 1),
            (1, 1024, 1024, 0),
            (2, 2048, 1024, 1),
            (17, 4096, 2048, 9),
            (64, 524288, 66560, 64),
            (64, 524288, 66560, 0),
            (256, 1023, 511, 128),
            (256, 1025, 513, 128),
        ):
            source = torch.randint(
                1, 1000, (rows, source_cols), dtype=torch.int32, device="cuda"
            )
            out = torch.full((rows, cols), _STALE, dtype=torch.int32, device="cuda")
            page_table.copy_page_table(source, out, live_rows)
        torch.cuda.synchronize()


class TestValidation:
    def _valid_args(self, device="cuda"):
        source = torch.ones((2, 4), dtype=torch.int32, device=device)
        out = torch.zeros((2, 4), dtype=torch.int32, device=device)
        return source, out

    def test_wrong_dtype_raises(self):
        source, out = self._valid_args()
        with pytest.raises(ValueError, match="int32"):
            page_table.copy_page_table(source.long(), out, 1)
        with pytest.raises(ValueError, match="int32"):
            page_table.copy_page_table(source, out.long(), 1)

    def test_non_unit_column_stride_raises(self):
        source, out = self._valid_args()
        backing = torch.zeros((2, 8), dtype=torch.int32, device=source.device)
        strided = backing[:, ::2]
        with pytest.raises(ValueError, match="contiguous"):
            page_table.copy_page_table(strided, out, 1)
        with pytest.raises(ValueError, match="contiguous"):
            page_table.copy_page_table(source, backing[:, ::2], 1)

    def test_live_rows_exceeds_capacity_raises(self):
        source, out = self._valid_args()
        with pytest.raises(ValueError, match="capacity"):
            page_table.copy_page_table(source, out, 3)  # > min(source rows, out rows)
        with pytest.raises(ValueError, match="capacity"):
            page_table.copy_page_table(source, out, -1)

    def test_source_wider_than_out_raises(self):
        source = torch.ones((2, 8), dtype=torch.int32, device="cuda")
        out = torch.zeros((2, 4), dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="capacity"):
            page_table.copy_page_table(source, out, 2)


def test_cuda_windowed_update_sequence():
    _run_windowed_sequence("cuda")


def test_cuda_windowed_update_no_recompile_and_unaligned_views():
    """Windowed updater reuses one compiled kernel across shapes and offsets."""
    # Warm up on a typical V4.1 tail shape.
    out = torch.zeros((168, 524288), dtype=torch.int32, device="cuda")
    prev_spans = torch.zeros((168, 2), dtype=torch.int32, device="cuda")
    windows = torch.randint(1, 1000, (168, 4), dtype=torch.int32, device="cuda")
    first_cols = torch.full((168,), 375000, dtype=torch.int32, device="cuda")
    page_table.update_windowed_page_table(windows, first_cols, out, prev_spans, 168)
    torch.cuda.synchronize()

    # Backing buffer sliced at odd int32 offsets (4-byte aligned, not 16-byte)
    # to mirror views carved out of the shared scheduler upload tensor.
    upload = torch.randint(1, 1000, (200000,), dtype=torch.int32, device="cuda")
    with assert_no_triton_compile(page_table._update_windowed_page_table_kernel):
        for rows, cols, width, live_rows, offset in (
            (1, 16, 1, 1, 1),
            (1, 16, 0, 1, 3),
            (2, 1024, 4, 0, 5),
            (17, 4096, 129, 9, 7),
            (64, 524288, 4, 64, 1),
            (168, 524288, 6, 120, 3),
            (168, 524288, 2, 0, 1),
        ):
            win = upload[offset : offset + rows * width].view(rows, width)
            fc = torch.full(
                (rows,), max(cols - max(width, 1), 0), dtype=torch.int32, device="cuda"
            )
            fc_unaligned = torch.cat(
                (torch.zeros(1, dtype=torch.int32, device="cuda"), fc)
            )[1:]
            tbl = torch.zeros((rows, cols), dtype=torch.int32, device="cuda")
            spans = torch.zeros((rows, 2), dtype=torch.int32, device="cuda")
            page_table.update_windowed_page_table(
                win, fc_unaligned, tbl, spans, live_rows
            )
        torch.cuda.synchronize()


def test_cuda_windowed_update_int64_offset_above_int32():
    """Row offsets exceeding 2^31 int32 elements write and clear accurately."""
    # 4100 * 524288 = 2,149,580,800 > 2^31 int32 elements (~8.6 GB).
    rows, cols = 4100, 524288
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < rows * cols * 4 + (1 << 30):
        pytest.skip("Insufficient free GPU memory for >2^31 int32 element table")
    out = torch.zeros((rows, cols), dtype=torch.int32, device="cuda")
    prev_spans = torch.zeros((rows, 2), dtype=torch.int32, device="cuda")
    # Touch the far rows whose row * stride exceeds 2^31 int32 elements.
    windows = torch.zeros((rows, 4), dtype=torch.int32, device="cuda")
    windows[-1] = torch.tensor([11, 22, 33, 44], dtype=torch.int32, device="cuda")
    first_cols = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    first_cols[-1] = cols - 4

    page_table.update_windowed_page_table(windows, first_cols, out, prev_spans, rows)
    torch.cuda.synchronize()
    assert out[-1, cols - 4 :].tolist() == [11, 22, 33, 44]
    assert prev_spans[-1].tolist() == [cols - 4, cols]

    # Slide far row and verify the previous span is cleared via int64 offset.
    windows[-1] = torch.tensor([55, 66, 77, 88], dtype=torch.int32, device="cuda")
    first_cols[-1] = cols - 12
    page_table.update_windowed_page_table(windows, first_cols, out, prev_spans, rows)
    torch.cuda.synchronize()
    assert out[-1, cols - 12 : cols - 8].tolist() == [55, 66, 77, 88]
    assert out[-1, cols - 4 :].tolist() == [0, 0, 0, 0]
    assert prev_spans[-1].tolist() == [cols - 12, cols - 8]


class TestWindowedValidation:
    def _valid_args(self, device="cuda"):
        windows = torch.ones((2, 4), dtype=torch.int32, device=device)
        first_cols = torch.zeros((2,), dtype=torch.int32, device=device)
        out = torch.zeros((2, 8), dtype=torch.int32, device=device)
        prev_spans = torch.zeros((2, 2), dtype=torch.int32, device=device)
        return windows, first_cols, out, prev_spans

    def test_wrong_dtype_raises(self):
        """Non-int32 windowed update inputs raise ValueError."""
        windows, first_cols, out, prev_spans = self._valid_args()
        with pytest.raises(ValueError, match="int32"):
            page_table.update_windowed_page_table(
                windows.long(), first_cols, out, prev_spans, 1
            )
        with pytest.raises(ValueError, match="int32"):
            page_table.update_windowed_page_table(
                windows, first_cols.long(), out, prev_spans, 1
            )
        with pytest.raises(ValueError, match="int32"):
            page_table.update_windowed_page_table(
                windows, first_cols, out.long(), prev_spans, 1
            )
        with pytest.raises(ValueError, match="int32"):
            page_table.update_windowed_page_table(
                windows, first_cols, out, prev_spans.long(), 1
            )

    def test_non_unit_stride_and_bad_spans_raise(self):
        """Non-contiguous columns and mismatched prev_spans shapes raise."""
        windows, first_cols, out, prev_spans = self._valid_args()
        backing = torch.zeros((2, 8), dtype=torch.int32, device=out.device)
        with pytest.raises(ValueError, match="contiguous"):
            page_table.update_windowed_page_table(
                backing[:, ::2], first_cols, out, prev_spans, 1
            )
        with pytest.raises(ValueError, match="contiguous"):
            page_table.update_windowed_page_table(
                windows, first_cols, backing[:, ::2], prev_spans, 1
            )
        with pytest.raises(ValueError, match="prev_spans"):
            page_table.update_windowed_page_table(
                windows,
                first_cols,
                out,
                torch.zeros((3, 2), dtype=torch.int32, device=out.device),
                1,
            )

    def test_capacity_bounds_raise(self):
        windows, first_cols, out, prev_spans = self._valid_args()
        with pytest.raises(ValueError, match="capacity"):
            page_table.update_windowed_page_table(
                windows, first_cols, out, prev_spans, 3
            )
        with pytest.raises(ValueError, match="capacity"):
            page_table.update_windowed_page_table(
                windows, first_cols, out, prev_spans, -1
            )
        wide = torch.ones((2, 10), dtype=torch.int32, device=out.device)
        with pytest.raises(ValueError, match="capacity"):
            page_table.update_windowed_page_table(wide, first_cols, out, prev_spans, 2)


def test_cuda_slot_scatter_and_gather_parity():
    """CUDA slot-table scatter and gather match dense reference semantics."""
    _run_slot_scatter_and_gather_sequence("cuda")


def test_cuda_slot_scatter_and_gather_no_recompile_and_unaligned_views():
    """Slot scatter and gather reuse one binary across shapes and offsets."""
    slot_table = torch.zeros((16, 4096), dtype=torch.int32, device="cuda")
    out = torch.zeros((8, 4096), dtype=torch.int32, device="cuda")
    idx = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    starts = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    counts = torch.tensor([2, 3], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    vals = torch.tensor([5, 6, 7, 8, 9], dtype=torch.int32, device="cuda")
    page_table.scatter_slot_block_table_runs(
        slot_table, idx, starts, counts, offsets, vals
    )
    page_table.gather_slot_page_table(slot_table, idx, counts, out, 2, 4)
    torch.cuda.synchronize()

    upload = torch.randint(1, 1000, (4096,), dtype=torch.int32, device="cuda")
    with assert_no_triton_compile(
        page_table._scatter_slot_block_table_runs_kernel,
        page_table._gather_slot_page_table_kernel,
    ):
        for num_runs, live_rows, out_rows, out_cols, src_cols, off in (
            (1, 1, 2, 32, 8, 1),
            (3, 3, 4, 513, 17, 3),
            (5, 0, 8, 2048, 64, 5),
            (7, 7, 8, 4096, 300, 7),
        ):
            r_slots = torch.arange(num_runs, dtype=torch.int32, device="cuda")
            r_starts = torch.zeros((num_runs,), dtype=torch.int32, device="cuda")
            r_counts = torch.full((num_runs,), 4, dtype=torch.int32, device="cuda")
            r_offsets = torch.arange(num_runs, dtype=torch.int32, device="cuda") * 4
            vals_view = upload[off : off + num_runs * 4]
            page_table.scatter_slot_block_table_runs(
                slot_table[:, :out_cols],
                r_slots,
                r_starts,
                r_counts,
                r_offsets,
                vals_view,
            )
            row_slots = torch.arange(out_rows, dtype=torch.int32, device="cuda")
            row_pages = torch.full((out_rows,), 4, dtype=torch.int32, device="cuda")
            dst = torch.zeros((out_rows, out_cols), dtype=torch.int32, device="cuda")
            page_table.gather_slot_page_table(
                slot_table[:, :out_cols],
                row_slots,
                row_pages,
                dst,
                live_rows,
                src_cols,
            )
        torch.cuda.synchronize()


def test_cuda_slot_scatter_and_gather_int64_offset_above_int32():
    """Slot offsets exceeding 2^31 int32 elements scatter and gather cleanly."""
    # 132000 * 16384 = 2,162,688,000 > 2^31 int32 elements (~8.65 GB).
    num_slots, cols = 132000, 16384
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < num_slots * cols * 4 + (1 << 30):
        pytest.skip("Insufficient free GPU memory for >2^31 int32 slot table")
    slot_table = torch.zeros((num_slots, cols), dtype=torch.int32, device="cuda")
    far_slot = num_slots - 1
    assert far_slot * cols >= (1 << 31)
    run_slots = torch.tensor([far_slot], dtype=torch.int32, device="cuda")
    run_starts = torch.tensor([cols - 4], dtype=torch.int32, device="cuda")
    run_counts = torch.tensor([4], dtype=torch.int32, device="cuda")
    run_offsets = torch.tensor([0], dtype=torch.int32, device="cuda")
    vals = torch.tensor([101, 102, 103, 104], dtype=torch.int32, device="cuda")
    page_table.scatter_slot_block_table_runs(
        slot_table, run_slots, run_starts, run_counts, run_offsets, vals
    )
    out = torch.zeros((2, cols), dtype=torch.int32, device="cuda")
    row_slots = torch.tensor([far_slot, 0], dtype=torch.int32, device="cuda")
    row_pages = torch.tensor([cols, 0], dtype=torch.int32, device="cuda")
    page_table.gather_slot_page_table(slot_table, row_slots, row_pages, out, 1, cols)
    torch.cuda.synchronize()
    assert out[0, cols - 4 :].tolist() == [101, 102, 103, 104]
    assert not out[1].any()


class TestSlotTableValidation:
    """Validation guards for slot-table scatter and gather launchers."""

    def test_scatter_validation_raises(self):
        """Wrong dtype or non-contiguous slot table or vectors raise."""
        slot_table = torch.zeros((4, 8), dtype=torch.int32, device="cuda")
        one = torch.zeros((1,), dtype=torch.int32, device="cuda")
        two = torch.zeros((2,), dtype=torch.int32, device="cuda")
        strided = torch.zeros((4,), dtype=torch.int32, device="cuda")[::2]
        with pytest.raises(ValueError, match="int32"):
            page_table.scatter_slot_block_table_runs(
                slot_table.long(), one, one, one, one, one
            )
        with pytest.raises(ValueError, match="contiguous"):
            page_table.scatter_slot_block_table_runs(
                slot_table[:, ::2], one, one, one, one, one
            )
        with pytest.raises(ValueError, match="contiguous"):
            page_table.scatter_slot_block_table_runs(
                slot_table, strided, two, two, two, two
            )
        with pytest.raises(ValueError, match="contiguous"):
            page_table.scatter_slot_block_table_runs(
                slot_table, two, two, two, two, strided
            )
        with pytest.raises(ValueError, match="disagree"):
            page_table.scatter_slot_block_table_runs(
                slot_table,
                one,
                torch.zeros((2,), dtype=torch.int32, device="cuda"),
                one,
                one,
                one,
            )

    def test_gather_validation_raises(self):
        """Wrong dtype, stride, or out-of-bounds gather raises ValueError."""
        slot_table = torch.zeros((4, 8), dtype=torch.int32, device="cuda")
        out = torch.zeros((2, 8), dtype=torch.int32, device="cuda")
        slots = torch.zeros((2,), dtype=torch.int32, device="cuda")
        pages = torch.ones((2,), dtype=torch.int32, device="cuda")
        strided = torch.zeros((4,), dtype=torch.int32, device="cuda")[::2]
        with pytest.raises(ValueError, match="int32"):
            page_table.gather_slot_page_table(
                slot_table, slots.long(), pages, out, 1, 4
            )
        with pytest.raises(ValueError, match="contiguous"):
            page_table.gather_slot_page_table(
                slot_table[:, ::2], slots, pages, out, 1, 4
            )
        with pytest.raises(ValueError, match="contiguous"):
            page_table.gather_slot_page_table(slot_table, strided, pages, out, 1, 4)
        with pytest.raises(ValueError, match="contiguous"):
            page_table.gather_slot_page_table(slot_table, slots, strided, out, 1, 4)
        with pytest.raises(ValueError, match="capacity"):
            page_table.gather_slot_page_table(slot_table, slots, pages, out, 3, 4)
        with pytest.raises(ValueError, match="capacity"):
            page_table.gather_slot_page_table(slot_table, slots, pages, out, 1, 9)
