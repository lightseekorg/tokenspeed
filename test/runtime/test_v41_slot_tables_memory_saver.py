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

"""DeepSeek V4.1 incremental slot block tables across memory release."""

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import numpy as np
import pytest
import torch

register_cuda_ci(
    est_time=30, suite="runtime-1gpu", exclusive_gpu="measures device-wide free memory"
)


class _GpuSlotOp:
    """Minimal forward-op stand-in exposing scheduler block-table views."""

    def __init__(self, slots, windows, spans) -> None:
        self.request_pool_indices = slots
        self._windows = windows
        self._spans = spans

    def block_table_windows(self):
        return self._windows

    def block_table_spans(self):
        return self._spans


@torch.inference_mode()
def _check_v41_slot_tables_release() -> None:
    """Verify V4.1 incremental slot tables across repeated release cycles.

    Initializes ``DeepseekV41AttentionBackend`` decode buffers and slot tables
    inside ``attention_state``, populates persistent slot rows, and runs two
    memory-saver pause/resume cycles asserting zero ordinary allocator
    occupancy, preserved GPU pointers and contents, and exact incremental
    decode table refreshes post-resume.
    """
    from test.runtime.test_deepseek_v41_cache import R1, R2, SWA, TAIL, _backend

    from tokenspeed.runtime.engine.scheduler_utils import CompactWindowTable
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
        BatchBlockTables,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("attention_state"):
        backend = _backend("cuda", 4)
        backend.init_incremental_slot_tables(16)
        swa_win = torch.ones((2, 2), dtype=torch.int32, device="cuda")
        swa_fc = torch.zeros((2,), dtype=torch.int32, device="cuda")
        req_slots = torch.tensor([3, 9, 0, 0], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((4,), 64, dtype=torch.int32, device="cuda")
    backend.warmup_decode_kernels()

    def run_refresh(r1_rows, r1_pages, r2_rows, r2_pages):
        op = _GpuSlotOp(
            slots=[3, 9],
            windows={
                R1: (np.asarray(r1_rows, dtype=np.int32), len(r1_rows[0])),
                R2: (np.asarray(r2_rows, dtype=np.int32), len(r2_rows[0])),
            },
            spans={
                R1: np.array([[0, r1_pages[0]], [0, r1_pages[1]]], dtype=np.int32),
                R2: np.array([[0, r2_pages[0]], [0, r2_pages[1]]], dtype=np.int32),
            },
        )
        slot_tables = backend.prepare_incremental_decode_tables(op, [101, 102])
        compact = {
            SWA: CompactWindowTable(windows=swa_win, first_cols=swa_fc, columns=2),
            TAIL: CompactWindowTable(windows=swa_win, first_cols=swa_fc, columns=2),
        }
        spans = {gid: np.zeros((2, 2), dtype=np.int32) for gid in (R1, R2, SWA, TAIL)}
        bt = BatchBlockTables({}, spans, compact, slot_tables)
        backend.refresh_decode_metadata(
            4,
            2,
            req_slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=bt,
            num_extends=0,
            for_graph_replay=True,
        )
        meta = backend.query_metadata(ForwardMode.DECODE)
        return (
            meta.block_tables[R1][:, : len(r1_rows[0])].cpu(),
            meta.block_tables[R2][:, : len(r2_rows[0])].cpu(),
            (slot_tables[R1].slot_table, slot_tables[R2].slot_table),
        )

    r1_a, r2_a, slot_tensors = run_refresh(
        [[11, 12, 13], [21, 22, -1]], [3, 2], [[31, 32], [41, -1]], [2, 1]
    )
    assert r1_a[:2].tolist() == [[11, 12, 13], [21, 22, -1]]
    assert r2_a[:2].tolist() == [[31, 32], [41, -1]]

    for cycle in range(2):
        torch.cuda.synchronize()
        retained = [
            (tensor, tensor.data_ptr(), tensor.contiguous().view(torch.uint8).cpu())
            for tensor in slot_tensors
        ]
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume()
        for tensor, pointer, value in retained:
            assert tensor.data_ptr() == pointer
            assert torch.equal(tensor.contiguous().view(torch.uint8).cpu(), value)
        r1_b, r2_b, _ = run_refresh(
            [[11, 12, 13, 14 + cycle], [21, 22, 23 + cycle, -1]],
            [4, 3],
            [[31, 32, 33 + cycle], [41, 42 + cycle, -1]],
            [3, 2],
        )
        assert r1_b[:2].tolist() == [
            [11, 12, 13, 14 + cycle],
            [21, 22, 23 + cycle, -1],
        ]
        assert r2_b[:2].tolist() == [
            [31, 32, 33 + cycle],
            [41, 42 + cycle, -1],
        ]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_v41_slot_tables_survive_release() -> None:
    """Verify V4.1 incremental slot block tables survive memory release."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_v41_slot_tables_memory_saver import "
                "_check_v41_slot_tables_release; _check_v41_slot_tables_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
