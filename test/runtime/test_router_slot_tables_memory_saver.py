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

"""CacheGroupRouter incremental slot block tables across memory release."""

from __future__ import annotations

import gc
import os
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


@torch.inference_mode()
def _check_router_slot_tables_release() -> None:
    """Verify CacheGroupRouter slot tables survive repeated pause/resume cycles."""
    from test.runtime.test_router_slot_tables import (
        FULL,
        SWA,
        _contract_for,
        _make_router,
        _SlotForwardOp,
        _two_group_specs,
    )

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
        CacheBatchMetadata,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    specs = _two_group_specs()
    contract = _contract_for(specs)
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("attention_state"):
        router, _ = _make_router(
            "cuda", max_bs=4, num_slots=16, spec_num_tokens=2, specs=specs
        )
        req_slots = torch.tensor([3, 11, 0, 0], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([20, 12, 1, 1], dtype=torch.int32, device="cuda")
    router.warmup_decode_kernels()

    def run_refresh(full_rows, full_spans, swa_rows, swa_spans, swa_cols):
        op = _SlotForwardOp(
            slots=[3, 11],
            windows={
                FULL: (np.asarray(full_rows, dtype=np.int32), len(full_rows[0])),
                SWA: (np.asarray(swa_rows, dtype=np.int32), swa_cols),
            },
            spans={
                FULL: np.asarray(full_spans, dtype=np.int32),
                SWA: np.asarray(swa_spans, dtype=np.int32),
            },
        )
        st = router.prepare_incremental_decode_tables(op, [101, 102])
        meta = CacheBatchMetadata.from_forward_op(
            op,
            device="cuda",
            contract=contract,
            num_requests=2,
            validate_page_ids=False,
            host_tables=False,
            slot_tables=st,
        )
        router.refresh_decode_metadata(
            4,
            2,
            req_slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=meta.tables(active_forward_op=op),
            for_graph_replay=True,
        )
        return (
            router.stacks.table(FULL, 4)[:, :8].cpu(),
            router.stacks.table(SWA, 4)[:, :8].cpu(),
            router._slot_block_tables,
        )

    full_a, swa_a, slot_tensor = run_refresh(
        [[10, 11, 12], [20, 21, -1]],
        [[0, 3], [0, 2]],
        [[30, 31, 32], [40, 41, -1]],
        [[0, 3], [0, 2]],
        3,
    )
    assert full_a[:2, :6].tolist() == [
        [40, 41, 44, 45, 48, 49],
        [80, 81, 84, 85, 0, 0],
    ]
    assert swa_a[:2, :6].tolist() == [
        [60, 61, 62, 63, 64, 65],
        [80, 81, 82, 83, 0, 0],
    ]

    for cycle in range(2):
        torch.cuda.synchronize()
        pointer = slot_tensor.data_ptr()
        snapshot = slot_tensor.contiguous().view(torch.uint8).cpu()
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
        assert slot_tensor.data_ptr() == pointer
        assert torch.equal(slot_tensor.contiguous().view(torch.uint8).cpu(), snapshot)

        # Run a 0-delta refresh first, then a page-crossing delta refresh.
        full_same, swa_same, _ = run_refresh(
            (
                [[10, 11, 12], [20, 21, -1]]
                if cycle == 0
                else [[10, 11, 12, 13], [20, 21, 22, -1]]
            ),
            [[0, 3], [0, 2]] if cycle == 0 else [[0, 4], [0, 3]],
            (
                [[30, 31, 32], [40, 41, -1]]
                if cycle == 0
                else [[31, 32, 33], [40, 41, 42]]
            ),
            [[0, 3], [0, 2]] if cycle == 0 else [[1, 4], [0, 3]],
            3 if cycle == 0 else 4,
        )
        if cycle == 0:
            assert torch.equal(full_same, full_a)
            assert torch.equal(swa_same, swa_a)

        new_full = 13 + cycle
        new_full_b = 22 + cycle
        new_swa = 33 + cycle
        new_swa_b = 42 + cycle
        full_b, swa_b, _ = run_refresh(
            [[10, 11, 12, new_full], [20, 21, new_full_b, -1]],
            [[0, 4], [0, 3]],
            [[31, 32, new_swa], [40, 41, new_swa_b]],
            [[1, 4], [0, 3]],
            4,
        )
        assert full_b[0, :8].tolist() == [
            40,
            41,
            44,
            45,
            48,
            49,
            new_full * 4,
            new_full * 4 + 1,
        ]
        assert full_b[1, :6].tolist() == [
            80,
            81,
            84,
            85,
            new_full_b * 4,
            new_full_b * 4 + 1,
        ]
        assert swa_b[0, :8].tolist() == [
            0,
            0,
            62,
            63,
            64,
            65,
            new_swa * 2,
            new_swa * 2 + 1,
        ]
        assert swa_b[1, :6].tolist() == [
            80,
            81,
            82,
            83,
            new_swa_b * 2,
            new_swa_b * 2 + 1,
        ]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_router_slot_tables_survive_release() -> None:
    """Verify CacheGroupRouter incremental slot block tables survive memory release."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    repo_root = Path(__file__).resolve().parents[2]
    with memory_saver.configure_subprocess():
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(repo_root / "python"),
                str(repo_root / "tokenspeed-kernel" / "python"),
                str(repo_root),
            ]
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_router_slot_tables_memory_saver import "
                "_check_router_slot_tables_release; _check_router_slot_tables_release()",
            ],
            cwd=repo_root,
            env=env,
            check=True,
            timeout=300,
        )
