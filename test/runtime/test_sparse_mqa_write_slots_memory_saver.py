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

"""Sparse MQA's resolved KVP write slots hold no ordinary bytes through sleep.

Each eager forward resolves its KVP-local write slots (and ownership masks)
once, onto the runner-facing attention backend's ``SparseTopKShare``; those
are ordinary allocations. This drives that resolution on real NemoChonk
``CacheGroupRouter``s with sparse MQA ``DSABackend`` leaves over a real cache
pool (the runner-facing backend owns the share), a target and a distinct
draft, over a two-rank ``CachePlacement`` (the slot math
is local, so one GPU suffices; real KV parallelism needs a second rank), then
releases through a real ``DeviceHandle`` and the real memory saver:
weights-only (``release_weights``/``resume_weights``), then KV
(``prepare_kv_release`` and a full pause/resume), over several cycles. While
paused no ordinary bytes remain; after each resume the persistent write
locations keep their addresses and contents and resolution is correct again.
"""

import gc
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch

register_cuda_ci(
    est_time=60,
    suite="runtime-1gpu",
    exclusive_gpu="checks allocator reclamation through CUDA VMM release",
)


def _ordinary_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


@torch.no_grad()  # not inference mode: inference tensors skip the slot cache
def _check_write_slots_release():
    from test.runtime.test_nemochonk_sparse_mqa import _build_gpu_harness

    import tokenspeed_kernel.workspace as workspace

    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.layers.attention.dcp.placement import (
        CachePlacement,
        resolve_cache_slots,
        resolve_write_slots,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    workspace.set_zeroed_state_region(partial(saver.named_region, "workspace"))
    workspace.register_workspace_region(partial(saver.named_region, "workspace"))

    def router(*, draft: bool):
        """The NemoChonk router over a real pool: the target's FP8 view, or
        the draft layer's BF16 view (an MTP draft's distinct backend)."""
        _, _, router, _ = _build_gpu_harness(
            num_heads=16,
            index_n_heads=4,
            fp8_kv_cache=not draft,
            spec_tokens=4,
            enable_memory_saver=True,
        )
        assert router.is_draft is draft
        return router

    placement = CachePlacement(
        block_granularity=64, virtual_block_count=32, group=(0, 1), rank=0
    )
    with saver.named_region("runtime_states"):
        target, draft = router(draft=False), router(draft=True)
        # The forward's virtual write slots live in persistent metadata. Each
        # span crosses a 64-slot block boundary, so rank 0 owns one side.
        target_loc = torch.arange(1000, 1032, dtype=torch.int64, device="cuda")
        draft_loc = torch.arange(1976, 1992, dtype=torch.int64, device="cuda")
    persistent = [
        (value, value.data_ptr(), value.cpu()) for value in (target_loc, draft_loc)
    ]

    executor = SimpleNamespace(
        device="cuda",
        config=SimpleNamespace(enforce_eager=False),
        device_module=torch.cuda,
        token_to_kv_pool=SimpleNamespace(
            arena=SimpleNamespace(synchronize=torch.cuda.synchronize),
            clear_kv_buffers=lambda **_: None,
        ),
        model_runner=SimpleNamespace(model=torch.nn.Identity()),
        draft_model_runner=None,
        attn_backend=target,
        draft_attn_backend=draft,
        complete_pending_drafting=lambda: None,
    )
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)

    def forward():
        """One eager forward's write-slot resolution in each backend; the
        second layer reuses the first layer's resolution."""
        for loc, share in (
            (target_loc, target.sparse_topk),
            (draft_loc, draft.sparse_topk),
        ):
            slots, owned = resolve_write_slots(loc, placement, share)
            again = resolve_write_slots(loc, placement, share)
            assert again[0] is slots and again[1] is owned
            expected = resolve_cache_slots(loc, placement)
            assert torch.equal(slots, expected[0])
            assert torch.equal(owned, expected[1])
            assert owned.any() and not owned.all()
        assert target.sparse_topk.write_slots and draft.sparse_topk.write_slots

    def check_released():
        """While paused: the shares are empty and no ordinary segment remains."""
        assert target.sparse_topk.write_slots == []
        assert draft.sparse_topk.write_slots == []
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        ordinary = _ordinary_bytes()
        assert ordinary == 0, ordinary

    def check_resumed():
        for value, address, data in persistent:
            assert value.data_ptr() == address
            assert torch.equal(value.cpu(), data)
        forward()

    for _cycle in range(3):
        forward()
        assert _ordinary_bytes() > 0
        handle.release_weights(saver)
        check_released()
        handle.resume_weights(saver)
        check_resumed()
        handle.prepare_kv_release()
        saver.pause()
        check_released()
        saver.resume()
        check_resumed()
    print("SPARSE_MQA_WRITE_SLOTS_RELEASE_OK cycles=3 ordinary_bytes=0")


def test_sparse_mqa_write_slots_release():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA VMM memory saver hooks")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_sparse_mqa_write_slots_memory_saver import "
                "_check_write_slots_release; _check_write_slots_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
