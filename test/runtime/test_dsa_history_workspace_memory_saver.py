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

"""A KVP prefill over gathered histories keeps nothing in ordinary allocator
segments: its gathered-history workspace (at most ``DSA_KVP_HISTORY_TOKENS``
of history) and the LSE-free sparse prefill's buffers are reserved in the
attention-state region the engine builds the leaf in, its plan is built
there too, and a sparse call longer than the reservation grows the core's
counter in the kernel workspace region. So after forwards through the
row-sharded arm's sparse core, the second one growing that counter, a memory
release leaves no ordinary segment, and a resume restores the workspace and
the plan at their addresses."""

from __future__ import annotations

import gc
import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=20, suite="runtime-1gpu", exclusive_gpu="measures device-wide free memory"
)


def _ordinary_bytes() -> int:
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _k31_leaf():
    """A K3.1 DSA leaf at KVP8 over an FP8 cache: the fields its startup
    reservation and its row-sharded sparse core read."""
    from tokenspeed.runtime.layers.attention.backends.paged import dsa

    backend = object.__new__(dsa.DSABackend)
    backend.device = "cuda"
    backend.kernel_page_size = 64
    backend.kv_row_elements = 656
    backend.data_type = torch.float8_e4m3fn
    backend.q_data_type = torch.bfloat16
    backend.qk_nope_head_dim = 128
    backend.qk_rope_head_dim = 64
    backend.kv_lora_rank = 512
    backend.index_topk = 2048
    backend.index_n_heads = 64
    backend.index_head_dim = 128
    backend.index_k_format = "fp8_scaled"
    backend.indexer_logits_dtype = torch.float32
    backend.kpool_runtime = None
    backend.slot_order = "selection"
    backend.spec_num_tokens = 1
    # The row-sharded arm's core, pinned: SM100-SM103 default to the prims cores.
    backend.kernel_solution = "flashinfer_trtllm"
    backend.prefill_kernel_plan = None
    backend.decode_kernel_plan = None
    backend.kvp_group = tuple(range(8))
    backend.qcp_group = (0,)
    backend.num_local_heads = 12
    backend.num_attention_heads = 96
    backend._history_prefill = True
    backend._history_rows_sharded = True
    backend._selective_history = True
    return backend


def _check_history_workspace_release() -> None:
    from functools import partial
    from types import SimpleNamespace

    from tokenspeed_kernel.ops.attention.dsa import flashinfer as flashinfer_dsa
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.layers.attention.configs.dsa import (
        DSA_KVP_HISTORY_TOKENS,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    # As the model runner binds the kernel workspace region before building the leaf.
    register_workspace_region(partial(saver.named_region, "workspace"))
    backend = _k31_leaf()
    # As the engine builds the leaf, sizes the cache and plans a forward.
    with saver.named_region("attention_state"):
        backend._reserve_trtllm_sparse_buffers()
        nbytes = backend.preallocate_history_gather_workspace(1 << 20)
        plan_rows = backend._upload_history_plan(torch.arange(256, dtype=torch.int64))
    workspace = backend.history_gather_workspace()
    assert workspace.rows == DSA_KVP_HISTORY_TOKENS
    assert nbytes == workspace.nbytes
    pointers = (workspace.kv.data_ptr(), plan_rows.data_ptr())
    layer = SimpleNamespace(scaling=0.1, logit_cap=0.0)
    slots = 4096
    counters = flashinfer_dsa._dsa_sparse_counter_buffers
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device="cuda").manual_seed(3)
    # The second call's rows (128 core heads) outgrow the counter reserved at startup.
    for cycle, rows in enumerate((16, flashinfer_dsa._lse_chunk_tokens(128) + 64)):
        counter_bytes = counters[device].numel()
        # The row-sharded arm's sparse core: this rank's rows with every head
        # (96 gathered heads run as 128), LSE-free, against a gathered buffer.
        query = torch.randn(rows, 128, 576, device="cuda", generator=generator).to(
            torch.float8_e4m3fn
        )
        kv = torch.randn(slots, 576, device="cuda", generator=generator).to(
            torch.float8_e4m3fn
        )
        topk = torch.randint(
            0,
            slots,
            (rows, 2048),
            device="cuda",
            dtype=torch.int32,
            generator=generator,
        )
        lens = torch.full((rows,), 2048, device="cuda", dtype=torch.int32)
        out = backend._prefill_rows(layer, query, kv, topk, lens, None, slots)
        assert out.shape[0] == rows and bool(torch.isfinite(out.float()).all())
        assert (counters[device].numel() > counter_bytes) is (cycle == 1)
        del query, kv, topk, lens, out
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = _ordinary_bytes()
        assert ordinary == 0, ordinary
        saver.resume()
        assert (workspace.kv.data_ptr(), plan_rows.data_ptr()) == pointers
        assert torch.equal(plan_rows.cpu(), torch.arange(256, dtype=torch.int64))
        workspace.kv.view(torch.uint8).fill_(cycle + 1)
        torch.cuda.synchronize()
        print(f"cycle {cycle + 1}: ordinary={ordinary}, addresses kept", flush=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability() < (10, 0),
    reason="trtllm-gen's sparse MLA core needs SM100 or newer",
)
def test_the_row_sharded_history_prefill_survives_release() -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_dsa_history_workspace_memory_saver import _check_history_workspace_release; _check_history_workspace_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=120,
        )
