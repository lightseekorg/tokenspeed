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

"""Tests for Qwen4-Exp slot-indexed tables, in-graph decode refresh, and verify commit."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=90, suite="runtime-1gpu")

from test.runtime.test_qsa_backend import (  # noqa: E402
    _qsa_config,
    _qsa_pool,
    _root_with_indexer,
)
from test.runtime.test_qwen4_exp_ple_backend import (
    _expected_verify_window,
)
from test.runtime.test_qwen4_exp_ple_backend import (  # noqa: E402
    _make_backend as _make_ple_backend,
)
from test.runtime.test_state_in_graph_decode import (  # noqa: E402
    STATE_G0,
    _make_mamba_backend,
)

from tokenspeed_kernel.ops.attention.qsa.triton import (  # noqa: E402
    _qwen4_exp_qsa_commit_verify_layers_kernel,
)
from tokenspeed_kernel.ops.metadata.decode_tables import (  # noqa: E402
    _decode_tables_kernel,
    _update_slot_block_tables_kernel,
)
from tokenspeed_kernel.ops.metadata.state_decode import (  # noqa: E402
    _prepare_state_verify_commit_kernel,
    _refresh_state_decode_metadata_kernel,
    _update_slot_state_tables_kernel,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (  # noqa: E402
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (  # noqa: E402
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (  # noqa: E402
    Qwen4ExpBackend,
    _Qwen4ExpGraphStateCommit,
)
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (  # noqa: E402
    QWEN4_EXP_PLE_CACHE_GROUP,
    QWEN4_EXP_QSA_CACHE_GROUP,
    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
    qsa_raw_key_field,
    qsa_rope_position_field,
    qwen4_exp_ple_context_field,
    qwen4_exp_ple_conv_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    FULL_ATTENTION,
)
from tokenspeed.runtime.utils import env as envs  # noqa: E402
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (  # noqa: E402
    TorchMemorySaverAdapter,
)

_KERNEL_TEST_DIR = str(
    Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test"
)
if _KERNEL_TEST_DIR not in sys.path:
    sys.path.insert(0, _KERNEL_TEST_DIR)


class _SlotForwardOp:
    """Minimal forward-op stand-in exposing scheduler block-table views."""

    def __init__(self, slots, windows, spans) -> None:
        self.request_pool_indices = slots
        self._windows = windows
        self._spans = spans

    def block_table_windows(self):
        return self._windows

    def block_table_spans(self):
        return self._spans


# ----------------------------------------------------------------------
# Qwen4ExpPLEBackend: slot tables, in-graph refresh, EOS, stop, commit
# ----------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ple_slot_tables_zero_delta_fast_path_and_debug_fallback(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    backend = _make_ple_backend(1, False, device)
    backend.init_cuda_graph_state(4, incremental_slot_count=16)

    op1 = _SlotForwardOp(
        slots=[3, 11],
        windows={
            QWEN4_EXP_PLE_CACHE_GROUP: (
                np.array([[10, 11], [0, 12]], dtype=np.int32),
                2,
            )
        },
        spans={
            QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    st1 = backend.prepare_incremental_decode_tables(op1, [101, 102])
    assert isinstance(st1, MappingProxyType)
    assert set(st1) == {QWEN4_EXP_PLE_CACHE_GROUP}
    assert backend._slot_state_tables[0, 3].cpu().tolist() == [10, 11]
    assert backend._slot_state_tables[0, 11].cpu().tolist() == [0, 12]

    # Steady-state zero-delta fast path: returns exact cached MappingProxyType,
    # zero scatter kernel launches and zero H2D .to() calls.
    with (
        patch(
            "tokenspeed.runtime.layers.attention.backends.slot_tables.update_slot_state_tables",
            side_effect=AssertionError("unexpected PLE scatter launch"),
        ),
        patch.object(
            torch.Tensor,
            "to",
            side_effect=AssertionError("unexpected PLE H2D copy"),
        ),
    ):
        st_same = backend.prepare_incremental_decode_tables(op1, [101, 102])
    assert st_same is st1

    # Slot-table fallback via refresh_decode_metadata matches dense exactly.
    req = torch.tensor([3, 11, 0, 0], dtype=torch.int64, device=device)
    # seq_lens[0] == 1 triggers EOS (input_blocks[0] == 0); seq_lens[1] == 5 reads s1 == 12.
    seq_lens = torch.tensor([1, 5, 1, 1], dtype=torch.int32, device=device)
    dense_rows = torch.tensor([[10, 11], [0, 12]], dtype=torch.int32, device=device)

    backend.refresh_decode_metadata(
        4,
        2,
        req,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables={QWEN4_EXP_PLE_CACHE_GROUP: dense_rows},
    )
    dense_in = backend.forward_metadata.input_blocks.clone()
    dense_out = backend.forward_metadata.output_blocks.clone()
    assert dense_in.cpu().tolist() == [0, 12, -1, -1]
    assert dense_out.cpu().tolist() == [11, 12, -1, -1]

    backend.refresh_decode_metadata(
        4,
        2,
        req,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=BatchBlockTables({}, {}, slot_tables=st1),
    )
    torch.testing.assert_close(
        backend.forward_metadata.input_blocks, dense_in, atol=0, rtol=0
    )
    torch.testing.assert_close(
        backend.forward_metadata.output_blocks, dense_out, atol=0, rtol=0
    )

    # cache_debug_enabled disables incremental slot tables and in-graph refresh.
    monkeypatch.setattr(
        "tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp_ple.cache_debug_enabled",
        lambda: True,
    )
    assert backend.prepare_incremental_decode_tables(op1, [101, 102]) == {}
    assert backend.supports_in_graph_decode_refresh() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [1, 4])
def test_ple_in_graph_refresh_parity_eos_stop_and_no_recompile(width: int) -> None:
    from utils import assert_no_triton_compile

    backend = _make_ple_backend(width, False, "cuda")
    backend.init_cuda_graph_state(4, incremental_slot_count=16)
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")
    backend.bind_request_stop_flags(stopped)
    assert backend.supports_in_graph_decode_refresh() is True
    backend.warmup_decode_kernels()

    op = _SlotForwardOp(
        slots=[2, 5, 9, 14],
        windows={
            QWEN4_EXP_PLE_CACHE_GROUP: (
                np.array([[1, 2], [0, 5], [7, 8], [10, 11]], dtype=np.int32),
                2,
            )
        },
        spans={
            QWEN4_EXP_PLE_CACHE_GROUP: np.array(
                [[0, 2], [0, 2], [0, 2], [0, 2]], dtype=np.int32
            )
        },
    )
    backend.prepare_incremental_decode_tables(op, [1, 2, 3, 4])

    req_slots = torch.tensor([2, 5, 9, 14], dtype=torch.int64, device="cuda")
    # Row 0 has seq_len == 1 -> plain decode yields input=0 (EOS), spec verify yields input=1 (s0).
    seq_lens = torch.tensor([1, 6, 8, 9], dtype=torch.int32, device="cuda")
    actual_bs_dev = torch.tensor([0], dtype=torch.int32, device="cuda")
    stopped[9] = True

    with assert_no_triton_compile(
        _refresh_state_decode_metadata_kernel, _update_slot_state_tables_kernel
    ):
        for actual_bs in (0, 1, 3, 4):
            actual_bs_dev.fill_(actual_bs)
            backend.refresh_decode_metadata_in_graph(
                padded_bs=4,
                actual_bs_dev=actual_bs_dev,
                req_pool_indices=req_slots,
                seq_lens=seq_lens,
                stopped=stopped,
            )
            got_in = backend.forward_metadata.input_blocks.cpu().tolist()
            got_out = backend.forward_metadata.output_blocks.cpu().tolist()
            got_verify_out = (
                backend._ple_verify_output_blocks.cpu().tolist()
                if width > 1
                else got_out
            )
            expected_in = []
            expected_out = []
            rows = [(1, 2), (0, 5), (7, 8), (10, 11)]
            slens = [1, 6, 8, 9]
            for r in range(4):
                if r >= actual_bs or r == 2:  # slot 9 is stopped
                    expected_in.append(-1)
                    expected_out.append(-1)
                else:
                    s0, s1 = rows[r]
                    if width == 1 and slens[r] <= 1:
                        expected_in.append(0)
                    else:
                        expected_in.append(s0 if s0 > 0 else s1)
                    expected_out.append(s1)
            assert got_in == expected_in
            if width == 1:
                assert got_out == expected_out
            else:
                assert got_out == [-1] * 4
                assert got_verify_out == expected_out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dense", [False, True])
def test_ple_in_graph_verify_commit_parity_zero_alloc_and_rebind(dense: bool) -> None:
    from utils import assert_no_triton_compile

    backend = _make_ple_backend(3, False, "cuda")
    backend.init_cuda_graph_state(4, incremental_slot_count=16)
    backend.warmup_decode_kernels()
    commit = backend.prepare_graph_state_commit(4)
    assert commit is not None

    op = _SlotForwardOp(
        slots=[2, 5],
        windows={
            QWEN4_EXP_PLE_CACHE_GROUP: (
                np.array([[1, 2], [4, 5]], dtype=np.int32),
                2,
            )
        },
        spans={
            QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    backend.prepare_incremental_decode_tables(op, [10, 11])
    req_slots = torch.tensor([2, 5, 0, 0], dtype=torch.int64, device="cuda")
    seq_lens = torch.tensor([6, 7, 1, 1], dtype=torch.int32, device="cuda")
    actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
    accepted = torch.tensor([2, 0, 3, 0], dtype=torch.int32, device="cuda")

    ctx_field = backend.cache_pool.arena.field(qwen4_exp_ple_context_field(0))
    conv0 = backend.cache_pool.arena.field(qwen4_exp_ple_conv_field(0))
    conv2 = backend.cache_pool.arena.field(qwen4_exp_ple_conv_field(2))
    ctx_field.fill_(-7)
    conv0.fill_(-3)
    conv2.fill_(-5)

    # Populate verify scratch for all 4 rows; only live rows with accepted > 0 may write.
    scratch_ctx = backend._ple_verify_scratch[qwen4_exp_ple_context_field(0)]
    scratch_conv0 = backend._ple_verify_scratch[qwen4_exp_ple_conv_field(0)]
    scratch_conv2 = backend._ple_verify_scratch[qwen4_exp_ple_conv_field(2)]
    scratch_ctx.copy_(
        torch.arange(scratch_ctx.numel(), dtype=torch.int64, device="cuda").reshape_as(
            scratch_ctx
        )
        + 100
    )
    scratch_conv0.copy_(
        (
            torch.arange(
                scratch_conv0.numel(), dtype=torch.float32, device="cuda"
            ).reshape_as(scratch_conv0)
            + 1
        ).to(torch.bfloat16)
    )
    scratch_conv2.copy_(
        (
            torch.arange(
                scratch_conv2.numel(), dtype=torch.float32, device="cuda"
            ).reshape_as(scratch_conv2)
            + 50
        ).to(torch.bfloat16)
    )

    # With page validation, refresh happens on the host before replay.
    def refresh_dense(rows):
        backend.refresh_decode_metadata(
            4,
            len(rows),
            req_slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables={
                QWEN4_EXP_PLE_CACHE_GROUP: torch.tensor(
                    rows, dtype=torch.int32, device="cuda"
                )
            },
        )

    if dense:
        refresh_dense([[1, 3], [4, 5], [6, 7], [8, 9]])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with assert_no_triton_compile(
        _refresh_state_decode_metadata_kernel, _prepare_state_verify_commit_kernel
    ):
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                if not dense:
                    backend.refresh_decode_metadata_in_graph(
                        padded_bs=4,
                        actual_bs_dev=actual_bs_dev,
                        req_pool_indices=req_slots,
                        seq_lens=seq_lens,
                    )
                with commit.during_draft(accepted):
                    pass
    torch.cuda.current_stream().wait_stream(stream)

    # Reset destination pages and replay with zero allocations.
    ctx_field.fill_(-7)
    conv0.fill_(-3)
    conv2.fill_(-5)
    if dense:
        refresh_dense([[1, 2], [4, 5]])
    commit.prepare_replay()
    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before

    # Row 0 (live, dest page 2, accepted=2 -> scratch row 0*4 + 2 = 2) committed!
    torch.testing.assert_close(ctx_field[2], scratch_ctx[2], atol=0, rtol=0)
    torch.testing.assert_close(
        conv0[2], _expected_verify_window(scratch_conv0, 2, 3), atol=0, rtol=0
    )
    torch.testing.assert_close(
        conv2[2], _expected_verify_window(scratch_conv2, 2, 3), atol=0, rtol=0
    )
    # Row 1 (live, dest page 5, accepted=0 -> masked) untouched!
    assert (ctx_field[5] == -7).all()
    assert (conv0[5] == -3).all()
    assert (conv2[5] == -5).all()
    # Non-live pages untouched!
    for page in (0, 1, 3, 4, 6, 7, 9):
        assert (ctx_field[page] == -7).all()

    # Rebinding cache pool invalidates the captured commit handle.
    replacement = _make_ple_backend(3, False, "cuda").cache_pool
    backend.set_cache_pool(replacement)
    assert backend._slot_state_tables is None
    with pytest.raises(RuntimeError, match="stale"):
        commit.prepare_replay()
    graph.reset()


# ----------------------------------------------------------------------
# QSAIndexerBackend: slot tables, sliding-window clear, dual-graph, commit
# ----------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_qsa_slot_tables_sliding_window_fast_path_and_dual_graph_counts(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    pool = _qsa_pool(device=device, layer_offset=0, num_lcm_blocks=8)
    config = _qsa_config(max_bs=4, is_draft=False, device=device)
    root, indexer = _root_with_indexer(config, pool)
    root.init_cuda_graph_state(4, incremental_slot_count=16)

    op1 = _SlotForwardOp(
        slots=[3, 7],
        windows={
            QWEN4_EXP_QSA_CACHE_GROUP: (
                np.array([[10, 11, 12], [20, 21, 0]], dtype=np.int32),
                3,
            ),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (
                np.array([[30, 31, 32], [40, 41, 42]], dtype=np.int32),
                3,
            ),
        },
        spans={
            QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 3], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array(
                [[0, 3], [0, 3]], dtype=np.int32
            ),
        },
    )
    st1 = indexer.prepare_incremental_decode_tables(op1, [101, 102])
    assert isinstance(st1, MappingProxyType)
    assert set(st1) == {QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP}
    assert indexer._slot_block_tables[0, 3, :3].cpu().tolist() == [10, 11, 12]
    assert indexer._slot_block_tables[0, 7, :3].cpu().tolist() == [20, 21, 0]
    assert indexer._slot_block_tables[1, 3, :3].cpu().tolist() == [30, 31, 32]
    assert indexer._decode_page_counts == (3, 2)

    # Zero-delta steady state returns cached MappingProxyType with 0 scatter/H2D
    # and still keeps host _decode_page_counts populated.
    with (
        patch(
            "tokenspeed.runtime.layers.attention.backends.slot_tables.update_slot_block_tables",
            side_effect=AssertionError("unexpected QSA scatter launch"),
        ),
        patch.object(
            torch.Tensor,
            "to",
            side_effect=AssertionError("unexpected QSA H2D copy"),
        ),
    ):
        st_same = indexer.prepare_incremental_decode_tables(op1, [101, 102])
    assert st_same is st1
    assert indexer._decode_page_counts == (3, 2)

    # Sliding-window recent eviction (cur_lo advances 0->1, cur_hi shrinks 3->2 on slot 7):
    # evicted leading col 0 and shrunk trailing col 2 must both clear to 0!
    op2 = _SlotForwardOp(
        slots=[3, 7],
        windows={
            QWEN4_EXP_QSA_CACHE_GROUP: (
                np.array([[10, 11, 12, 13], [20, 21, 0, 0]], dtype=np.int32),
                4,
            ),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (
                np.array([[31, 32, 33], [40, 41, 0]], dtype=np.int32),
                4,
            ),
        },
        spans={
            QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 4], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array(
                [[1, 4], [0, 2]], dtype=np.int32
            ),
        },
    )
    st2 = indexer.prepare_incremental_decode_tables(op2, [101, 102])
    assert st2 is st1
    assert indexer._slot_block_tables[0, 3, :4].cpu().tolist() == [10, 11, 12, 13]
    assert indexer._slot_block_tables[1, 3, :4].cpu().tolist() == [0, 31, 32, 33]
    assert indexer._slot_block_tables[1, 7, :3].cpu().tolist() == [40, 41, 0]
    assert indexer._decode_page_counts == (4, 2)

    # Verify decode_graph_replay_variant picks up _decode_page_counts under auto mode.
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", "auto")
    fake_plan = SimpleNamespace(
        needs_dual_decode_graph=lambda: True,
        path=lambda counts: "logits" if max(counts) >= 4 else "tiled",
    )
    monkeypatch.setattr(indexer, "_topk_plan", lambda bs, q: fake_plan)
    tables = BatchBlockTables({}, {}, slot_tables=st2)

    def refresh_on_handoff():
        indexer.refresh_decode_metadata(
            2,
            2,
            torch.tensor([3, 7], device=device),
            torch.tensor([8, 8], dtype=torch.int32, device=device),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )

    refresh_on_handoff()
    assert indexer.decode_graph_replay_variant("default", 2, 8) == "default:qsa_logits"
    indexer.prepare_incremental_decode_tables(op1, [101, 102])
    refresh_on_handoff()
    assert indexer.decode_graph_replay_variant("default", 2, 8) == "default"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "spec_tokens,is_draft",
    [(1, False), (4, False), (4, True)],
)
def test_qsa_in_graph_refresh_parity_target_and_draft(
    spec_tokens: int, is_draft: bool
) -> None:
    from utils import assert_no_triton_compile

    pool = _qsa_pool(device="cuda", layer_offset=0, num_lcm_blocks=8)
    config = replace(
        _qsa_config(max_bs=4, is_draft=is_draft, device="cuda"),
        speculative_num_draft_tokens=spec_tokens,
    )
    root, indexer = _root_with_indexer(config, pool)
    if not is_draft and spec_tokens > 1:
        indexer.preallocate_verify_workspace(4, spec_tokens)
    root.init_cuda_graph_state(4, incremental_slot_count=16)
    assert indexer.supports_in_graph_decode_refresh() is True
    indexer.warmup_decode_kernels()

    op = _SlotForwardOp(
        slots=[2, 6, 11],
        windows={
            QWEN4_EXP_QSA_CACHE_GROUP: (
                np.array([[1, 2, 0], [3, 4, 5], [6, 0, 0]], dtype=np.int32),
                3,
            ),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (
                np.array([[2, 3, 0], [4, 5, 6], [7, 0, 0]], dtype=np.int32),
                3,
            ),
        },
        spans={
            QWEN4_EXP_QSA_CACHE_GROUP: np.array(
                [[0, 2], [0, 3], [0, 1]], dtype=np.int32
            ),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array(
                [[0, 2], [0, 3], [0, 1]], dtype=np.int32
            ),
        },
    )
    st = indexer.prepare_incremental_decode_tables(op, [1, 2, 3])
    req_slots = torch.tensor([2, 6, 11, 0], dtype=torch.int64, device="cuda")
    # Include seq_len == 0 and 2 to verify floor clamping (1 on plain/draft, 4 on target spec).
    seq_lens = torch.tensor([0, 130, 2, 1], dtype=torch.int32, device="cuda")
    actual_bs_dev = torch.tensor([0], dtype=torch.int32, device="cuda")

    dense_qsa = torch.tensor(
        [[1, 2, 0], [3, 4, 5], [6, 0, 0], [0, 0, 0]], dtype=torch.int32, device="cuda"
    )
    dense_recent = torch.tensor(
        [[2, 3, 0], [4, 5, 6], [7, 0, 0], [0, 0, 0]], dtype=torch.int32, device="cuda"
    )

    # Compare dense refresh vs slot-table refresh vs in-graph refresh across actual_bs = 0..3.
    for actual_bs in (0, 1, 3):
        indexer.refresh_decode_metadata(
            4,
            actual_bs,
            req_slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables={
                QWEN4_EXP_QSA_CACHE_GROUP: dense_qsa[:actual_bs],
                QWEN4_EXP_QSA_RECENT_CACHE_GROUP: dense_recent[:actual_bs],
            },
        )
        ref_meta = indexer.forward_decode_metadata
        ref_qsa_tbl = ref_meta.qsa_block_table.clone()
        ref_rec_tbl = ref_meta.recent_block_table.clone()
        ref_lens = ref_meta.seq_lens.clone()

        indexer.refresh_decode_metadata(
            4,
            actual_bs,
            req_slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=BatchBlockTables({}, {}, slot_tables=st),
        )
        slot_meta = indexer.forward_decode_metadata
        torch.testing.assert_close(
            slot_meta.qsa_block_table, ref_qsa_tbl, atol=0, rtol=0
        )
        torch.testing.assert_close(
            slot_meta.recent_block_table, ref_rec_tbl, atol=0, rtol=0
        )
        torch.testing.assert_close(slot_meta.seq_lens, ref_lens, atol=0, rtol=0)

        with assert_no_triton_compile(
            _decode_tables_kernel, _update_slot_block_tables_kernel
        ):
            actual_bs_dev.fill_(actual_bs)
            indexer.refresh_decode_metadata_in_graph(
                padded_bs=4,
                actual_bs_dev=actual_bs_dev,
                req_pool_indices=req_slots,
                seq_lens=seq_lens,
            )
        ig_meta = indexer.forward_decode_metadata
        torch.testing.assert_close(ig_meta.qsa_block_table, ref_qsa_tbl, atol=0, rtol=0)
        torch.testing.assert_close(
            ig_meta.recent_block_table, ref_rec_tbl, atol=0, rtol=0
        )
        torch.testing.assert_close(ig_meta.seq_lens, ref_lens, atol=0, rtol=0)


# ----------------------------------------------------------------------
# Composite Qwen4ExpBackend: identity cache, in-graph refresh,
# _Qwen4ExpGraphStateCommit (_commit_stream overlap + zero-alloc parity)
# ----------------------------------------------------------------------


def _make_full_qwen4_composite(
    *,
    device: str,
    spec_tokens: int,
    history_capacity: int | None,
    max_bs: int = 4,
    num_slots: int = 16,
    saver: TorchMemorySaverAdapter | None = None,
):
    from tokenspeed.runtime.configs.model_config import AttentionArch
    from tokenspeed.runtime.layers.attention.backends.specific.qsa_indexer import (
        QSAIndexerBackend,
    )
    from tokenspeed.runtime.layers.attention.backends.state.gdn import GdnAttnBackend
    from tokenspeed.runtime.layers.attention.registry import create_paged_router

    qsa_pool = _qsa_pool(
        device=device,
        layer_offset=0,
        num_lcm_blocks=8,
        enable_memory_saver=saver is not None,
    )
    if saver is not None:
        qsa_pool.arena.memory_saver_adapter = saver
    config = replace(
        _qsa_config(max_bs=max_bs, is_draft=False, device=device),
        speculative_num_draft_tokens=spec_tokens,
    )
    from contextlib import nullcontext

    region = (
        saver.named_region("attention_state") if saver is not None else nullcontext()
    )
    with region:
        router = create_paged_router(config, AttentionArch.MHA, backend_name="qsa")
        router.set_cache_pool(qsa_pool)

        gdn, gdn_pool = _make_mamba_backend(
            device,
            num_groups=1,
            max_bs=max_bs,
            num_slots=num_slots,
            spec_tokens=spec_tokens,
            replay_ssm=(spec_tokens > 1),
            cls=GdnAttnBackend,
            history_capacity=history_capacity,
            ssm_dtype=torch.bfloat16,
            saver=saver,
        )
        hybrid = HybridLinearAttnBackend(router, gdn, full_attn_layers=[1, 3])
        ple = _make_ple_backend(spec_tokens, False, device)
        if saver is not None:
            ple.cache_pool.arena.memory_saver_adapter = saver
        indexer = QSAIndexerBackend(config, router)
        indexer.set_cache_pool(qsa_pool)
        root = Qwen4ExpBackend(config, hybrid, ple, indexer)
        if spec_tokens > 1:
            gdn.preallocate_verify_workspace(max_bs, spec_tokens)
            ple.preallocate_verify_workspace(max_bs, spec_tokens)
            indexer.preallocate_verify_workspace(max_bs, spec_tokens)
        root.init_cuda_graph_state(max_bs, incremental_slot_count=num_slots)
    return root, hybrid, router, gdn, ple, indexer, qsa_pool, gdn_pool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen4_composite_identity_cache_and_in_graph_refresh() -> None:
    root, hybrid, router, gdn, ple, indexer, _, _ = _make_full_qwen4_composite(
        history_capacity=None, device="cuda", spec_tokens=1, max_bs=4, num_slots=16
    )
    assert root.supports_in_graph_decode_refresh() is True
    root.warmup_decode_kernels()

    op = _SlotForwardOp(
        slots=[2, 9],
        windows={
            FULL_ATTENTION: (np.array([[1, 2], [3, 4]], dtype=np.int32), 2),
            STATE_G0: (np.array([[5, 6], [0, 7]], dtype=np.int32), 2),
            QWEN4_EXP_PLE_CACHE_GROUP: (np.array([[1, 2], [0, 4]], dtype=np.int32), 2),
            QWEN4_EXP_QSA_CACHE_GROUP: (np.array([[1, 2], [3, 4]], dtype=np.int32), 2),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (
                np.array([[2, 3], [4, 5]], dtype=np.int32),
                2,
            ),
        },
        spans={
            FULL_ATTENTION: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array(
                [[0, 2], [0, 2]], dtype=np.int32
            ),
        },
    )
    st1 = root.prepare_incremental_decode_tables(op, [10, 20])
    assert isinstance(st1, MappingProxyType)
    assert set(st1) == {
        FULL_ATTENTION,
        STATE_G0,
        QWEN4_EXP_PLE_CACHE_GROUP,
        QWEN4_EXP_QSA_CACHE_GROUP,
        QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
    }

    # Unchanged step hits identity caches at every composite level (HybridLinear + Qwen4Exp).
    st2 = root.prepare_incremental_decode_tables(op, [10, 20])
    assert st2 is st1

    req_slots = torch.tensor([2, 9, 0, 0], dtype=torch.int64, device="cuda")
    seq_lens = torch.tensor([1, 70, 1, 1], dtype=torch.int32, device="cuda")
    actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")

    # Capture entire composite in-graph refresh inside one CUDA graph.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            root.refresh_decode_metadata_in_graph(
                padded_bs=4,
                actual_bs_dev=actual_bs_dev,
                req_pool_indices=req_slots,
                seq_lens=seq_lens,
                stopped=stopped,
            )
    torch.cuda.current_stream().wait_stream(stream)

    for live in (2, 0, 1):
        actual_bs_dev.fill_(live)
        graph.replay()
        torch.cuda.synchronize()
        expected_gdn_in = [5, 7, -1, -1][:live] + [-1] * (4 - live)
        expected_ple_in = [0, 4, -1, -1][:live] + [-1] * (4 - live)
        assert gdn.state_in_tables[3][0].cpu().tolist() == expected_gdn_in
        assert ple.forward_metadata.input_blocks.cpu().tolist() == expected_ple_in
        qsa_tbl = indexer._tables.table(QWEN4_EXP_QSA_CACHE_GROUP, 4)
        if live == 0:
            assert qsa_tbl.abs().sum().item() == 0
        else:
            assert qsa_tbl[0, 0].item() > 0
            assert qsa_tbl[live:].abs().sum().item() == 0
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("history_capacity", [None, 16])
def test_qwen4_composite_graph_state_commit_overlap_and_parity(
    history_capacity,
) -> None:
    from utils import assert_no_triton_compile

    root, _, _, gdn, ple, indexer, qsa_pool, _ = _make_full_qwen4_composite(
        device="cuda",
        spec_tokens=4,
        max_bs=4,
        num_slots=16,
        history_capacity=history_capacity,
    )
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")
    root.bind_request_stop_flags(stopped)
    root.bind_execution_slots(torch.tensor([3, 1, 2, 4], device="cuda"))
    assert root.supports_in_graph_decode_refresh() is True
    root.warmup_decode_kernels()
    commit = root.prepare_graph_state_commit(4)
    assert isinstance(commit, _Qwen4ExpGraphStateCommit)

    op = _SlotForwardOp(
        slots=[2, 9],
        windows={
            FULL_ATTENTION: (np.array([[1, 2], [3, 4]], dtype=np.int32), 2),
            STATE_G0: (np.array([[5, 6], [7, 8]], dtype=np.int32), 2),
            QWEN4_EXP_PLE_CACHE_GROUP: (np.array([[1, 2], [4, 5]], dtype=np.int32), 2),
            QWEN4_EXP_QSA_CACHE_GROUP: (np.array([[1, 2], [3, 4]], dtype=np.int32), 2),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (
                np.array([[1, 2], [3, 4]], dtype=np.int32),
                2,
            ),
        },
        spans={
            FULL_ATTENTION: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array(
                [[0, 2], [0, 2]], dtype=np.int32
            ),
        },
    )
    root.prepare_incremental_decode_tables(op, [10, 20])

    req_slots = torch.tensor([2, 9, 0, 0], dtype=torch.int64, device="cuda")
    seq_lens = torch.tensor([10, 14, 1, 1], dtype=torch.int32, device="cuda")
    actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
    # Row 0 accepts 2 tokens, row 1 accepts 0 (stopped/rejected), rows 2..3 padded.
    accepted = torch.tensor([2, 0, 3, 0], dtype=torch.int32, device="cuda")

    # Seed PLE verify scratch.
    ple_ctx = ple.cache_pool.arena.field(qwen4_exp_ple_context_field(0))
    ple_scratch_ctx = ple._ple_verify_scratch[qwen4_exp_ple_context_field(0)]
    ple_scratch_ctx.copy_(
        torch.arange(
            ple_scratch_ctx.numel(), dtype=torch.int64, device="cuda"
        ).reshape_as(ple_scratch_ctx)
        + 200
    )

    # Seed QSA verify workspace matching recent_page_size=64, compress_ratio=4:
    # row 0 targets page 1 (locs 64..67, logical_positions 4..7), row 1 targets
    # page 2 (locs 128..131, logical_positions 8..11), rows 2..3 padded (locs 0).
    qsa_ws = indexer._verify_state._verify_workspace
    indexer._verify_state._verify_staged = True
    qsa_ws.token_k.copy_(
        torch.arange(qsa_ws.token_k.numel(), dtype=torch.float32, device="cuda")
        .reshape_as(qsa_ws.token_k)
        .to(torch.bfloat16)
        + 1
    )
    qsa_ws.position_values.copy_(
        torch.arange(
            qsa_ws.position_values.numel(), dtype=torch.int32, device="cuda"
        ).reshape_as(qsa_ws.position_values)
        + 10
    )
    qsa_ws.logical_positions.zero_()
    qsa_ws.logical_positions[0].copy_(
        torch.tensor([4, 5, 6, 7], dtype=torch.int64, device="cuda")
    )
    qsa_ws.logical_positions[1].copy_(
        torch.tensor([8, 9, 10, 11], dtype=torch.int64, device="cuda")
    )
    qsa_ws.recent_locs.zero_()
    qsa_ws.recent_locs[0].copy_(
        torch.tensor([64, 65, 66, 67], dtype=torch.int64, device="cuda")
    )
    qsa_ws.recent_locs[1].copy_(
        torch.tensor([128, 129, 130, 131], dtype=torch.int64, device="cuda")
    )

    raw_k_layer1 = qsa_pool.arena.field(qsa_raw_key_field(1))
    rope_layer1 = qsa_pool.arena.field(qsa_rope_position_field(1))

    # Main-stream tensor updated inside `during_draft` to verify concurrent stream safety.
    draft_probe = torch.zeros((4,), dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with assert_no_triton_compile(
        _decode_tables_kernel,
        _refresh_state_decode_metadata_kernel,
        _prepare_state_verify_commit_kernel,
        _qwen4_exp_qsa_commit_verify_layers_kernel,
    ):
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                root.arm_async_decode_prep()
                root.refresh_decode_metadata_in_graph(
                    padded_bs=4,
                    actual_bs_dev=actual_bs_dev,
                    req_pool_indices=req_slots,
                    seq_lens=seq_lens,
                    stopped=stopped,
                )
                root.wait_pending_decode_prep()
                with commit.during_draft(accepted):
                    # Main-stream draft work overlaps with _commit_stream!
                    draft_probe.add_(1)
    torch.cuda.current_stream().wait_stream(stream)

    ple_ctx.fill_(-9)
    raw_k_layer1.zero_()
    rope_layer1.fill_(-1)
    draft_probe.zero_()

    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    for _ in range(2):
        commit.prepare_replay()
        graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
    assert draft_probe.tolist() == [2, 2, 2, 2]

    if history_capacity is not None:
        history = gdn._retained_history
        assert history.decode_slots.tolist() == [3, 1, 0, 0]
        assert history.slot_state[:, 0].tolist() == [0, 0, 0, 4, 0, 0]

    # PLE committed row 0 (page 2, scratch row 0*5 + 2 = 2); row 1 (page 5) untouched!
    torch.testing.assert_close(ple_ctx[2], ple_scratch_ctx[2], atol=0, rtol=0)
    assert (ple_ctx[5] == -9).all()

    # QSA commits row 0's 2 accepted tokens into page 1 (sub-slots 0..1) and
    # writes rope position at page 1 (step 0 has logical_pos % 4 == 0).
    torch.testing.assert_close(
        raw_k_layer1[1, 0], qsa_ws.token_k[0, 0, 0], atol=0, rtol=0
    )
    torch.testing.assert_close(
        raw_k_layer1[1, 1], qsa_ws.token_k[0, 0, 1], atol=0, rtol=0
    )
    assert raw_k_layer1[1, 2].abs().sum().item() == 0
    torch.testing.assert_close(
        rope_layer1[1], qsa_ws.position_values[0, 0], atol=0, rtol=0
    )
    # Row 1 (accepted == 0, page 2) and padded page 0 remain untouched!
    assert raw_k_layer1[2].abs().sum().item() == 0
    assert (rope_layer1[2] == -1).all()
    assert raw_k_layer1[0].abs().sum().item() == 0
    assert (rope_layer1[0] == -1).all()
    graph.reset()

    # If any stateful child declines prepare_graph_state_commit, composite returns None.
    with patch.object(ple, "prepare_graph_state_commit", return_value=None):
        assert root.prepare_graph_state_commit(4) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_composite_joins_partial_commit_on_child_error():
    root, *_ = _make_full_qwen4_composite(
        device="cuda", spec_tokens=4, history_capacity=None
    )
    assert root.prepare_graph_state_commit(4) is not None
    value = torch.zeros(1, device="cuda")
    accepted = torch.ones(4, device="cuda", dtype=torch.int32)

    class Writer:
        @contextmanager
        def during_draft(self, counts):
            torch.cuda._sleep(20_000_000)
            value.copy_(counts[:1])
            yield

    class FailingWriter:
        def during_draft(self, counts):
            raise RuntimeError("child failed")

    commit = _Qwen4ExpGraphStateCommit(root, (Writer(), FailingWriter()))
    with pytest.raises(RuntimeError, match="child failed"), commit.during_draft(
        accepted
    ):
        pytest.fail("draft must not run")
    observed = value.clone()
    assert observed.item() == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["mamba", "ple"])
def test_host_acceptance_binds_only_current_replay(kind):
    width = 3
    if kind == "ple":
        backend = _make_ple_backend(width, False, "cuda")
        backend.init_cuda_graph_state(4, incremental_slot_count=16)
        gid = QWEN4_EXP_PLE_CACHE_GROUP
        field = qwen4_exp_ple_context_field(0)
        scratch = backend._ple_verify_scratch[field]
        pages = backend.cache_pool.arena.field(field)
        publish = backend.commit_verified_state
    else:
        backend, pool = _make_mamba_backend("cuda", max_bs=4, spec_tokens=width)
        backend.preallocate_verify_workspace(4, width)
        gid = STATE_G0
        scratch = backend._verify_scratch[0][1]
        pages = pool.get_component(0, "recurrent_state")

        def publish(counts):
            backend.commit_state_after_acceptance(
                counts, num_extends=0, accepted_path=None
            )

    backend.warmup_decode_kernels()
    backend.prepare_incremental_decode_tables(
        _SlotForwardOp(
            slots=[2, 5, 6],
            windows={gid: (np.array([[1, 2], [4, 5], [6, 7]], dtype=np.int32), 2)},
            spans={gid: np.array([[0, 2]] * 3, dtype=np.int32)},
        ),
        [1, 2, 3],
    )
    requests = torch.tensor([2, 5, 6, 0], device="cuda")
    actual = torch.zeros(1, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((4,), 12, dtype=torch.int32, device="cuda")
    accepted = torch.ones(3, dtype=torch.int32, device="cuda")
    graphs = {}
    for bucket in (2, 4):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend.refresh_decode_metadata_in_graph(
                padded_bs=bucket,
                actual_bs_dev=actual,
                req_pool_indices=requests[:bucket],
                seq_lens=seq_lens[:bucket],
            )
        graphs[bucket] = graph
    for live, bucket in ((2, 2), (1, 2), (3, 4)):
        actual.fill_(live)
        pages.zero_()
        scratch.fill_(live)
        graphs[bucket].replay()
        backend.prepare_host_state_commit_after_graph_replay(
            bs=live,
            padded_bs=bucket,
            req_pool_indices=requests[:live],
            actual_bs_dev=actual,
        )
        publish(accepted[:live])
        scratch.fill_(-1)
        publish(accepted[:live])
        for row, page in enumerate((2, 5, 7)):
            assert (pages[page] == (live if row < live else 0)).all()


# ----------------------------------------------------------------------
# VMM Memory-Saver 2-Cycle Pause / Resume Zero-Occupancy Test
# ----------------------------------------------------------------------


@torch.inference_mode()
def _check_qwen4_exp_slot_tables_release(history_capacity) -> None:
    """Verify Qwen4Exp persistent slot tables & commit buffers survive 2 VMM cycles with 0 B ordinary pool."""
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    root, _, router, gdn, ple, indexer, _, _ = _make_full_qwen4_composite(
        device="cuda",
        spec_tokens=4,
        max_bs=4,
        num_slots=16,
        saver=saver,
        history_capacity=history_capacity,
    )
    with saver.named_region("attention_state"):
        req_slots = torch.tensor([2, 9, 0, 0], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([10, 14, 1, 1], dtype=torch.int32, device="cuda")
        actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
        stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")
        accepted = torch.tensor([2, 3, 0, 0], dtype=torch.int32, device="cuda")
        root.bind_execution_slots(torch.tensor([3, 1, 2, 4], device="cuda"))
        root.bind_request_stop_flags(stopped)
    root.warmup_decode_kernels()
    commit = root.prepare_graph_state_commit(4)
    assert commit is not None

    op = _SlotForwardOp(
        slots=[2, 9],
        windows={
            FULL_ATTENTION: (np.array([[1, 2], [3, 4]], dtype=np.int32), 2),
            STATE_G0: (np.array([[5, 6], [7, 8]], dtype=np.int32), 2),
            QWEN4_EXP_PLE_CACHE_GROUP: (np.array([[1, 2], [4, 5]], dtype=np.int32), 2),
            QWEN4_EXP_QSA_CACHE_GROUP: (np.array([[1, 2], [3, 4]], dtype=np.int32), 2),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: (
                np.array([[1, 2], [3, 4]], dtype=np.int32),
                2,
            ),
        },
        spans={
            FULL_ATTENTION: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 2], [0, 2]], dtype=np.int32),
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP: np.array(
                [[0, 2], [0, 2]], dtype=np.int32
            ),
        },
    )
    root.prepare_incremental_decode_tables(op, [10, 20])
    root.refresh_decode_metadata_in_graph(
        padded_bs=4,
        actual_bs_dev=actual_bs_dev,
        req_pool_indices=req_slots,
        seq_lens=seq_lens,
        stopped=stopped,
    )

    watched = (
        gdn._slot_state_tables,
        ple._slot_state_tables,
        ple._ple_commit_pages_buf,
        ple._ple_commit_steps_buf,
        indexer._slot_block_tables,
        indexer._seq_lens,
    )
    history = gdn._retained_history
    if history is not None:
        history.records.fill_(0.25)
        history.ring.fill_(0.5)
        watched += (
            history.records,
            history.ring,
            history.slot_state,
            history.decode_slots,
            history.lengths,
            history.heads,
            history._round_scratch,
            history._round_count,
        )
    assert all(t is not None for t in watched)

    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(
        graph, pool=None, stream=torch.cuda.Stream(), tag="cuda_graph"
    ):
        root.arm_async_decode_prep()
        root.refresh_decode_metadata_in_graph(
            padded_bs=4,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        root.wait_pending_decode_prep()
        with commit.during_draft(accepted):
            pass
    commit.prepare_replay()
    graph.replay()

    def check_release(cycle):
        torch.cuda.synchronize()
        ptrs = tuple(t.data_ptr() for t in watched)
        snaps = tuple(t.contiguous().view(torch.uint8).cpu() for t in watched)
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
        assert ordinary == 0, f"cycle {cycle}: ordinary CUDA pool leaked {ordinary} B"
        saver.resume()
        assert tuple(t.data_ptr() for t in watched) == ptrs
        for t, snap in zip(watched, snaps, strict=True):
            assert torch.equal(t.contiguous().view(torch.uint8).cpu(), snap)

    for cycle in range(2):
        check_release(cycle)
        # Reuse the captured pointers and continue advancing the same slots.
        commit.prepare_replay()
        allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
        if history is not None:
            assert history.slot_state[3, 0].item() == (cycle + 2) * 2
            assert history.slot_state[1, 0].item() == (cycle + 2) * 3

    # Rebuild graph metadata and capture refresh without a state writer.
    graph.reset()
    with saver.named_region("attention_state"):
        root.init_cuda_graph_state(4, incremental_slot_count=16)
    with pytest.raises(RuntimeError, match="stale"):
        commit.prepare_replay()
    # The runner primes each bucket's scratch grid before starting capture.
    gdn.init_forward_metadata_capture_cuda_graph(
        4, req_slots, seq_lens, ForwardMode.DECODE
    )
    root.prepare_incremental_decode_tables(op, [10, 20])
    graph = torch.cuda.CUDAGraph()
    with saver.cuda_graph(
        graph, pool=None, stream=torch.cuda.Stream(), tag="cuda_graph"
    ):
        root.refresh_decode_metadata_in_graph(
            padded_bs=4,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        root.wait_pending_decode_prep()
    graph.replay()
    root.prepare_host_state_commit_after_graph_replay(
        bs=2, padded_bs=4, req_pool_indices=req_slots[:2], actual_bs_dev=actual_bs_dev
    )
    root.commit_state_after_acceptance(accepted[:2], num_extends=0, accepted_path=None)
    if history is not None:
        assert history.slot_state[3, 0].item() == 8
    watched += (gdn.state_out_tables[-1],)
    check_release(2)
    commit = root.prepare_graph_state_commit(4)
    # The same resumed views also support allocation-free eager publication.
    root.refresh_decode_metadata_in_graph(
        padded_bs=4,
        actual_bs_dev=actual_bs_dev,
        req_pool_indices=req_slots,
        seq_lens=seq_lens,
        stopped=stopped,
    )
    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    with commit.during_draft(accepted):
        pass
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before
    graph.reset()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.parametrize("history_capacity", [None, 16])
def test_qwen4_exp_slot_tables_survive_memory_saver_release(history_capacity) -> None:
    """Verify Qwen4Exp persistent buffers survive 2 VMM pause/resume cycles at 0 B."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    repo_root = Path(__file__).resolve().parents[2]
    with memory_saver.configure_subprocess():
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(repo_root),
                str(repo_root / "python"),
                str(repo_root / "tokenspeed-kernel" / "python"),
            ]
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_qwen4_exp_in_graph_decode import "
                "_check_qwen4_exp_slot_tables_release; "
                f"_check_qwen4_exp_slot_tables_release({history_capacity})",
            ],
            cwd=repo_root,
            env=env,
            check=True,
            timeout=300,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qsa_in_graph_refresh_preserves_capture_variant_during_graph_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _qsa_pool(device="cuda", layer_offset=0, num_lcm_blocks=8)
    config = replace(
        _qsa_config(max_bs=4, is_draft=False, device="cuda"),
        speculative_num_draft_tokens=4,
    )
    root, indexer = _root_with_indexer(config, pool)
    indexer.preallocate_verify_workspace(4, 4)
    root.init_cuda_graph_state(4, incremental_slot_count=16)

    req_slots = torch.zeros((4,), dtype=torch.int64, device="cuda")
    seq_lens = torch.ones((4,), dtype=torch.int32, device="cuda")
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")

    # During CUDA-graph capture phase, _capture_graph_variant must stay intact
    # for dual-graph QSA topk variant resolution inside model.forward.
    indexer._capture_graph_variant = "default:qsa_logits"
    monkeypatch.setattr(
        "tokenspeed.runtime.layers.attention.backends.specific.qsa_indexer.get_is_cuda_graph_phase",
        lambda: True,
    )
    indexer.refresh_decode_metadata_in_graph(
        padded_bs=4,
        actual_bs_dev=actual_bs_dev,
        req_pool_indices=req_slots,
        seq_lens=seq_lens,
    )
    assert indexer._capture_graph_variant == "default:qsa_logits"

    # Outside capture phase (eager decode), _capture_graph_variant is cleared.
    monkeypatch.setattr(
        "tokenspeed.runtime.layers.attention.backends.specific.qsa_indexer.get_is_cuda_graph_phase",
        lambda: False,
    )
    indexer.refresh_decode_metadata_in_graph(
        padded_bs=4,
        actual_bs_dev=actual_bs_dev,
        req_pool_indices=req_slots,
        seq_lens=seq_lens,
    )
    assert indexer._capture_graph_variant is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_group_table_stacks_accepts_tuple_target_repeats(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
        GroupTableSpec,
        GroupTableStacks,
    )

    spec = GroupTableSpec(
        group_id=FULL_ATTENTION,
        block_granularity=4,
        kernel_page_size=4,
        max_num_pages=4,
        atom_pages_per_block=1,
    )
    stacks = GroupTableStacks(
        (spec,), max_bs=2, max_tokens_per_req=4, max_extend_tokens=0, device=device
    )
    slot_table = torch.zeros((8, 4), dtype=torch.int32, device=device)
    slot_table[3, :2] = torch.tensor([5, 6], dtype=torch.int32, device=device)
    slot_table[6, :1] = torch.tensor([9], dtype=torch.int32, device=device)
    req_slots = torch.tensor([3, 6], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([7, 2], dtype=torch.int32, device=device)
    leaf_lens = torch.zeros((2 * 4,), dtype=torch.int32, device=device)
    leaf_tbl = torch.zeros((2 * 4, 4), dtype=torch.int32, device=device)

    stacks.fill_decode(
        2,
        2,
        {FULL_ATTENTION: slot_table.index_select(0, req_slots)},
        seq_lens,
        4,
        targets={FULL_ATTENTION: (leaf_lens, leaf_tbl, 4)},
        target_repeats=(4,),
    )
    assert leaf_lens.cpu().tolist() == [7, 7, 7, 7, 4, 4, 4, 4]
    assert leaf_tbl[:4, :2].cpu().tolist() == [[5, 6]] * 4
    assert leaf_tbl[4:, :2].cpu().tolist() == [[9, 0]] * 4

    leaf_lens.zero_()
    leaf_tbl.zero_()
    actual_bs_dev = torch.tensor([1], dtype=torch.int32, device=device)
    stacks.fill_decode_from_slot_tables(
        2,
        actual_bs_dev,
        (slot_table,),
        req_slots,
        seq_lens,
        4,
        targets={FULL_ATTENTION: (leaf_lens, leaf_tbl, 4)},
        max_columns=4,
        target_repeats=(4,),
    )
    assert leaf_lens.cpu().tolist() == [7, 7, 7, 7, 4, 4, 4, 4]
    assert leaf_tbl[:4, :2].cpu().tolist() == [[5, 6]] * 4
    assert leaf_tbl[4:].abs().sum().item() == 0

    with pytest.raises(RuntimeError, match="target_repeats"):
        stacks.fill_decode_from_slot_tables(
            2,
            actual_bs_dev,
            (slot_table,),
            req_slots,
            seq_lens,
            4,
            targets={FULL_ATTENTION: (leaf_lens, leaf_tbl, 4)},
            max_columns=4,
            target_repeats=(4, 1),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ple_idle_fallback_slot_table_refresh_no_recompile() -> None:
    from utils import assert_no_triton_compile

    backend = _make_ple_backend(1, False, "cuda")
    backend.init_cuda_graph_state(4, incremental_slot_count=16)
    backend.warmup_decode_kernels()

    op = _SlotForwardOp(
        slots=[3],
        windows={QWEN4_EXP_PLE_CACHE_GROUP: (np.array([[10, 11]], dtype=np.int32), 2)},
        spans={QWEN4_EXP_PLE_CACHE_GROUP: np.array([[0, 2]], dtype=np.int32)},
    )
    st = backend.prepare_incremental_decode_tables(op, [101])
    req = torch.tensor([3, 0, 0, 0], dtype=torch.int64, device="cuda")
    seq_lens = torch.tensor([5, 1, 1, 1], dtype=torch.int32, device="cuda")

    with assert_no_triton_compile(_refresh_state_decode_metadata_kernel):
        backend.refresh_decode_metadata(
            4,
            0,
            req,
            seq_lens,
            forward_mode=ForwardMode.IDLE,
            block_tables=BatchBlockTables({}, {}, slot_tables=st),
        )
    assert backend.forward_metadata.input_blocks.cpu().tolist() == [-1] * 4
    assert backend.forward_metadata.output_blocks.cpu().tolist() == [-1] * 4
