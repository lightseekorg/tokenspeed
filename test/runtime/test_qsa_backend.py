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

import os
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from test.runtime.cache_pool_test_utils import make_qsa_pool_for_layers
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion

from tokenspeed.runtime.configs.model_config import AttentionArch
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.graph_ptr_guard import snapshot_graph_metadata
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
from tokenspeed.runtime.layers.attention.backends.paged.qsa import QSAAttnBackend
from tokenspeed.runtime.layers.attention.backends.specific.qsa_indexer import (
    QSAIndexerBackend,
)
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.configs.qsa import QSAConfig
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    QWEN4_EXP_QSA_CACHE_GROUP,
    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
    qsa_raw_key_field,
    qsa_rope_position_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.layers.attention.qsa.metadata import qsa_forward_layout
from tokenspeed.runtime.layers.attention.qsa.verify_state import QSAVerifyState
from tokenspeed.runtime.layers.attention.registry import (
    create_paged_router,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

# Executed as a script by run_ci_suite: the test dir must be importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, suite="runtime-1gpu")


@pytest.mark.parametrize("forward_name", ["forward_decode", "forward_extend"])
def test_qsa_sparse_attends_the_prewritten_cache(monkeypatch, forward_name):
    backend = object.__new__(QSAAttnBackend)
    sparse = Mock(return_value=object())
    monkeypatch.setattr(backend, "_sparse_attention", sparse)
    q, k, v, layer, locs, pool = (object() for _ in range(6))
    topk, ctx = object(), object()
    output = getattr(backend, forward_name)(
        q, k, v, layer, locs, pool, bs=1, topk_indices=topk, ctx=ctx
    )
    assert output is sparse.return_value
    sparse.assert_called_once_with(q, layer, pool, topk, ctx, None)


@pytest.mark.parametrize("forward_name", ["forward_decode", "forward_extend"])
def test_qsa_sparse_hands_the_output_gate_to_the_kernels(monkeypatch, forward_name):
    backend = object.__new__(QSAAttnBackend)
    sparse = Mock(return_value=object())
    monkeypatch.setattr(backend, "_sparse_attention", sparse)
    q, k, v, layer, locs, pool = (object() for _ in range(6))
    topk, ctx, gate = object(), object(), object()
    assert backend.applies_sigmoid_output_gate(layer)
    output = getattr(backend, forward_name)(
        q,
        k,
        v,
        layer,
        locs,
        pool,
        bs=1,
        topk_indices=topk,
        ctx=ctx,
        sigmoid_output_gate=gate,
    )
    assert output is sparse.return_value
    sparse.assert_called_once_with(q, layer, pool, topk, ctx, gate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("forward_name", ["forward_decode", "forward_extend"])
def test_qsa_dense_fallback_gates_after_mha(monkeypatch, forward_name):
    from tokenspeed_kernel.ops.activation.triton import sigmoid_mul

    config = _qsa_config(max_bs=1, is_draft=False, device="cpu")
    backend = QSAAttnBackend(config, config.component(MHAConfig), kernel_page_size=64)
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.randn(3, 64, device="cuda", generator=generator).bfloat16()
    gate = torch.randn(3, 4, 16, device="cuda", generator=generator).bfloat16()
    monkeypatch.setattr(MHAAttnBackend, forward_name, Mock(return_value=rows.clone()))
    args = tuple(object() for _ in range(6))
    output = getattr(backend, forward_name)(
        *args, bs=1, topk_indices=None, ctx=object(), sigmoid_output_gate=gate
    )
    assert torch.equal(output, sigmoid_mul(rows.clone(), gate))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_qsa_dense_fallback_gates_the_live_rows_of_a_padded_replay(monkeypatch):
    """Dense MHA attends a padded replay's live rows: the gate follows them."""
    from tokenspeed_kernel.ops.activation.triton import sigmoid_mul

    config = _qsa_config(max_bs=1, is_draft=False, device="cpu")
    backend = QSAAttnBackend(config, config.component(MHAConfig), kernel_page_size=64)
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.randn(3, 64, device="cuda", generator=generator).bfloat16()
    gate = torch.randn(5, 4, 16, device="cuda", generator=generator).bfloat16()
    monkeypatch.setattr(
        MHAAttnBackend, "forward_extend", Mock(return_value=rows.clone())
    )
    args = tuple(object() for _ in range(6))
    output = backend.forward_extend(
        *args, bs=1, topk_indices=None, ctx=object(), sigmoid_output_gate=gate
    )
    assert torch.equal(output, sigmoid_mul(rows.clone(), gate[:3].contiguous()))


@pytest.mark.parametrize("forward_name", ["forward_decode", "forward_extend"])
def test_qsa_dense_falls_through_to_mha(monkeypatch, forward_name):
    config = _qsa_config(max_bs=1, is_draft=False, device="cpu")
    backend = QSAAttnBackend(config, config.component(MHAConfig), kernel_page_size=64)
    dense = Mock(return_value=object())
    monkeypatch.setattr(MHAAttnBackend, forward_name, dense)
    args = tuple(object() for _ in range(6))
    output = getattr(backend, forward_name)(
        *args, bs=1, topk_indices=None, ctx=object()
    )
    assert output is dense.return_value
    dense.assert_called_once_with(*args, 1)


def _qsa_config(*, max_bs: int, is_draft: bool, device: str) -> AttnConfig:
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=1,
        num_kv_heads=1,
        head_dim=2,
        attn_tp_size=1,
        cache_layer_types=(),
        sliding_window_tokens=None,
    )
    config = AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=64,
        context_len=1024,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        pd_disaggregation_enabled=False,
        speculative_num_steps=0,
        speculative_num_draft_tokens=4,
        is_draft=is_draft,
        draft_block_decode=False,
        components=(
            spec,
            QSAConfig(
                index_n_heads=4,
                index_head_dim=128,
                block_topk=512,
                compressed_page_size=64,
            ),
        ),
    )
    return config


def _qsa_pool(
    *,
    device: str,
    layer_offset: int,
    num_lcm_blocks: int = 3,
    enable_memory_saver: bool = False,
) -> MHATokenToKVPool:
    return make_qsa_pool_for_layers(
        device=device,
        layer_ids=tuple(layer_offset + local for local in (1, 3, 4)),
        field_layer_offset=layer_offset,
        num_layers=4,
        num_lcm_blocks=num_lcm_blocks,
        kv_head_dim=2,
        enable_memory_saver=enable_memory_saver,
    )


@pytest.fixture
def state() -> QSAVerifyState:
    state = QSAVerifyState(
        _qsa_config(max_bs=8, is_draft=False, device="cpu"),
        _qsa_pool(device="cpu", layer_offset=0),
    )
    state.preallocate_verify_workspace(8, 4)
    return state


def _root_with_indexer(config, pool):
    router = create_paged_router(config, AttentionArch.MHA, backend_name="qsa")
    indexer = QSAIndexerBackend(config, router)
    root = Qwen4ExpBackend(config, router, None, indexer)
    root.set_cache_pool(pool)
    return root, indexer


@pytest.fixture
def commit_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple, dict]]:
    import tokenspeed.runtime.layers.attention.qsa.verify_state as module

    calls: list[tuple[tuple, dict]] = []

    def commit(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(module, "qwen4_exp_qsa_commit_verify_layers", commit)
    return calls


def test_qsa_preallocation_preserves_workspace_and_budget(state) -> None:
    workspace = state._verify_workspace
    expected_bytes = 2 * 8 * 4 * 8 * 2 + 8 * 4 * 40 + 2 * 2 * 8
    assert state.preallocate_verify_workspace(8, 4) == expected_bytes
    assert state._verify_workspace is workspace
    locations = state.verify_staging_buffers(1, 8)[3]
    locations.fill_((1 << 31) + 67)
    assert locations.dtype == torch.int64
    assert locations.min().item() == (1 << 31) + 67


def test_qsa_indexer_rebind_moves_its_verify_state_to_the_new_pool(state) -> None:
    _, backend = _root_with_indexer(
        _qsa_config(max_bs=8, is_draft=False, device="cpu"), state.cache_pool
    )
    backend.preallocate_verify_workspace(8, 4)
    backend.init_cuda_graph_state(8)
    workspace = backend._verify_state._verify_workspace
    tables = backend._tables
    backend.set_cache_pool(state.cache_pool)
    assert backend._verify_state._verify_workspace is workspace

    replacement = _qsa_pool(device="cpu", layer_offset=0)
    backend.set_cache_pool(replacement)
    assert backend._verify_state.cache_pool is replacement
    assert backend.preallocate_verify_workspace(8, 4) > 0
    assert backend._verify_state._verify_workspace is not workspace
    # Same table geometry: the graph-visible tables keep their addresses.
    assert backend._tables is tables


def test_qsa_rebind_rejection_leaves_the_entire_tree_unchanged() -> None:
    pool = _qsa_pool(device="cpu", layer_offset=0)
    root, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=False, device="cpu"), pool
    )
    indexer.init_cuda_graph_state(4)
    router = root.attention_backend
    leaves = tuple(router.leaves.values())
    replacement = _qsa_pool(device="cpu", layer_offset=0)
    replacement_specs = tuple(
        (
            replace(spec, rows_per_page=128)
            if spec.group_id == QWEN4_EXP_QSA_RECENT_CACHE_GROUP
            else spec
        )
        for spec in replacement.arena.cache_group_specs
    )
    arena = CacheArena(
        replacement.arena.plan, "cpu", cache_group_specs=replacement_specs
    )
    replacement = MHATokenToKVPool(arena, torch.bfloat16, 1, 2, 4, 0)

    with pytest.raises(RuntimeError, match="different geometry"):
        root.set_cache_pool(replacement)

    for backend in (root, router, indexer, *leaves):
        assert backend.cache_pool is pool


def test_missing_qsa_fields_are_rejected_before_initial_binding() -> None:
    config = _qsa_config(max_bs=4, is_draft=False, device="cpu")
    pool = _qsa_pool(device="cpu", layer_offset=0)
    pool.arena.plan = replace(
        pool.arena.plan,
        fields=tuple(
            field
            for field in pool.arena.plan.fields
            if field.group_id != QWEN4_EXP_QSA_RECENT_CACHE_GROUP
        ),
    )
    router = create_paged_router(config, AttentionArch.MHA, backend_name="qsa")
    indexer = QSAIndexerBackend(config, router)
    root = Qwen4ExpBackend(config, router, None, indexer)

    with pytest.raises(RuntimeError, match="compressed and recent fields"):
        root.set_cache_pool(pool)

    assert router.leaves == {}
    for backend in (root, router, indexer):
        assert backend.cache_pool is None


@pytest.mark.parametrize("layer_offset", [0, 5])
def test_qsa_commit_uses_only_owned_layers_once(commit_calls, layer_offset) -> None:
    pool = _qsa_pool(device="cpu", layer_offset=layer_offset)
    state = QSAVerifyState(_qsa_config(max_bs=8, is_draft=False, device="cpu"), pool)
    state.preallocate_verify_workspace(8, 4)
    workspace = state._verify_workspace
    # Both eager batches and graph buckets use the same capacity-sized tensors.
    for bs in (8, 2):
        views = [state.verify_staging_buffers(layer, bs) for layer in (1, 3)]
        assert views[0][0].data_ptr() == workspace.token_k[0].data_ptr()
        assert views[1][0].data_ptr() == workspace.token_k[1].data_ptr()
        assert views[0][1].data_ptr() == views[1][1].data_ptr()
        assert views[0][0].shape == (bs, 4, 1, 8)
        state.commit_after_mtp_verify(
            torch.tensor([9] + [3] * bs, dtype=torch.int32), num_extends=1
        )
    assert len(commit_calls) == 2
    for args, kwargs in commit_calls:
        assert args[0].tolist() == [
            pool.arena.field(qsa_raw_key_field(layer_offset + layer)).data_ptr()
            for layer in (1, 3)
        ]
        assert args[1].tolist() == [
            pool.arena.field(qsa_rope_position_field(layer_offset + layer)).data_ptr()
            for layer in (1, 3)
        ]
        assert args[2] is workspace.token_k
        assert kwargs == {"verify_width": 4}
    assert commit_calls[1][0][3].shape == (8,)
    assert commit_calls[1][0][5].shape == (8, 3)
    assert commit_calls[1][0][6].tolist() == [3, 3]
    assert commit_calls[0][0][0] is commit_calls[1][0][0]


def test_qsa_preallocation_rejects_a_different_verify_width(state) -> None:
    with pytest.raises(ValueError, match="workspace width"):
        state.preallocate_verify_workspace(8, 3)


def test_qsa_commit_without_target_staging_is_silent(commit_calls) -> None:
    state = QSAVerifyState(
        _qsa_config(max_bs=2, is_draft=False, device="cpu"),
        _qsa_pool(device="cpu", layer_offset=0),
    )
    state.preallocate_verify_workspace(2, 4)
    state.commit_after_mtp_verify(torch.tensor([2], dtype=torch.int32), num_extends=0)
    assert commit_calls == []


@pytest.mark.parametrize("num_extends", [-1, 3])
def test_qsa_commit_rejects_invalid_extend_prefix(state, num_extends) -> None:
    with pytest.raises(ValueError, match="invalid extend prefix"):
        state.commit_after_mtp_verify(
            torch.tensor([1, 2], dtype=torch.int32), num_extends=num_extends
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("use_graph", [False, True])
def test_qsa_state_refreshes_layout_and_commits_live_verify_rows(
    use_graph: bool,
) -> None:
    pool = _qsa_pool(device="cuda", layer_offset=0)
    backend, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=False, device="cuda"), pool
    )
    indexer.preallocate_verify_workspace(4, 4)
    state = indexer._verify_state
    backend.init_cuda_graph_state(4)
    raws = [pool.arena.field(qsa_raw_key_field(layer)) for layer in (1, 3)]
    positions = [pool.arena.field(qsa_rope_position_field(layer)) for layer in (1, 3)]
    workspace = state._verify_workspace
    source = torch.arange(2 * 8 * 8, dtype=torch.float32, device="cuda").reshape(
        2, 8, 1, 8
    )
    source = source.to(torch.bfloat16)
    seq_lens = torch.tensor([4, 12], dtype=torch.int32, device="cuda")
    slots = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    tables = {
        gid: torch.tensor([[1], [2]], dtype=torch.int32, device="cuda")
        for gid in pool.paged_group_ids
    }
    ctx = SimpleNamespace(bs=2, forward_mode=ForwardMode.DECODE, attn_backend=backend)

    def refresh(actual_bs: int) -> None:
        backend.sparse_topk.qsa_metadata = object()
        backend.sparse_topk.qsa_selection = object()
        backend.refresh_decode_metadata(
            2,
            actual_bs,
            slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            num_extends=0,
            for_graph_replay=use_graph,
        )
        assert backend.sparse_topk.qsa_metadata is None
        assert backend.sparse_topk.qsa_selection is None

    def stage() -> None:
        layout = qsa_forward_layout(
            ctx,
            8,
            compressed_token_page_size=256,
            recent_page_size=64,
            compress_ratio=4,
            reset_draft_tags=None,
            accepted_seq_lens=None,
        )
        positions = layout.logical_positions[:, None].expand(-1, 3)
        for slot, layer in enumerate((1, 3)):
            destinations = indexer.verify_staging_buffers(layer, 2)
            destinations[0].copy_(source[slot].view(2, 4, 1, 8))
            destinations[1].copy_(positions.view(2, 4, 3))
            destinations[2].copy_(layout.logical_positions.view(2, 4))
            destinations[3].copy_(layout.recent_locs.view(2, 4))

    for _ in range(2):
        refresh(2)
        stage()
    torch.cuda.synchronize()
    graph = None
    if use_graph:
        refresh(2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            stage()

    expected_keys = [raw.cpu().clone() for raw in raws]
    expected_positions = [position.cpu().clone() for position in positions]
    for lengths, accepted, actual_bs in [([6, 14], [1, 3], 2), ([10, 18], [4, 0], 1)]:
        seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32, device="cuda"))
        source.add_(1)
        refresh(actual_bs)
        if graph is None:
            stage()
        else:
            # Replay fills staging on-device; its Python accessor is not called.
            # Both rounds must commit even without another host-side staging call.
            graph.replay()
        backend.commit_state_after_acceptance(
            torch.tensor(accepted, dtype=torch.int32, device="cuda"),
            num_extends=0,
            accepted_path=None,
        )
        assert state._verify_workspace is workspace
        source_cpu = source.cpu()
        for layer, (raw, position_cache) in enumerate(
            zip(raws, positions, strict=True)
        ):
            for request, count in enumerate(accepted):
                for step in range(count):
                    position = lengths[request] - 4 + step
                    expected_keys[layer][request + 1, position % 4] = source_cpu[
                        layer, request * 4 + step
                    ]
                    if position % 4 == 0:
                        expected_positions[layer][request + 1].fill_(position)
            torch.testing.assert_close(raw.cpu(), expected_keys[layer], atol=0, rtol=0)
            torch.testing.assert_close(
                position_cache.cpu(), expected_positions[layer], atol=0, rtol=0
            )
    assert torch.count_nonzero(pool.arena.field(qsa_raw_key_field(4))) == 0
    assert torch.count_nonzero(pool.arena.field(qsa_rope_position_field(4))) == 0


@pytest.mark.parametrize("is_draft,width", [(False, 1), (True, 4)])
def test_qsa_only_target_verification_creates_state(
    is_draft, width, commit_calls
) -> None:
    config = replace(
        _qsa_config(max_bs=8, is_draft=is_draft, device="cpu"),
        speculative_num_draft_tokens=width,
    )
    root, backend = _root_with_indexer(config, _qsa_pool(device="cpu", layer_offset=0))
    assert backend._verify_state is None
    with pytest.raises(ValueError, match="speculative target"):
        QSAVerifyState(config, _qsa_pool(device="cpu", layer_offset=0))
    assert backend.preallocate_verify_workspace(8, width) == 0
    with pytest.raises(RuntimeError, match="speculative target"):
        backend.verify_staging_buffers(1, 2)
    root.commit_state_after_acceptance(
        torch.tensor([3, 1], dtype=torch.int32), num_extends=0, accepted_path=None
    )
    assert commit_calls == []


def test_qsa_raw_tables_refresh_in_place_and_clear_padding() -> None:
    root, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=False, device="cpu"),
        _qsa_pool(device="cpu", layer_offset=0),
    )
    root.init_cuda_graph_state(4)
    tables = {
        gid: torch.tensor([[2, -1, 3], [4, 5, -1]], dtype=torch.int32)
        for gid in (
            FULL_ATTENTION,
            QWEN4_EXP_QSA_CACHE_GROUP,
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
        )
    }
    slots = torch.arange(3, dtype=torch.int32)
    root.refresh_decode_metadata(
        3,
        2,
        slots,
        torch.tensor([1, 9, 1], dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
    )
    metadata = indexer.forward_decode_metadata
    assert metadata.seq_lens.tolist() == [4, 9, 4]
    assert metadata.qsa_block_table.tolist() == [[2, 0, 3, 0], [4, 5, 0, 0], [0] * 4]
    assert metadata.recent_block_table[:, :3].tolist() == [
        [2, 0, 3],
        [4, 5, 0],
        [0, 0, 0],
    ]
    snapshot = snapshot_graph_metadata(indexer)
    assert any("qsa_block_table" in name for name in snapshot)
    assert any("recent_block_table" in name for name in snapshot)
    root.refresh_decode_metadata(
        3,
        1,
        slots,
        torch.tensor([7, 1, 1], dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables={gid: torch.tensor([[6]], dtype=torch.int32) for gid in tables},
    )
    assert snapshot_graph_metadata(indexer) == snapshot
    assert indexer.forward_decode_metadata is metadata
    assert metadata.qsa_block_table.tolist() == [[6, 0, 0, 0], [0] * 4, [0] * 4]
    assert torch.count_nonzero(metadata.recent_block_table[:, 1:]) == 0
    root.refresh_decode_metadata(
        3,
        0,
        slots,
        torch.ones(3, dtype=torch.int32),
        forward_mode=ForwardMode.IDLE,
        block_tables={},
    )
    assert torch.count_nonzero(metadata.qsa_block_table) == 0
    assert torch.count_nonzero(metadata.recent_block_table) == 0
    assert snapshot_graph_metadata(indexer) == snapshot


def test_qsa_scores_budget_covers_the_widest_decode_step(monkeypatch) -> None:
    """One decode step's scores at the table width fit the single-pass budget
    whatever the env floor says, so the selection never splits into chunks
    that depend on the configured maximum length."""
    root, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=False, device="cpu"),
        _qsa_pool(device="cpu", layer_offset=0),
    )
    root.init_cuda_graph_state(4)
    width = indexer.capacity_block_table(1).shape[1] * 64
    decode_bytes = 4 * 4 * width * 4  # max_bs x verify rows x blocks x FP32
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", "0")
    assert indexer.scores_budget_bytes() == decode_bytes
    assert indexer._full_width_scores_fit(16)
    assert not indexer._full_width_scores_fit(17)
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", "256")
    assert indexer.scores_budget_bytes() == 256 << 20
    assert indexer._full_width_scores_fit(17)


def test_qsa_topk_page_counts_follow_live_decode_rows(monkeypatch) -> None:
    root, indexer = _dual_graph_indexer(monkeypatch)
    tables = {
        gid: torch.ones((96, 4), dtype=torch.int32)
        for gid in (
            FULL_ATTENTION,
            QWEN4_EXP_QSA_CACHE_GROUP,
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
        )
    }
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        num_extends=0,
        query_shard=None,
        draft_narrowing=None,
    )
    for pages in ((2, 1), (3, 2)):
        root.refresh_decode_metadata(
            96,
            2,
            torch.arange(96),
            torch.full((96,), 4, dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=BatchBlockTables(
                tables,
                {
                    QWEN4_EXP_QSA_CACHE_GROUP: np.array(
                        [[0, pages[0]], [0, pages[1]]], dtype=np.int32
                    )
                },
            ),
        )
        assert indexer.page_counts_for_topk(ctx, 8, 4) == pages
        # Padded rows and a different query layout cannot borrow live page counts.
        assert indexer.page_counts_for_topk(ctx, 384, 4) is None
        assert indexer.page_counts_for_topk(ctx, 4, 1) is None
        ctx.draft_narrowing = object()
        assert indexer.page_counts_for_topk(ctx, 8, 4) is None
        ctx.draft_narrowing = None

    # Capture and extend construction leave no previous decode's host policy.
    root.refresh_decode_metadata(
        96,
        96,
        torch.arange(96),
        torch.full((96,), 4, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
    )
    assert indexer.page_counts_for_topk(ctx, 384, 4) is None
    queries = torch.full((2,), 4, dtype=torch.int32)
    root.init_forward_metadata(
        2,
        2,
        torch.arange(2),
        queries,
        ForwardMode.EXTEND,
        block_tables={gid: table[:2] for gid, table in tables.items()},
        block_tables_cpu={gid: table[:2] for gid, table in tables.items()},
        extend_seq_lens=queries,
        extend_seq_lens_cpu=queries,
        extend_prefix_lens=torch.zeros(2, dtype=torch.int32),
        extend_prefix_lens_cpu=torch.zeros(2, dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros(2, dtype=torch.int32),
        extend_prompt_lens_cpu=queries,
        extend_with_prefix=False,
        query_shard=None,
    )
    assert indexer.page_counts_for_topk(ctx, 8, 4) is None
    with pytest.raises(ValueError, match="full live cache history"):
        root.refresh_decode_metadata(
            96,
            2,
            torch.arange(96),
            torch.full((96,), 4, dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=BatchBlockTables(
                tables,
                {QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 2], [1, 1]], dtype=np.int32)},
            ),
        )


def _dual_graph_indexer(
    monkeypatch,
    *,
    is_draft=False,
    device="cpu",
    max_bs=96,
    num_lcm_blocks=512,
    sm_count=148,
    enable_memory_saver=False,
):
    if device == "cpu":
        platform = SimpleNamespace(
            sm_count=sm_count, is_nvidia=True, arch_version=ArchVersion(10, 7)
        )
        monkeypatch.setattr(
            "tokenspeed_kernel.ops.attention.qsa.current_platform", lambda: platform
        )
        monkeypatch.setattr(
            "tokenspeed_kernel.ops.attention.qsa.cute_dsl."
            "can_use_cute_dsl_qwen4_exp_qsa_block_topk_geometry",
            lambda **kwargs: True,
        )
        monkeypatch.setattr(
            "tokenspeed_kernel.ops.attention.qsa.cute_dsl."
            "can_use_cute_dsl_qwen4_exp_qsa_block_topk",
            lambda *args, **kwargs: True,
        )
    config = replace(
        _qsa_config(max_bs=max_bs, is_draft=is_draft, device=device),
        context_len=num_lcm_blocks * 256,
    )
    pool = _qsa_pool(
        device=device,
        layer_offset=0,
        num_lcm_blocks=num_lcm_blocks,
        enable_memory_saver=enable_memory_saver,
    )
    with pool.arena.memory_saver_adapter.named_region("attention_state"):
        root, indexer = _root_with_indexer(config, pool)
        root.init_cuda_graph_state(max_bs)
    return root, indexer


def _record_qsa_capture(indexer, variant, *, bs=96, num_lcm_blocks=512):
    rows = 4 * bs
    pages = num_lcm_blocks * 256 // 64
    query = torch.empty(rows, 4, 128, dtype=torch.bfloat16)
    keys = torch.empty((num_lcm_blocks + 1) * 64, 1, 128, dtype=torch.bfloat16)
    table = torch.zeros(bs, pages, dtype=torch.int32)
    request_indices = torch.arange(bs, dtype=torch.int32).repeat_interleave(4)
    complete_blocks = torch.zeros(rows, dtype=torch.int32)
    indexer.refresh_decode_metadata(
        bs,
        0,
        torch.arange(bs),
        torch.full((bs,), 4, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables={
            gid: table
            for gid in (
                QWEN4_EXP_QSA_CACHE_GROUP,
                QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
            )
        },
        cuda_graph_variant=variant,
    )
    return indexer.resolve_topk_capture(
        query,
        keys,
        table,
        request_indices,
        complete_blocks,
        page_size=64,
        block_topk=512,
        queries_per_request=4,
        max_partial_bytes=32 * 1024 * 1024,
    )


@pytest.mark.parametrize(
    ("bs", "expected_variant"),
    ((48, "default"), (80, "default"), (96, "default:qsa_logits")),
)
def test_qsa_graph_variant_uses_captured_width(monkeypatch, bs, expected_variant):
    root, indexer = _dual_graph_indexer(monkeypatch, max_bs=bs, sm_count=212)
    expected_variants = tuple(dict.fromkeys(("default", expected_variant)))
    assert (
        root.decode_graph_capture_variants("default", bs, 4 * bs) == expected_variants
    )
    root.refresh_decode_metadata(
        bs,
        bs,
        torch.arange(bs),
        torch.full((bs,), 60 * 256, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=BatchBlockTables(
            {
                gid: torch.ones(bs, 2048, dtype=torch.int32)
                for gid in (
                    FULL_ATTENTION,
                    QWEN4_EXP_QSA_CACHE_GROUP,
                    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
                )
            },
            {QWEN4_EXP_QSA_CACHE_GROUP: np.array([[0, 60]] * bs, dtype=np.int32)},
        ),
    )
    assert root.decode_graph_replay_variant("default", bs, 4 * bs) == expected_variant
    assert _record_qsa_capture(indexer, "default", bs=bs) == (
        "stream" if bs == 96 else None
    )
    if bs == 96:
        assert _record_qsa_capture(indexer, "default:qsa_logits", bs=bs) == "logits"


def test_qsa_dual_graph_respects_explicit_path_budget_and_draft(
    monkeypatch,
) -> None:
    root, indexer = _dual_graph_indexer(monkeypatch)
    assert _record_qsa_capture(indexer, "default") == "stream"
    assert _record_qsa_capture(indexer, "default:qsa_logits") == "logits"
    indexer._decode_page_counts = (60, 60)

    tables = {
        gid: torch.ones((96, 4), dtype=torch.int32)
        for gid in (
            FULL_ATTENTION,
            QWEN4_EXP_QSA_CACHE_GROUP,
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
        )
    }
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        num_extends=0,
        query_shard=None,
        draft_narrowing=None,
    )
    for path in ("stream", "logits"):
        monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", path)
        assert root.decode_graph_capture_variants("default", 96, 384) == ("default",)
        root.refresh_decode_metadata(
            96,
            2,
            torch.arange(96),
            torch.full((96,), 60 * 256, dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )
        assert indexer.page_counts_for_topk(ctx, 8, 4) is None
        assert root.decode_graph_replay_variant("default", 96, 384) == "default"

    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", "auto")
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", "0")
    assert root.decode_graph_capture_variants("default", 96, 384) == ("default",)
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", "256")
    assert root.decode_graph_capture_variants("default", 96, 384) == (
        "default",
        "default:qsa_logits",
    )

    draft_root, draft_indexer = _dual_graph_indexer(monkeypatch, is_draft=True)
    assert draft_root.decode_graph_capture_variants("default", 96, 384) == ("default",)
    assert draft_indexer._topk_plan(96, 384) is None
    assert _record_qsa_capture(draft_indexer, "default:qsa_logits") is None


def test_qsa_indexer_requires_both_live_tables() -> None:
    root, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=False, device="cpu"),
        _qsa_pool(device="cpu", layer_offset=0),
    )
    root.init_cuda_graph_state(4)
    with pytest.raises(RuntimeError, match="missing cache groups"):
        indexer.refresh_decode_metadata(
            1,
            1,
            torch.tensor([0]),
            torch.tensor([4], dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={
                QWEN4_EXP_QSA_CACHE_GROUP: torch.ones((1, 1), dtype=torch.int32)
            },
        )


@pytest.mark.parametrize(
    "prefixes, queries, decode_lengths, expected_columns, expected_width",
    [
        ([0], [1], [], 1, 1),
        ([0], [512], [], 2, 512),
        ([700], [15], [], 3, 15),
        ([768, 0], [20, 32], [], 4, None),
        ([0, 256], [256, 256], [], 2, 256),
        ([0, 256], [128, 384], [], 3, None),
        ([0], [16], [900], 4, None),
        ([0], [4], [900], 4, 4),
        ([], [], [900], 4, 4),
    ],
)
def test_qsa_extend_table_bound_includes_prefix_and_mixed_decode(
    monkeypatch, prefixes, queries, decode_lengths, expected_columns, expected_width
) -> None:
    import tokenspeed.runtime.layers.attention.qsa.metadata as metadata_module

    root, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=False, device="cpu"),
        _qsa_pool(device="cpu", layer_offset=0),
    )
    root.init_cuda_graph_state(4)
    bs = len(queries) + len(decode_lengths)
    seq_lens = torch.tensor(
        [prefix + query for prefix, query in zip(prefixes, queries, strict=True)]
        + decode_lengths,
        dtype=torch.int32,
    )
    query_lengths = torch.tensor(queries, dtype=torch.int32)
    prefix_lengths = torch.tensor(prefixes, dtype=torch.int32)
    tables = {
        gid: torch.arange(1, bs * 4 + 1, dtype=torch.int32).reshape(bs, 4)
        for gid in (QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP)
    }
    indexer.init_forward_metadata(
        bs,
        len(queries),
        torch.arange(bs),
        seq_lens,
        ForwardMode.MIXED if decode_lengths else ForwardMode.EXTEND,
        block_tables=tables,
        extend_seq_lens=query_lengths,
        extend_seq_lens_cpu=query_lengths,
        extend_prefix_lens=prefix_lengths,
        extend_prefix_lens_cpu=prefix_lengths,
        extend_replay_lens_cpu=torch.zeros_like(query_lengths),
        extend_prompt_lens_cpu=seq_lens[: len(queries)],
        extend_with_prefix=any(prefixes),
        query_shard=None,
    )
    metadata = indexer.forward_extend_metadata
    table = indexer._tables.table(QWEN4_EXP_QSA_CACHE_GROUP, bs)
    assert table.shape == (bs, 4)
    assert metadata.qsa_block_table.shape == (bs, expected_columns)
    assert metadata.qsa_block_table.data_ptr() == table.data_ptr()
    assert metadata.queries_per_request == expected_width
    torch.testing.assert_close(metadata.qsa_block_table, table[:, :expected_columns])
    monkeypatch.setattr(
        indexer.full_attn_backend,
        "group_view",
        lambda *args: SimpleNamespace(page_table=table, kernel_page_size=256),
    )
    total_rows = sum(queries) + 4 * len(decode_lengths)
    monkeypatch.setattr(
        metadata_module,
        "qwen4_exp_qsa_prepare_metadata",
        lambda *args, **kwargs: (torch.zeros(total_rows, dtype=torch.int32),) * 5,
    )
    layout = qsa_forward_layout(
        SimpleNamespace(bs=bs, forward_mode=ForwardMode.MIXED, attn_backend=root),
        total_rows,
        compressed_token_page_size=256,
        recent_page_size=64,
        compress_ratio=4,
        reset_draft_tags=None,
        accepted_seq_lens=None,
    )
    assert layout.queries_per_request == expected_width
    assert layout.qsa_page_table is metadata.qsa_block_table
    # A later decode must retain capacity even after a compact extend view.
    indexer.refresh_decode_metadata(
        bs,
        bs,
        torch.arange(bs),
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
    )
    assert indexer.forward_decode_metadata.qsa_block_table.shape == (bs, 4)
    assert indexer.forward_decode_metadata.queries_per_request == 4
    assert indexer.forward_extend_metadata is metadata


def test_qsa_draft_narrowing_preserves_layout_and_updates_the_frontier(
    monkeypatch,
) -> None:
    import tokenspeed.runtime.layers.attention.qsa.metadata as metadata_module

    root, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=True, device="cpu"),
        _qsa_pool(device="cpu", layer_offset=0),
    )
    root.init_cuda_graph_state(4)
    tables = {
        gid: torch.tensor([[1], [2]], dtype=torch.int32)
        for gid in (QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP)
    }
    seq_lens = torch.tensor([8, 12], dtype=torch.int32)
    indexer.init_forward_metadata(
        2,
        1,
        torch.arange(2),
        seq_lens,
        ForwardMode.MIXED,
        block_tables=tables,
        extend_seq_lens=torch.tensor([3], dtype=torch.int32),
        extend_seq_lens_cpu=torch.tensor([3], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([5], dtype=torch.int32),
        extend_prefix_lens_cpu=torch.tensor([5], dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros_like(torch.tensor([5], dtype=torch.int32)),
        extend_prompt_lens_cpu=torch.tensor([5], dtype=torch.int32)
        + torch.tensor([3], dtype=torch.int32),
        extend_with_prefix=True,
        query_shard=None,
    )
    extend = indexer.forward_extend_metadata
    indexer.refresh_decode_metadata(
        2,
        2,
        torch.arange(2),
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
    )
    assert indexer.forward_extend_metadata is extend
    assert extend.extend_seq_lens.tolist() == [3, 4]
    launches = []

    def prepare(*args, **kwargs):
        launches.append((args, kwargs))
        if len(launches) == 1:
            assert args[0].tolist() == [8, 12]
            assert args[1].tolist() == [3, 4]
            logical = torch.tensor([5, 6, 7, 8, 9, 10, 11])
            requests = torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.int32)
        else:
            assert args[0].tolist() == [8, 10]
            assert args[1] == 1
            logical = torch.tensor([7, 9])
            requests = torch.tensor([0, 1], dtype=torch.int32)
        slots = torch.ones(logical.shape, dtype=torch.int32)
        return logical, requests, slots, slots, slots

    monkeypatch.setattr(metadata_module, "qwen4_exp_qsa_prepare_metadata", prepare)
    ctx = SimpleNamespace(
        attn_backend=root, bs=2, num_extends=1, forward_mode=ForwardMode.MIXED
    )
    kwargs = dict(
        compressed_token_page_size=256,
        recent_page_size=64,
        compress_ratio=4,
        reset_draft_tags=None,
        accepted_seq_lens=None,
    )
    layout = qsa_forward_layout(ctx, 7, **kwargs)
    root.advance_draft_forward_metadata(torch.tensor([8, 10], dtype=torch.int32))
    assert layout.seq_lens.tolist() == [8, 10]
    assert layout.logical_positions.tolist() == [5, 6, 7, 8, 9, 10, 11]
    assert qsa_forward_layout(ctx, 7, **kwargs) is layout
    assert len(launches) == 1
    # Eagle starts each model invocation with fresh row geometry while carrying
    # forward the selected slots. The narrowed decode has one query per request.
    topk = torch.tensor([[1], [2]])
    root.sparse_topk.decode = topk
    root.sparse_topk.qsa_metadata = None
    ctx.forward_mode = ForwardMode.DECODE
    next_layout = qsa_forward_layout(ctx, 2, **kwargs)
    assert next_layout.logical_positions.tolist() == [7, 9]
    assert root.sparse_topk.decode is topk
    root.update_draft_forward_metadata(torch.tensor([9, 11], dtype=torch.int32))
    assert next_layout.seq_lens.tolist() == [9, 11]
    root.fill_block_decode_seq_lens(2, torch.tensor([2, 9999], dtype=torch.int32))
    assert next_layout.seq_lens.tolist() == [4, 1024]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_qsa_draft_layout_masks_the_rows_past_the_accepted_frontier() -> None:
    """A draft's first step lays out the target's verify window and writes the
    rows under each request's accepted frontier; publishing the frontier
    afterwards changes neither."""
    pool = _qsa_pool(device="cuda", layer_offset=0)
    backend, indexer = _root_with_indexer(
        _qsa_config(max_bs=4, is_draft=True, device="cuda"), pool
    )
    backend.init_cuda_graph_state(4)
    # The verify window: 4 rows per request ending at valid_cache_len + 4.
    seq_lens = torch.tensor([8, 12], dtype=torch.int32, device="cuda")
    backend.refresh_decode_metadata(
        2,
        2,
        torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables={
            gid: torch.tensor([[1], [2]], dtype=torch.int32, device="cuda")
            for gid in pool.paged_group_ids
        },
        num_extends=0,
        for_graph_replay=False,
    )
    ctx = SimpleNamespace(
        bs=2, num_extends=0, forward_mode=ForwardMode.DECODE, attn_backend=backend
    )
    # Request 0 accepted 2 of its 4 rows, request 1 all 4.
    frontier = torch.tensor([6, 12], dtype=torch.int32, device="cuda")
    kwargs = dict(
        compressed_token_page_size=256,
        recent_page_size=64,
        compress_ratio=4,
        reset_draft_tags=None,
    )

    layout = qsa_forward_layout(ctx, 8, **kwargs, accepted_seq_lens=frontier)

    assert layout.logical_positions.tolist() == [4, 5, 6, 7, 8, 9, 10, 11]
    assert (layout.recent_locs > 0).all()
    expected = [True, True, False, False, True, True, True, True]
    assert layout.accepted_write_mask.tolist() == expected
    backend.advance_draft_forward_metadata(frontier)
    assert layout.seq_lens.tolist() == [6, 12]
    assert qsa_forward_layout(ctx, 8, **kwargs, accepted_seq_lens=frontier) is layout
    assert layout.accepted_write_mask.tolist() == expected
    # A forward that does not narrow cannot reuse a draft first step's rows.
    with pytest.raises(RuntimeError, match="write mask"):
        qsa_forward_layout(ctx, 8, **kwargs, accepted_seq_lens=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_qsa_split_key_writes_in_padded_tiles_match_one_write() -> None:
    """Split-round index keys written tile by tile leave the caches one write leaves."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.layers.attention.qsa.indexer import QSAIndexer
    from tokenspeed.runtime.layers.rotary_embedding import get_rope

    device = "cuda"
    torch.manual_seed(0)
    config = PretrainedConfig(
        hidden_size=16,
        rms_norm_eps=1e-6,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    rotary = get_rope(8, rotary_dim=8, max_position=64, base=10000)
    # BF16 keys, as the model's projection gives them and the raw cache stores them.
    indexer = QSAIndexer(
        config, layer_id=1, quant_config=None, prefix="indexer", rotary_emb=rotary
    ).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        indexer.index_qk_proj.weight.normal_()
    pool = _qsa_pool(device=device, layer_offset=0)
    # Two requests on pages 1 and 2, at positions 0..6 and 0..5.
    logical = torch.cat((torch.arange(7), torch.arange(6))).to(device)
    requests = torch.tensor([0] * 7 + [1] * 6, device=device, dtype=torch.int32)
    pages = requests + 1
    locations = (
        logical,
        requests,
        (256 * pages + logical).to(torch.int64),
        (64 * pages + logical).to(torch.int64),
    )
    hidden = torch.randn(logical.shape[0], 16, device=device, dtype=torch.bfloat16)

    def write(tile: int) -> list[torch.Tensor]:
        for cache in indexer.cache_fields(pool):
            cache.zero_()
        rows = hidden.shape[0]
        with torch.inference_mode():
            for start in range(0, rows, tile):
                n = min(tile, rows - start)
                # As the drafter stages a tile: padded rows are zero, locations too.
                staged = []
                for source in (hidden, logical, *locations):
                    buf = source.new_zeros((tile, *source.shape[1:]))
                    buf[:n] = source[start : start + n]
                    staged.append(buf)
                indexer.write_split_keys(staged[0], staged[1], tuple(staged[2:]), pool)
        return [cache.clone() for cache in indexer.cache_fields(pool)]

    whole = write(hidden.shape[0])
    # Request 1's first compression group spans the second and third tiles.
    tiled = write(4)
    for name, one, tiles in zip(
        ("raw", "compressed", "rope"), whole, tiled, strict=True
    ):
        assert torch.equal(one, tiles), (name, (one != tiles).nonzero().tolist())
    raw, compressed, _ = whole
    assert compressed[1, 0].any() and compressed[2, 0].any()
    assert raw[1].any() and raw[2].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_qsa_indexer_replays_inline_over_prepared_rows(monkeypatch) -> None:
    """One inline-recorded indexer capture replays live batches of one to four
    requests, matching the eager forward's selected slots and index caches."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.breakable_cuda_graph import (
        BreakableCapture,
        active_forward,
    )
    from tokenspeed.runtime.layers.attention.qsa.indexer import QSAIndexer
    from tokenspeed.runtime.layers.rotary_embedding import get_rope

    device, bucket, slots = "cuda", 32, 4
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=128,
        attn_tp_size=1,
        cache_layer_types=(),
        sliding_window_tokens=None,
    )
    config = replace(
        _qsa_config(max_bs=slots, is_draft=False, device=device), components=(spec,)
    )
    pool = make_qsa_pool_for_layers(
        device=device,
        layer_ids=(1,),
        field_layer_offset=0,
        num_layers=2,
        num_lcm_blocks=8,
        kv_head_dim=128,
        enable_memory_saver=False,
    )
    root, indexer = _root_with_indexer(config, pool)
    root.init_cuda_graph_state(slots)
    root.init_prefill_graph_state(bucket, slots)
    if not indexer.admits_prefill_graph(bucket, slots, ForwardMode.EXTEND):
        pytest.skip("the selected QSA kernels do not read their bounds on device")
    # The router's full-attention table: one stable stack, as its group view.
    full_table = torch.zeros((slots, 4), dtype=torch.int32, device=device)
    monkeypatch.setattr(
        indexer.full_attn_backend,
        "group_view",
        lambda group_id, bs: SimpleNamespace(
            page_table=full_table[:bs], kernel_page_size=256
        ),
    )
    torch.manual_seed(0)
    model_config = PretrainedConfig(
        hidden_size=16,
        rms_norm_eps=1e-6,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    rotary = get_rope(8, rotary_dim=8, max_position=1024, base=10000)
    layer = QSAIndexer(
        model_config, layer_id=1, quant_config=None, prefix="indexer", rotary_emb=rotary
    ).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.index_qk_proj.weight.normal_()

    def begin(batch):
        """Scheduler metadata of ``(prefix, new tokens)`` requests, page 1 + r."""
        bs = len(batch)
        prefixes = torch.tensor([p for p, _ in batch], dtype=torch.int32)
        lengths = torch.tensor([n for _, n in batch], dtype=torch.int32)
        pages = torch.arange(1, bs + 1, dtype=torch.int32).unsqueeze(1)
        full_table.zero_()
        full_table[:bs, 0] = pages[:, 0]
        root.sparse_topk.clear()
        indexer.init_forward_metadata(
            bs,
            bs,
            torch.arange(bs, device=device),
            (prefixes + lengths).to(device),
            ForwardMode.EXTEND,
            block_tables={
                gid: pages.to(device)
                for gid in (QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP)
            },
            extend_seq_lens=lengths.to(device),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=prefixes.to(device),
            extend_prefix_lens_cpu=prefixes,
            extend_replay_lens_cpu=torch.zeros_like(prefixes),
            extend_prompt_lens_cpu=prefixes + lengths,
            extend_with_prefix=bool(prefixes.any()),
            query_shard=None,
        )
        positions = torch.cat([torch.arange(p, p + n) for p, n in batch])
        return (
            SimpleNamespace(
                attn_backend=root,
                token_to_kv_pool=pool,
                bs=bs,
                num_extends=bs,
                forward_mode=ForwardMode.EXTEND,
                draft_narrowing=None,
            ),
            positions.to(device),
        )

    def caches():
        return [cache.clone() for cache in layer.cache_fields(pool)]

    def reset():
        for cache in layer.cache_fields(pool):
            cache.zero_()

    static_hidden = torch.zeros((bucket, 16), device=device, dtype=torch.bfloat16)
    static_positions = torch.zeros(bucket, dtype=torch.int64, device=device)
    dummy, _ = begin([(0, bucket // slots)] * slots)
    with torch.inference_mode():
        assert indexer.prepare_prefill_metadata(
            bucket, slots, ForwardMode.EXTEND, capture=True
        )
        layer(static_hidden, static_positions, dummy)
        torch.cuda.synchronize()
        graph = BreakableCapture(
            memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cuda")
        )
        with active_forward(dummy), graph:
            selected = layer(static_hidden, static_positions, dummy)
    assert graph.num_segments == 1  # no break: the indexer is recorded inline

    for batch in ([(0, 30)], [(5, 1), (700, 13), (0, 3), (64, 9)]):
        live = sum(n for _, n in batch)
        hidden = torch.randn((live, 16), device=device, dtype=torch.bfloat16)
        ctx, positions = begin(batch)
        reset()
        with torch.inference_mode():
            expected = layer(hidden, positions, ctx).clone()
        expected_caches = caches()
        ctx, positions = begin(batch)
        assert indexer.prepare_prefill_metadata(
            bucket, slots, ForwardMode.EXTEND, capture=False
        )
        static_hidden[:live].copy_(hidden)
        static_positions[:live].copy_(positions)
        reset()
        with active_forward(ctx):
            graph.replay()
        torch.cuda.synchronize()
        # A selection is a set of slots per row.
        assert torch.equal(
            selected[:live].sort(dim=1).values, expected.sort(dim=1).values
        )
        assert bool((selected[live:] <= 0).all())
        for name, actual, reference in zip(
            ("raw", "compressed", "rope"), caches(), expected_caches, strict=True
        ):
            assert torch.equal(actual, reference), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_qsa_attends_inline_over_a_padded_eager_forward() -> None:
    """A padded eager forward on a captured shape runs QSA inline over the
    bucket's rows: live rows match the unpadded forward, padding rows are zero."""
    from tokenspeed_kernel.selection import kernel_override
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.breakable_cuda_graph import eager_padded_forward
    from tokenspeed.runtime.layers.attention.qsa.indexer import QSAIndexer
    from tokenspeed.runtime.layers.paged_attention import PagedAttention
    from tokenspeed.runtime.layers.rotary_embedding import get_rope

    device, bucket, slots, heads, head_dim = "cuda", 32, 4, 2, 128
    spec = MHAConfig(
        backend_name="mha",
        num_attention_heads=heads,
        num_kv_heads=1,
        head_dim=head_dim,
        attn_tp_size=1,
        cache_layer_types=(),
        sliding_window_tokens=None,
    )
    config = replace(
        _qsa_config(max_bs=slots, is_draft=False, device=device), components=(spec,)
    )
    pool = make_qsa_pool_for_layers(
        device=device,
        layer_ids=(1,),
        field_layer_offset=0,
        num_layers=2,
        num_lcm_blocks=8,
        kv_head_dim=head_dim,
        enable_memory_saver=False,
    )
    root, indexer = _root_with_indexer(config, pool)
    root.init_cuda_graph_state(slots)
    root.init_prefill_graph_state(bucket, slots)
    if not indexer.admits_prefill_graph(bucket, slots, ForwardMode.EXTEND):
        pytest.skip("the selected QSA kernels do not read their bounds on device")
    torch.manual_seed(0)
    model_config = PretrainedConfig(
        hidden_size=16,
        rms_norm_eps=1e-6,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    rotary = get_rope(8, rotary_dim=8, max_position=1024, base=10000)
    layer = QSAIndexer(
        model_config, layer_id=1, quant_config=None, prefix="indexer", rotary_emb=rotary
    ).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.index_qk_proj.weight.normal_()
    attention = PagedAttention(
        heads, head_dim, head_dim**-0.5, 1, 1, rotary_emb=None, qk_norm=None
    )
    attention.bind_cache_group(FULL_ATTENTION)
    for cache in pool.get_kv_buffer(1):
        cache.copy_(torch.randn(cache.shape, device=device).bfloat16() * 0.25)

    def begin(batch):
        """Scheduler metadata of ``(prefix, new tokens)`` requests, page 1 + r."""
        bs = len(batch)
        prefixes = torch.tensor([p for p, _ in batch], dtype=torch.int32)
        lengths = torch.tensor([n for _, n in batch], dtype=torch.int32)
        pages = torch.arange(1, bs + 1, dtype=torch.int32).unsqueeze(1)
        root.sparse_topk.clear()
        root.init_forward_metadata(
            bs,
            bs,
            torch.arange(bs, device=device),
            (prefixes + lengths).to(device),
            ForwardMode.EXTEND,
            block_tables={
                gid: pages.to(device)
                for gid in (
                    FULL_ATTENTION,
                    QWEN4_EXP_QSA_CACHE_GROUP,
                    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
                )
            },
            extend_seq_lens=lengths.to(device),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=prefixes.to(device),
            extend_prefix_lens_cpu=prefixes,
            extend_replay_lens_cpu=torch.zeros_like(prefixes),
            extend_prompt_lens_cpu=prefixes + lengths,
            extend_with_prefix=bool(prefixes.any()),
            query_shard=None,
            block_tables_cpu={},
        )
        positions = torch.cat([torch.arange(p, p + n) for p, n in batch])
        return (
            SimpleNamespace(
                attn_backend=root,
                token_to_kv_pool=pool,
                bs=bs,
                num_extends=bs,
                forward_mode=ForwardMode.EXTEND,
                draft_narrowing=None,
            ),
            positions.to(device),
        )

    def reset():
        for cache in layer.cache_fields(pool):
            cache.zero_()

    def padded(rows: torch.Tensor) -> torch.Tensor:
        tail = rows.new_zeros((bucket - rows.shape[0], *rows.shape[1:]))
        return torch.cat((rows, tail))

    # The test pool's K/V rows are not 16-byte aligned, which the gfx950
    # kernel needs: attend with the portable kernel on every platform.
    with (
        torch.inference_mode(),
        kernel_override(
            "attention", "qsa_sparse_attention", "triton_qsa_sparse_attention"
        ),
    ):
        begin([(0, bucket // slots)] * slots)
        # A startup capture retains the shape. Later forwards refresh its rows.
        assert indexer.prepare_prefill_metadata(
            bucket, slots, ForwardMode.EXTEND, capture=True
        )
        for batch in ([(0, 30)], [(5, 1), (100, 13), (0, 3), (64, 9)]):
            live = sum(n for _, n in batch)
            hidden = torch.randn((live, 16), device=device, dtype=torch.bfloat16)
            q = torch.randn(
                (live, heads * head_dim), device=device, dtype=torch.bfloat16
            )
            gate = torch.randn(
                (live, heads, head_dim), device=device, dtype=torch.bfloat16
            )
            ctx, positions = begin(batch)
            reset()
            assert not root.attention_is_capture_ready(attention, ForwardMode.EXTEND)
            expected = attention.attend(
                q,
                None,
                None,
                ctx,
                topk_indices=layer(hidden, positions, ctx),
                sigmoid_output_gate=gate,
            ).clone()
            ctx, positions = begin(batch)
            assert indexer.prepare_prefill_metadata(
                bucket, slots, ForwardMode.EXTEND, capture=False
            )
            assert root.attention_is_capture_ready(attention, ForwardMode.EXTEND)
            reset()
            with eager_padded_forward(live, bucket):
                selected = layer(padded(hidden), padded(positions), ctx)
                output = attention.attend(
                    padded(q),
                    None,
                    None,
                    ctx,
                    topk_indices=selected,
                    sigmoid_output_gate=padded(gate),
                )
            assert selected.shape[0] == bucket
            assert expected.any()
            assert torch.equal(output[:live], expected)
            assert not output[live:].any()


def _check_qsa_dual_graph_runner(monkeypatch, *, enable_memory_saver: bool) -> None:
    from tokenspeed_kernel import workspace
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
    from tokenspeed.runtime.layers.attention.qsa.indexer import QSAIndexer
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.triton import (
        CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER,
        TritonSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=enable_memory_saver, device="cuda")
    if enable_memory_saver:
        workspace.register_workspace_region(lambda: saver.named_region("workspace"))
        workspace.set_zeroed_state_region(lambda: saver.named_region("workspace"))
    with saver.named_region("attention_state"):
        root, backend = _dual_graph_indexer(
            monkeypatch,
            device="cuda",
            num_lcm_blocks=512,
            enable_memory_saver=enable_memory_saver,
        )
        model_config = PretrainedConfig(
            hidden_size=640,
            rms_norm_eps=1e-6,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
        )
        indexer = QSAIndexer(
            model_config,
            layer_id=1,
            quant_config=None,
            prefix="indexer",
            rotary_emb=SimpleNamespace(rotary_dim=128),
        )
        query = torch.randn(384, 4, 128, device="cuda", dtype=torch.bfloat16)
        keys = torch.randn(512 + 1, 64, 1, 128, device="cuda", dtype=query.dtype)
    contexts = {}

    def forward(*, bs, ctx, sampling_info):
        del bs, sampling_info
        contexts["ctx"] = ctx
        layout = qsa_forward_layout(
            ctx,
            query.shape[0],
            compressed_token_page_size=256,
            recent_page_size=64,
            compress_ratio=4,
            reset_draft_tags=None,
            accepted_seq_lens=None,
        )
        selected_slots = indexer._select(
            query,
            layout.logical_positions,
            layout.request_indices,
            layout.qsa_page_table,
            layout.full_page_table,
            keys,
            full_page_size=layout.full_kernel_page_size,
            complete_blocks=layout.complete_blocks,
            queries_per_request=layout.queries_per_request,
            defer_slots=False,
            live_page_counts=backend.page_counts_for_topk(
                ctx, query.shape[0], layout.queries_per_request
            ),
            backend=backend,
        ).selected_slots
        return (selected_slots,)

    config = ModelExecutorConfig(
        max_req_pool_size=96,
        requires_forward_coordination=False,
        output_length=4,
        enforce_eager=False,
        prefix_granularity=256,
        max_num_seqs=96,
        chunked_prefill_size=4096,
        input_vocab_size=32,
        vocab_size=32,
        context_len=131072,
        physical_context_len=131072,
        device="cuda",
        gpu_id=0,
        global_rank=0,
        cudagraph_capture_sizes=[96],
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=96,
        model_is_mrope=False,
        autotune_cache_key=None,
        prefill_only=False,
        full_vocab_top_k=0,
        input_logprob_chunk_tokens=1024,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        enable_speculative_sampling=False,
        enable_dp_local_cuda_graph=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=enable_memory_saver,
        spec_algo="MTP",
        spec_num_steps=3,
        spec_num_tokens=4,
        grammar_backend="none",
        acl_graph_memory_policy="discard",
    )
    with saver.named_region("runtime_states"):
        sampler = TritonSamplingBackend(
            SamplingBackendConfig(
                synthetic_acceptance_length=None,
                enable_speculative_sampling=False,
                sampling_stream="batch",
                logprob_order="torch",
                max_bs=96,
                max_draft_tokens_per_req=4,
                max_req_pool_size=96,
                vocab_size=32,
                device="cuda",
                enable_packed_verify=False,
            )
        )
    with saver.named_region("executor_inputs"):
        input_buffers = InputBuffers(
            max_bs=96,
            max_num_tokens=384,
            state_write_padding_pool_index=97,
        )
    runner = ForwardStepRunner(
        forward_func=forward,
        attn_backend=root,
        token_to_kv_pool=backend.cache_pool,
        input_buffers=input_buffers,
        config=config,
        sampling_backend=sampler,
    )
    monkeypatch.setattr(runner, "_capture_barrier", lambda: None)
    sampler_variants = sampler.cuda_graph_capture_variants(4)
    assert [
        (plan.graph_variant, plan.sampler_variant)
        for plan in runner._cuda_graph_capture_plans(96)
    ] == [
        (f"{sampler_variant}{attention_suffix}", sampler_variant)
        for sampler_variant in sampler_variants
        for attention_suffix in ("", ":qsa_logits")
    ]
    for plan in runner._cuda_graph_capture_plans(96):
        runner.graphs[plan.graph_key] = runner._capture_one(
            plan, observer=nullcontext()
        )

    sampler.prepare_step(
        admission_ids=list(range(1, 97)),
        request_pool_indices=list(range(96)),
        sampling_params_list=[SamplingParams(seed=index) for index in range(96)],
        num_tokens_per_req=4,
    )
    sampler_prefix = CUDA_GRAPH_VARIANT_TRITON_VERIFY_NO_FILTER
    tables = runner.placeholder_block_tables(96)
    for table in tables.values():
        columns = torch.arange(table.shape[1], device="cuda")
        rows = torch.arange(96, device="cuda")[:, None] * table.shape[1]
        table.copy_(((rows + columns) % 512 + 1).to(torch.int32))
    del columns, rows

    def check_output(output: torch.Tensor, actual_bs: int) -> None:
        layout = qsa_forward_layout(
            contexts["ctx"],
            query.shape[0],
            compressed_token_page_size=256,
            recent_page_size=64,
            compress_ratio=4,
            reset_draft_tags=None,
            accepted_seq_lens=None,
        )
        flat_keys = keys.view(-1, keys.shape[-1])
        offsets = torch.arange(4, device="cuda")
        for request in range(actual_bs):
            rows = slice(4 * request, 4 * request + 4)
            complete_blocks = layout.complete_blocks[rows]
            blocks = torch.arange(int(complete_blocks.max()), device="cuda")
            key_pages = layout.qsa_page_table[request, blocks // 64].to(torch.int64)
            block_keys = flat_keys[key_pages * 64 + blocks % 64].float()
            scores = (
                (query[rows].float() @ block_keys.transpose(0, 1))
                .clamp_min(0)
                .sum(dim=1)
            )
            scores = scores.masked_fill(
                blocks[None, :] >= complete_blocks[:, None], -torch.inf
            )
            expected_blocks = scores.topk(512, dim=1).indices
            expected_tokens = (expected_blocks[..., None] * 4 + offsets).flatten(1)
            full_table = layout.full_page_table[request].to(torch.int64)
            expected_slots = (
                full_table[expected_tokens // 64] * 64 + expected_tokens % 64
            )
            row_positions = layout.logical_positions[rows, None]
            suffix = layout.complete_blocks[rows, None] * 4 + offsets[:3]
            suffix_valid = suffix <= row_positions
            suffix = torch.minimum(suffix, row_positions)
            suffix_slots = full_table[suffix // 64] * 64 + suffix % 64
            suffix_slots = suffix_slots.masked_fill(~suffix_valid, -1)
            expected_slots = torch.cat((expected_slots, suffix_slots), dim=1)
            actual = output[rows].to(torch.int64)
            assert (actual[:, :2048] >= 0).all()
            actual_block_slots = actual[:, :2048].reshape(4, 512, 4)
            torch.testing.assert_close(
                actual_block_slots,
                actual_block_slots[:, :, :1] + offsets,
                atol=0,
                rtol=0,
            )
            block_starts = blocks * 4
            candidate_slots = full_table[block_starts // 64] * 64 + block_starts % 64
            ordered_slots, block_order = candidate_slots.sort()
            slot_positions = torch.searchsorted(
                ordered_slots, actual_block_slots[:, :, 0].contiguous()
            )
            slot_positions.clamp_(max=len(blocks) - 1)
            torch.testing.assert_close(
                ordered_slots[slot_positions],
                actual_block_slots[:, :, 0],
                atol=0,
                rtol=0,
            )
            actual_blocks = block_order[slot_positions]
            torch.testing.assert_close(
                actual_blocks.sort(1).values,
                expected_blocks.sort(1).values,
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                actual.sort(1).values, expected_slots.sort(1).values, atol=0, rtol=0
            )

    with saver.named_region("executor_inputs"):
        seq_lens = torch.full((96,), 4, device="cuda", dtype=torch.int32)
    persistent_tensors = (
        query,
        keys,
        backend._seq_lens,
        backend._tables.table(QWEN4_EXP_QSA_CACHE_GROUP, 96),
        input_buffers.seq_lens_buf,
        sampler._seed_pool,
    )
    addresses = tuple(tensor.data_ptr() for tensor in persistent_tensors)
    for cycle in range(3 if enable_memory_saver else 1):
        for page_counts, variant in (
            ((512,) * 96, sampler_prefix),
            ((60, 60), f"{sampler_prefix}:qsa_logits"),
            ((512, 60), f"{sampler_prefix}:qsa_logits"),
            ((512,) * 96, sampler_prefix),
        ):
            monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", "auto")
            actual_bs = len(page_counts)
            seq_lens[actual_bs:] = 4
            seq_lens[:actual_bs] = torch.tensor(
                [pages * 256 for pages in page_counts],
                device="cuda",
                dtype=torch.int32,
            )
            runner._prepare_decode_metadata(
                96,
                actual_bs,
                runner.input_buffers.req_pool_indices_buf,
                seq_lens,
                ForwardMode.DECODE,
                use_graph=True,
                settle=lambda: None,
                block_tables=BatchBlockTables(
                    tables,
                    {
                        QWEN4_EXP_QSA_CACHE_GROUP: np.array(
                            [[0, count] for count in page_counts], dtype=np.int32
                        )
                    },
                ),
            )
            graph_key = runner._cuda_graph_key(96)
            assert graph_key == (variant, 96)
            captured = runner.graphs[graph_key]
            output = captured.outputs[0][: 4 * actual_bs]
            output.fill_(-2)
            captured.graph.replay()
            with saver.named_region("runtime_states"):
                check_output(output, actual_bs)
        if enable_memory_saver:
            root.sparse_topk.clear_qsa()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume()
            assert (
                tuple(tensor.data_ptr() for tensor in persistent_tensors) == addresses
            )
            print(f"QSA dual-graph release/resume cycle {cycle + 1} passed", flush=True)

    runner.release_graphs()
    if enable_memory_saver:
        workspace.register_workspace_region(None)
        workspace.set_zeroed_state_region(nullcontext)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability() != (10, 7),
    reason="requires the SM107 four-query dual-graph policy",
)
def test_qsa_runner_captures_and_replays_both_topk_graphs(monkeypatch) -> None:
    _check_qsa_dual_graph_runner(monkeypatch, enable_memory_saver=False)


def _check_qsa_dual_graph_memory_release() -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        _check_qsa_dual_graph_runner(monkeypatch, enable_memory_saver=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability() != (10, 7),
    reason="requires the SM107 four-query dual-graph policy",
)
def test_qsa_dual_graph_memory_release() -> None:
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_qsa_backend import "
                "_check_qsa_dual_graph_memory_release; "
                "_check_qsa_dual_graph_memory_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
