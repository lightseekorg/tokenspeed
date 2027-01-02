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

"""Runtime tests for DSV4.1 indexer overlap, deferred candidates, and memory."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.test_deepseek_v41_cache import R1
from test.runtime.test_deepseek_v41_engram import _mapping as _engram_mapping
from test.runtime.test_deepseek_v41_fused_decode import (
    _assert_bitwise,
    _index_source_attention,
    _load_decode_projections,
    _load_indexer_q_projection,
    _real_backend,
    _require_fused_cuda,
    _seed_ratio2_cache,
    _supported_config,
)
from test.runtime.test_deepseek_v41_model import (
    _Backend,
    _config,
    _ctx,
    _DenseFFN,
    _initialize,
    _mapping,
    _quant,
)

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.platform import current_platform
from torch.profiler import ProfilerActivity, profile

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.models import deepseek_v41 as v41
from tokenspeed.runtime.models.deepseek_v41 import (
    DeepseekV41Attention,
    DeepseekV41Model,
    v41_mxfp8_config,
)
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.env import global_server_args_dict

register_cuda_ci(est_time=60, suite="runtime-1gpu")

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="requires a Blackwell GPU",
)


def _ordinary_bytes() -> int:
    """Return bytes held by ordinary Torch CUDA allocator segments."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def _profile_cuda_kernels(fn: Callable[[], None]) -> list[dict[str, object]]:
    """Run ``fn`` under CUDA profiling and return kernel trace events.

    Args:
        fn: Zero-argument callable launching CUDA work to trace.

    Returns:
        List of Chrome trace event dictionaries with ``cat == "kernel"``.
    """
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json") as trace_file:
        prof.export_chrome_trace(trace_file.name)
        with open(trace_file.name, encoding="utf-8") as handle:
            trace = json.load(handle)
    return [event for event in trace["traceEvents"] if event.get("cat") == "kernel"]


class _DecodeBackend(_Backend):
    """CPU backend recording decode geometry and global selection ordering."""

    def __init__(self, positions: torch.Tensor, requests: torch.Tensor) -> None:
        super().__init__(positions, requests)
        self.events: list[tuple[str, int | None]] = []

    def begin_indexer_forward(self) -> None:
        """Record start of an indexer forward pass."""
        self.events.append(("begin_forward", None))

    def begin_indexer_stage(self) -> None:
        """Record start of an encoder/narrowing/decoder stage."""
        self.events.append(("begin_stage", None))

    def end_indexer_forward(self) -> None:
        """Record end of an indexer forward pass."""
        self.events.append(("end_forward", None))

    def indexer_needs_scores(
        self, layer_id: int, positions: torch.Tensor, requests: torch.Tensor, mode
    ) -> bool:
        """Request indexer projections on every decode index-source layer."""
        del layer_id, positions, requests, mode
        return True

    def prepare_decode_index_geometry(self, mode, *, index_heads: int) -> None:
        """Record Full-source decode geometry preparation."""
        del mode, index_heads
        self.events.append(("decode_geometry", None))

    def prepare_reindex_index_geometry(self, mode, *, index_heads: int) -> None:
        """Record Reindex sparse-geometry preparation."""
        del mode, index_heads
        self.events.append(("reindex_geometry", None))

    def prepare_global_selection(
        self,
        layer_id: int,
        index_q: torch.Tensor,
        index_weights: torch.Tensor,
        positions: torch.Tensor,
        requests: torch.Tensor,
        mode,
        index_group,
        *,
        projected_partition=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Record a decode index-source selection and verify finite inputs."""
        del positions, requests, mode, index_group, projected_partition
        assert torch.isfinite(index_q).all()
        assert torch.isfinite(index_weights).all()
        self.events.append(("select", layer_id))
        n = index_q.shape[0]
        return (
            torch.zeros((n, 4), dtype=torch.int32),
            torch.full((n,), 4, dtype=torch.int32),
        )


@torch.inference_mode()
def test_v41_cpu_sparse_reindex_and_candidate_source_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CPU decode preserves outputs and cleans deferred event state."""
    torch.manual_seed(59)
    monkeypatch.setattr(v41, "DeepseekV41MoE", _DenseFFN)
    cfg = _config()
    mapping = _mapping(0, 1, 1)
    model = DeepseekV41Model(cfg, mapping, None, "model", host_table=False)
    _initialize(model)

    source_attn = model.layers[cfg.candidate_source_layer_id].attn
    reindex_attn = model.layers[24].attn
    assert source_attn._deferred_candidate_events is None
    assert reindex_attn._deferred_candidate_events is None
    assert reindex_attn.is_index_source and not reindex_attn.is_kv_source

    tokens = 2
    input_ids = torch.tensor([1, 2], dtype=torch.int64)
    positions = torch.tensor([10, 20], dtype=torch.int64)
    requests = torch.tensor([0, 1], dtype=torch.int64)
    backend = _DecodeBackend(positions, requests)
    engram_hashes = torch.zeros(
        (tokens, len(cfg.engram_layer_ids), 6), dtype=torch.int64
    )
    engram_mask = torch.ones((tokens,), dtype=torch.bool)
    ctx = _ctx(backend, tokens, ForwardMode.DECODE)

    out, captured = model(
        input_ids,
        positions,
        ctx,
        None,
        None,
        engram_hash_ids=engram_hashes,
        engram_token_mask=engram_mask,
        image_mask=None,
    )
    assert out.shape == (tokens, cfg.hidden_size)
    assert captured is None
    assert source_attn._deferred_candidate_events is None
    select_layers = [layer_id for kind, layer_id in backend.events if kind == "select"]
    assert select_layers == list(cfg.index_source_layer_ids)
    l20_pos = backend.events.index(("select", 20))
    reindex_geom_pos = backend.events.index(("reindex_geometry", None))
    l24_pos = backend.events.index(("select", 24))
    assert l20_pos < reindex_geom_pos < l24_pos

    # Confirm the finally block clears _deferred_candidate_events on failure.
    def _fail_narrowing(*args, **kwargs):
        assert source_attn._deferred_candidate_events is not None
        raise RuntimeError("injected narrowing failure")

    monkeypatch.setattr(model, "narrowing_forward", _fail_narrowing)
    with pytest.raises(RuntimeError, match="injected narrowing failure"):
        model(
            input_ids,
            positions,
            ctx,
            None,
            None,
            engram_hash_ids=engram_hashes,
            engram_token_mask=engram_mask,
            image_mask=None,
        )
    assert source_attn._deferred_candidate_events is None


@requires_blackwell
@torch.inference_mode()
def test_v41_sparse_reindex_early_weights_proj_matches_serial_in_graph() -> None:
    """Verify early aux_stream weights_proj on Reindex is bitwise exact."""
    _require_fused_cuda()
    torch.manual_seed(141)
    cfg = _supported_config()
    cfg.index_head_dim = 128
    cfg.index_n_heads = 32
    # Keep index_topk=4 below the 16-row candidate pool (candidate_topk=2 x 8)
    # so Reindex actively scores candidates with weights_proj rather than
    # skipping scoring when the pool fits topk.
    cfg.index_topk = 4
    mapping = _engram_mapping(0, 1, 1)
    quant = v41_mxfp8_config(_quant())

    # Layer 24 is a sparse Reindex layer (index source, not a KV source).
    with torch.device("cuda"):
        attn = DeepseekV41Attention(
            cfg,
            mapping,
            24,
            cfg.candidate_source_layer_id,
            quant,
            "layers.24.attn",
            aux_stream=None,
        )
    _initialize(attn)
    _load_decode_projections(attn, seed=401)
    attn.prepare_fused_decode()

    backend, tables = _real_backend(max_bs=2, index_topk=cfg.index_topk)
    backend.cache_pool.arena.buffer.zero_()
    # Populate ratio-1 owner (layer 20) global & index caches so L24 reads
    # live keys and candidates.
    rows_r1 = tables[R1].shape[1] * 64
    logical = torch.arange(rows_r1, device="cuda")
    for req in range(2):
        slots = tables[R1][req, logical // 64].long() * 64 + logical % 64
        dsv41.cache_scatter(
            torch.randn(rows_r1, 128, dtype=torch.bfloat16, device="cuda"),
            backend.cache_pool.index_k(20),
            slots,
            backend.index_format,
        )
        dsv41.cache_scatter(
            torch.randn(rows_r1, 512, dtype=torch.bfloat16, device="cuda"),
            backend.cache_pool.global_kv(20),
            slots,
            backend.global_format,
        )

    backend.refresh_decode_metadata(
        2,
        2,
        torch.tensor([0, 1], device="cuda"),
        torch.tensor([80, 64], dtype=torch.int32, device="cuda"),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    q_seed = torch.randn((2, 32, 128), dtype=torch.bfloat16, device="cuda")
    w_seed = torch.randn((2, 32), dtype=torch.bfloat16, device="cuda")
    hidden = torch.randn((2, cfg.hidden_size), dtype=torch.bfloat16, device="cuda")
    ctx = _ctx(backend, 2, ForwardMode.DECODE)

    backend.begin_indexer_forward()
    try:
        backend.select_global(
            20,
            q_seed,
            w_seed,
            meta.positions,
            meta.request_indices,
            ForwardMode.DECODE,
            None,
            query_shard=None,
        )
    finally:
        backend.end_indexer_forward()

    def _run_l24() -> tuple[torch.Tensor, torch.Tensor]:
        backend.begin_indexer_forward()
        try:
            out = attn(meta.positions, hidden, ctx, reduce_output=False)
            record = backend.sparse_topk.decode
            assert record is not None
            return out, record.logical_rows.clone()
        finally:
            backend.end_indexer_forward()

    expected, expected_rows = _run_l24()

    attn.stream_fork = StreamFork(torch.cuda.Stream())
    actual, actual_rows = _run_l24()
    _assert_bitwise(actual, expected)
    torch.testing.assert_close(actual_rows, expected_rows, rtol=0, atol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, captured_rows = _run_l24()
    hidden.normal_()
    attn.stream_fork = StreamFork(None)
    expected_replay, expected_replay_rows = _run_l24()
    graph.replay()
    _assert_bitwise(captured, expected_replay)
    torch.testing.assert_close(captured_rows, expected_replay_rows, rtol=0, atol=0)

    # Confirm the selection actually depends on weights_proj by flipping weight
    # signs and verifying the top-4 picks out of the 16-row pool change.
    attn.indexer.weights_proj.weight.neg_()
    try:
        _, flipped_rows = _run_l24()
    finally:
        attn.indexer.weights_proj.weight.neg_()
    assert not torch.equal(flipped_rows, expected_replay_rows)


@requires_blackwell
@torch.inference_mode()
def test_v41_l20_deferred_candidates_handoff_to_l24_in_graph() -> None:
    """Verify deferred L20 candidate extraction feeds L24 cleanly in a graph."""
    _require_fused_cuda()
    torch.manual_seed(247)
    cfg = _supported_config()
    cfg.index_head_dim = 128
    cfg.index_n_heads = 32
    cfg.index_topk = 512
    mapping = _engram_mapping(0, 1, 1)
    quant = v41_mxfp8_config(_quant())
    aux_stream = torch.cuda.Stream()

    with torch.device("cuda"):
        l20 = DeepseekV41Attention(
            cfg,
            mapping,
            20,
            cfg.candidate_source_layer_id,
            quant,
            "layers.20.attn",
            aux_stream=aux_stream,
        )
        l24 = DeepseekV41Attention(
            cfg,
            mapping,
            24,
            cfg.candidate_source_layer_id,
            quant,
            "layers.24.attn",
            aux_stream=aux_stream,
        )
    for layer in (l20, l24):
        _initialize(layer)
        _load_decode_projections(layer, seed=500 + layer.layer_id)
        layer.prepare_fused_decode()

    backend, tables = _real_backend(max_bs=2, index_topk=cfg.index_topk)
    backend.cache_pool.arena.buffer.zero_()
    rows_r1 = tables[R1].shape[1] * 64
    logical = torch.arange(rows_r1, device="cuda")
    for req in range(2):
        slots = tables[R1][req, logical // 64].long() * 64 + logical % 64
        dsv41.cache_scatter(
            torch.randn(rows_r1, 128, dtype=torch.bfloat16, device="cuda"),
            backend.cache_pool.index_k(20),
            slots,
            backend.index_format,
        )
        dsv41.cache_scatter(
            torch.randn(rows_r1, 512, dtype=torch.bfloat16, device="cuda"),
            backend.cache_pool.global_kv(20),
            slots,
            backend.global_format,
        )

    backend.refresh_decode_metadata(
        2,
        2,
        torch.tensor([0, 1], device="cuda"),
        torch.tensor([80, 64], dtype=torch.int32, device="cuda"),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    hidden20 = torch.randn((2, cfg.hidden_size), dtype=torch.bfloat16, device="cuda")
    hidden24 = torch.randn((2, cfg.hidden_size), dtype=torch.bfloat16, device="cuda")
    ctx = _ctx(backend, 2, ForwardMode.DECODE)

    def _run_pair(*, defer: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        events: list[torch.cuda.Event] = []
        l20._deferred_candidate_events = events if defer else None
        backend.begin_indexer_forward()
        try:
            out20 = l20(meta.positions, hidden20, ctx, reduce_output=False)
            with torch.cuda.stream(aux_stream):
                backend.prepare_reindex_index_geometry(
                    ForwardMode.DECODE, index_heads=cfg.index_n_heads
                )
            out24 = l24(meta.positions, hidden24, ctx, reduce_output=False)
            for done in events:
                torch.cuda.current_stream().wait_event(done)
            record = backend.sparse_topk.decode
            assert record is not None and record.candidates is not None
            blocks = record.candidates.block_ids.clone()
        finally:
            l20._deferred_candidate_events = None
            backend.end_indexer_forward()
        if defer:
            assert len(events) == 1
        return out20, out24, blocks

    sync_20, sync_24, sync_blocks = _run_pair(defer=False)
    def_20, def_24, def_blocks = _run_pair(defer=True)
    _assert_bitwise(def_20, sync_20)
    _assert_bitwise(def_24, sync_24)
    torch.testing.assert_close(def_blocks, sync_blocks, rtol=0, atol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap_20, cap_24, cap_blocks = _run_pair(defer=True)
    hidden20.normal_()
    hidden24.normal_()
    want_20, want_24, want_blocks = _run_pair(defer=False)
    graph.replay()
    _assert_bitwise(cap_20, want_20)
    _assert_bitwise(cap_24, want_24)
    torch.testing.assert_close(cap_blocks, want_blocks, rtol=0, atol=0)

    # Confirm deferred L20 candidate reduction starts on aux_stream only after
    # L20 core attention completes on the main stream, using in-repo kernel
    # anchors and stream IDs rather than third-party kernel names.
    def _run_l20_deferred() -> None:
        events: list[torch.cuda.Event] = []
        l20._deferred_candidate_events = events
        backend.begin_indexer_forward()
        try:
            l20(meta.positions, hidden20, ctx, reduce_output=False)
            for done in events:
                torch.cuda.current_stream().wait_event(done)
        finally:
            l20._deferred_candidate_events = None
            backend.end_indexer_forward()

    kernels = _profile_cuda_kernels(_run_l20_deferred)
    swa_events = [ev for ev in kernels if "_swa_rope_insert" in str(ev["name"])]
    block_max_events = [
        ev for ev in kernels if "_block_max_from_logits" in str(ev["name"])
    ]
    assert len(swa_events) == 1 and len(block_max_events) == 1
    main_stream_id = swa_events[0]["args"]["stream"]
    swa_end = float(swa_events[0]["ts"]) + float(swa_events[0]["dur"])
    assert block_max_events[0]["args"]["stream"] != main_stream_id
    post_swa_main = sorted(
        (
            ev
            for ev in kernels
            if ev["args"]["stream"] == main_stream_id and float(ev["ts"]) >= swa_end
        ),
        key=lambda ev: float(ev["ts"]),
    )
    assert post_swa_main
    first_attn_end = float(post_swa_main[0]["ts"]) + float(post_swa_main[0]["dur"])
    assert float(block_max_events[0]["ts"]) >= first_attn_end


@requires_blackwell
@torch.inference_mode()
def test_v41_early_index_q_quantization_matches_serial_in_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify early main-stream index_q quantization matches serial in graph."""
    _require_fused_cuda()
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")

    attn = _index_source_attention(seed=6100, aux_stream=None)
    _load_decode_projections(attn, seed=6101)
    _load_indexer_q_projection(attn, seed=6102, scale_exp=123)
    attn.prepare_joint_compressor()
    attn.prepare_fused_decode()
    assert attn.compressor is not None
    assert attn.joint_compressor_weight is not None
    assert attn.fused_joint_q_weight is not None

    backend, tables = _real_backend(max_bs=2, index_topk=4)
    _seed_ratio2_cache(backend, tables, seed=6105)
    initial_arena = backend.cache_pool.arena.buffer.clone()
    req_indices = torch.arange(2, device="cuda", dtype=torch.int64)
    seq_lens = torch.tensor([70, 74], device="cuda", dtype=torch.int64)
    backend.refresh_decode_metadata(
        2,
        2,
        req_indices,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    positions = backend.query_metadata(ForwardMode.DECODE).positions
    assert backend.indexer_needs_scores(2, positions, req_indices, ForwardMode.DECODE)
    ctx = _ctx(backend, 2, ForwardMode.DECODE)
    hidden = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16)

    def _run_l2() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        backend.cache_pool.arena.buffer.copy_(initial_arena)
        backend.begin_indexer_forward()
        try:
            out = attn(positions, hidden, ctx, reduce_output=False)
            record = backend.sparse_topk.decode
            assert record is not None
            return (
                out.clone(),
                record.logical_rows.clone(),
                backend.cache_pool.arena.buffer.clone(),
            )
        finally:
            backend.end_indexer_forward()

    # Serial baseline with aux_stream=None.
    serial_out, serial_rows, serial_arena = _run_l2()

    # Eager overlap with early index_q quantization on main while aux_stream
    # finishes writing global KV.
    attn.stream_fork = StreamFork(torch.cuda.Stream())
    overlap_out, overlap_rows, overlap_arena = _run_l2()
    _assert_bitwise(overlap_out, serial_out)
    torch.testing.assert_close(overlap_rows, serial_rows, rtol=0, atol=0)
    assert torch.equal(overlap_arena, serial_arena)

    # Confirm index_q quantization ran on the caller stream alongside SWA write
    # rather than behind global KV writes on aux_stream.
    kernels = _profile_cuda_kernels(lambda: _run_l2())
    quant_events = [
        ev for ev in kernels if "_index_query_rope_quant" in str(ev["name"])
    ]
    swa_events = [ev for ev in kernels if "_swa_rope_insert" in str(ev["name"])]
    global_events = [ev for ev in kernels if "_global_rope_scatter" in str(ev["name"])]
    assert len(quant_events) == 1
    assert len(swa_events) == 1
    assert len(global_events) == 1
    assert quant_events[0]["args"]["stream"] == swa_events[0]["args"]["stream"]
    assert quant_events[0]["args"]["stream"] != global_events[0]["args"]["stream"]

    # CUDA graph capture and replay on a fresh batch matches serial bit-exact.
    graph_stream = torch.cuda.Stream()
    graph_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(graph_stream):
        backend.cache_pool.arena.buffer.copy_(initial_arena)
        backend.begin_indexer_forward()
        attn(positions, hidden, ctx, reduce_output=False)
        backend.end_indexer_forward()
        backend.cache_pool.arena.buffer.copy_(initial_arena)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=graph_stream):
            backend.begin_indexer_forward()
            captured_out = attn(positions, hidden, ctx, reduce_output=False)
            record = backend.sparse_topk.decode
            assert record is not None
            captured_rows = record.logical_rows.clone()
            backend.end_indexer_forward()
    torch.cuda.current_stream().wait_stream(graph_stream)

    hidden.normal_()
    attn.stream_fork = StreamFork(None)
    want_out, want_rows, want_arena = _run_l2()

    captured_out.zero_()
    captured_rows.fill_(-1)
    backend.cache_pool.arena.buffer.copy_(initial_arena)
    graph.replay()
    _assert_bitwise(captured_out, want_out)
    torch.testing.assert_close(captured_rows, want_rows, rtol=0, atol=0)
    assert torch.equal(backend.cache_pool.arena.buffer, want_arena)
    graph.reset()


def _check_v41_gvr_and_deferred_candidates_release() -> None:
    """Exercise DSV4.1 GVR BF16 decode and deferred candidates on release."""
    import tokenspeed_kernel.workspace as workspace
    from tokenspeed_kernel.ops.attention.dsv41 import (
        DeferredCandidateExtraction,
        defer_candidate_extraction,
    )
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    workspace.set_zeroed_state_region(partial(saver.named_region, "kernel_state"))
    workspace.register_workspace_region(partial(saver.named_region, "kernel_state"))

    tokens = 4
    pages_per_row = 512
    num_pages = 64
    with saver.named_region("executor_inputs"):
        torch.manual_seed(303)
        storage = torch.empty((num_pages, 4608), dtype=torch.uint8, device="cuda")
        storage[:, :4096].random_(0, 256)
        storage[:, 4096:4352].random_(123, 127)
        cache = storage.as_strided((num_pages, 64, 68), (4608, 68, 1))
        base_pages = (
            torch.arange(pages_per_row, dtype=torch.int32, device="cuda")
            % (num_pages - 1)
            + 1
        )
        table = base_pages.unsqueeze(0).repeat(tokens, 1).contiguous()
        visible = torch.tensor(
            [128, 512, 4096, pages_per_row * 64 - 3], dtype=torch.int32, device="cuda"
        )
        positions = (visible.to(torch.int64) - 1).clamp_min(0)
        requests = torch.arange(tokens, dtype=torch.int64, device="cuda")
        q = torch.randn((tokens, 32, 128), dtype=torch.bfloat16, device="cuda")
        weights = torch.randn((tokens, 32), dtype=torch.bfloat16, device="cuda")
        slots_buf = torch.empty((tokens, 512), dtype=torch.int32, device="cuda")

    def _run_deferred() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        slots = dsv41.SelectionSlots(
            slots_buf, positions, requests, table, 1, num_pages
        )
        metadata = dsv41.new_index_metadata(
            table, visible, None, history_rows=None, replicated_kv=True
        )
        collector = DeferredCandidateExtraction()
        with defer_candidate_extraction(collector):
            _, lengths, _, block_lengths = dsv41.index_topk(
                q,
                weights,
                cache,
                table,
                visible,
                None,
                512,
                2048,
                8,
                tokens,
                256,
                None,
                None,
                solution="deep_gemm",
                index_metadata=metadata,
                slots=slots,
            )
        collector.run()
        return lengths.cpu(), block_lengths.cpu(), slots.out.cpu()

    with kernel_warmup(enabled=True):
        want_lens, want_block_lens, _ = _run_deferred()

    try:
        for _ in range(2):
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            saver.pause("kernel_state")
            saver.pause("executor_inputs")
            gc.collect()
            torch.cuda.empty_cache()
            assert _ordinary_bytes() == 0
            saver.resume("executor_inputs")
            saver.resume("kernel_state")
            got_lens, got_block_lens, _ = _run_deferred()
            assert torch.equal(got_lens, want_lens)
            assert torch.equal(got_block_lens, want_block_lens)
    finally:
        workspace.register_workspace_region(None)


@requires_blackwell
def test_v41_decode_gvr_and_deferred_candidates_memory_saver() -> None:
    """Verify zero ordinary CUDA occupancy after pause/resume with GVR BF16."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    code = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r}); "
        "from test.runtime.test_deepseek_v41_indexer_overlap import "
        "_check_v41_gvr_and_deferred_candidates_release as fn; fn()"
    )
    with memory_saver.configure_subprocess():
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
