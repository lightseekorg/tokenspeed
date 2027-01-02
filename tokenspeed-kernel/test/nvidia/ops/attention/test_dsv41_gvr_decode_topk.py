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

"""Blackwell GVR BF16 decode top-k and deferred candidate extraction tests."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel import compile_monitor
from utils import (
    assert_no_cute_compile,
    assert_no_triton_compile,
    is_nvidia,
)

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")

from tokenspeed_kernel.numerics.torch.attention.dsv41 import (  # noqa: E402
    torch_dsv41_sparse_scores,
)
from tokenspeed_kernel.ops.attention import dsv41  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa import gvr_topk  # noqa: E402
from tokenspeed_kernel.ops.attention.dsv41 import (  # noqa: E402
    DeferredCandidateExtraction,
)
from tokenspeed_kernel.ops.attention.dsv41 import deep_gemm as native  # noqa: E402
from tokenspeed_kernel.ops.attention.dsv41 import (  # noqa: E402
    defer_candidate_extraction,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (  # noqa: E402
    _finish_write_candidates,
    finish_write_candidates,
    pack_index_queries,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.platform import current_platform, pdl_enabled  # noqa: E402
from tokenspeed_kernel.thirdparty.deep_select import (  # noqa: E402
    deep_select_alignment,
)

if (
    not torch.cuda.is_available()
    or not current_platform().is_blackwell
    or not gvr_topk.has_gvr_topk()
):
    pytest.skip("requires Blackwell GVR BF16 decode indexer", allow_module_level=True)


def _make_decode_inputs(
    tokens: int,
    *,
    pages_per_row: int,
    seed: int,
    with_candidates: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Build synthetic Blackwell FP4 decode indexer inputs.

    Args:
        tokens: Number of decode query rows.
        pages_per_row: Logical page-table width per query row.
        seed: Random seed for reproducible inputs.
        with_candidates: Whether to build a 2048-block Reindex candidate table.

    Returns:
        Tuple ``(q, weights, cache, table, visible, positions, requests,
        owner_table, candidates)`` on CUDA.
    """
    torch.manual_seed(seed)
    num_pages = max(64, min(pages_per_row + 4, 256))
    storage = torch.empty((num_pages, 4608), dtype=torch.uint8, device="cuda")
    storage[:, :4096].random_(0, 256)
    storage[:, 4096:4352].random_(123, 127)
    cache = storage.as_strided((num_pages, 64, 68), (4608, 68, 1))
    capacity = pages_per_row * 64
    base_pages = (
        torch.arange(pages_per_row, dtype=torch.int32, device="cuda") % (num_pages - 1)
        + 1
    )
    owner_table = base_pages.unsqueeze(0).repeat(tokens, 1).contiguous()
    owner_table[:, 1] = -1
    owner_table[:, 3] = num_pages + 5
    requests = torch.arange(tokens, dtype=torch.int64, device="cuda")
    visible = torch.full((tokens,), capacity - 5, dtype=torch.int32, device="cuda")
    if tokens > 1:
        visible[0] = 0
    if tokens > 2:
        visible[1] = 129
    if tokens > 3:
        visible[2] = 512
    positions = (visible.to(torch.int64) - 1).clamp_min(-1)
    q = torch.randn((tokens, 32, 128), dtype=torch.bfloat16, device="cuda")
    weights = torch.randn((tokens, 32), dtype=torch.bfloat16, device="cuda")
    candidates = None
    if with_candidates:
        count = min(2048, pages_per_row * 8)
        candidates = torch.randint(
            -3,
            pages_per_row * 8 + 4,
            (tokens, count),
            dtype=torch.int32,
            device="cuda",
        )
        candidates[:, :4] = torch.tensor([0, 7, 7, -1], device="cuda")
        candidates[:, -1] = ((visible - 1) // 8).clamp_min(0)
    return (
        q,
        weights,
        cache,
        owner_table,
        visible,
        positions,
        requests,
        owner_table,
        candidates,
    )


def _check_score_multiset(
    scores: torch.Tensor, ends: torch.Tensor, selected: torch.Tensor
) -> None:
    """Assert selected indices match the exact top-k BF16 score multiset.

    Args:
        scores: Reference masked BF16/FP32 scores ``[rows, width]``.
        ends: Valid exclusive column bounds ``[rows]``.
        selected: Sorted output indices ``[rows, topk]`` padded with ``-1``.
    """
    width = scores.shape[1]
    topk = selected.shape[1]
    cols = torch.arange(width, device=scores.device)[None, :]
    masked = scores.masked_fill(cols >= ends[:, None], -torch.inf)
    expected = masked.topk(min(topk, width), dim=1).values.sort().values
    actual = (
        masked.gather(1, selected.long().clamp_min(0))
        .masked_fill(selected < 0, -torch.inf)
        .sort()
        .values
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    valid_count = torch.minimum(
        (masked > -torch.inf).sum(1),
        torch.full_like(ends, topk, dtype=torch.int64),
    )
    torch.testing.assert_close((selected >= 0).sum(1), valid_count, rtol=0, atol=0)
    assert not ((selected[:, 1:] <= selected[:, :-1]) & (selected[:, 1:] >= 0)).any()


def _reference_block_scores(
    raw_scores: torch.Tensor, ref_ends: torch.Tensor, capacity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked 8-row BF16 block maxima with newest-block pinning.

    Args:
        raw_scores: Unmasked paged score matrix ``[rows, stride]`` whose tail
            past ``ref_ends`` may hold uninitialized bytes.
        ref_ends: Exclusive per-row valid token counts ``[rows]``.
        capacity: Column count ``pages_per_row * 64`` (multiple of 8).

    Returns:
        Tuple ``(block_scores, block_ends)`` matching candidate-pool selection.
    """
    tokens = raw_scores.shape[0]
    cols = torch.arange(capacity, device=raw_scores.device)[None, :]
    masked = (
        raw_scores[:, :capacity]
        .float()
        .masked_fill(cols >= ref_ends[:, None], -torch.inf)
    )
    block_ref = masked.reshape(tokens, -1, 8).amax(dim=-1)
    block_ends = (ref_ends + 7) // 8
    latest = (block_ends - 1).clamp_min(0)
    row_idx = torch.arange(tokens, device=raw_scores.device)
    pin = (block_ends > 0) & (block_ref[row_idx, latest] > -torch.inf)
    block_ref[row_idx[pin], latest[pin]] = torch.inf
    return block_ref.to(torch.bfloat16), block_ends


@pytest.mark.parametrize("pages_per_row", [256, 512, 1536])
def test_dsv41_gvr_decode_topk_full_and_candidates_match_reference(
    pages_per_row: int,
) -> None:
    """Verify BF16 decode Full Top-512 and Candidate Top-2048 accuracy."""
    tokens = 6
    (
        q,
        weights,
        cache,
        table,
        visible,
        positions,
        requests,
        owner_table,
        _,
    ) = _make_decode_inputs(
        tokens,
        pages_per_row=pages_per_row,
        seed=31 + pages_per_row,
        with_candidates=False,
    )
    slots = dsv41.SelectionSlots(
        torch.empty((tokens, 512), dtype=torch.int32, device="cuda"),
        positions,
        requests,
        owner_table,
        1,
        cache.shape[0],
    )
    metadata = dsv41.new_index_metadata(
        table, visible, None, history_rows=None, replicated_kv=True
    )
    rows, lengths, blocks, block_lengths = dsv41.index_topk(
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
    queries = pack_index_queries(q)
    w_ref = weights.to(native.mqa_weights_dtype(sparse=False)).contiguous()
    capacity = pages_per_row * 64
    raw_scores, ref_ends, _ = native._paged_scores(
        queries,
        cache.as_strided((cache.shape[0], 64 * 68), (cache.stride(0), 1)),
        w_ref,
        table,
        visible,
        capacity,
        64,
        None,
        0,
        tokens,
        False,
    )
    _check_score_multiset(raw_scores[:, :capacity], ref_ends, rows)
    torch.testing.assert_close(
        lengths, (rows >= 0).sum(1).to(torch.int32), rtol=0, atol=0
    )
    expected_slots = dsv41.global_slots(
        rows, positions, requests, owner_table, 1, cache.shape[0]
    )
    torch.testing.assert_close(slots.out, expected_slots, rtol=0, atol=0)

    block_ref, block_ends = _reference_block_scores(raw_scores, ref_ends, capacity)
    _check_score_multiset(block_ref, block_ends, blocks)
    torch.testing.assert_close(
        block_lengths, (blocks >= 0).sum(1).to(torch.int32), rtol=0, atol=0
    )


def test_dsv41_gvr_decode_sparse_reindex_matches_reference() -> None:
    """Verify GVR BF16 sparse Reindex Top-512 with short unscored rows."""
    tokens = 6
    (
        q,
        weights,
        cache,
        table,
        visible,
        positions,
        requests,
        owner_table,
        candidates,
    ) = _make_decode_inputs(tokens, pages_per_row=512, seed=91, with_candidates=True)
    assert candidates is not None
    slots = dsv41.SelectionSlots(
        torch.empty((tokens, 512), dtype=torch.int32, device="cuda"),
        positions,
        requests,
        owner_table,
        1,
        cache.shape[0],
    )
    metadata = dsv41.new_index_metadata(
        table, visible, None, history_rows=None, replicated_kv=True
    )
    rows, lengths, blocks, block_lengths = dsv41.index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        candidates,
        512,
        0,
        8,
        tokens,
        256,
        None,
        None,
        solution="deep_gemm",
        index_metadata=metadata,
        slots=slots,
    )
    flat_cache = cache.as_strided((cache.shape[0], 64 * 68), (cache.stride(0), 1))
    _, _, _, full_ref = torch_dsv41_sparse_scores(
        pack_index_queries(q),
        weights,
        flat_cache,
        table,
        visible,
        candidates,
        alignment=deep_select_alignment()[0] // 2,
    )
    _check_score_multiset(
        full_ref,
        torch.full((tokens,), full_ref.shape[1], dtype=torch.int32, device="cuda"),
        rows,
    )
    torch.testing.assert_close(
        lengths, (rows >= 0).sum(1).to(torch.int32), rtol=0, atol=0
    )
    assert blocks.numel() == 0 and not block_lengths.any()
    expected_slots = dsv41.global_slots(
        rows, positions, requests, owner_table, 1, cache.shape[0]
    )
    torch.testing.assert_close(slots.out, expected_slots, rtol=0, atol=0)


def test_dsv41_gvr_decode_zero_serving_compile_and_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero CuTe DSL compiles on graph replay and serving batches."""
    pages_per_row = 512
    (
        q,
        weights,
        cache,
        table,
        visible,
        positions,
        requests,
        owner_table,
        candidates,
    ) = _make_decode_inputs(
        8, pages_per_row=pages_per_row, seed=117, with_candidates=True
    )
    assert candidates is not None

    def _run_step(rows_n: int, *, use_candidates: bool, candidate_k: int):
        step_table = table[:rows_n]
        step_visible = visible[:rows_n]
        slots = dsv41.SelectionSlots(
            torch.empty((rows_n, 512), dtype=torch.int32, device="cuda"),
            positions[:rows_n],
            requests[:rows_n],
            owner_table[:rows_n],
            1,
            cache.shape[0],
        )
        metadata = dsv41.new_index_metadata(
            step_table,
            step_visible,
            None,
            history_rows=None,
            replicated_kv=True,
        )
        out = dsv41.index_topk(
            q[:rows_n],
            weights[:rows_n],
            cache,
            step_table,
            step_visible,
            candidates[:rows_n] if use_candidates else None,
            512,
            candidate_k,
            8,
            rows_n,
            256,
            None,
            None,
            solution="deep_gemm",
            index_metadata=metadata,
            slots=slots,
        )
        return (*out, slots.out)

    capture_stream = torch.cuda.Stream()
    # Warmup compiles prefill fallback plans for k=512 and k=2048 plus batch=4
    # and initializes DeepGEMM's per-stream sparse metadata workspace before
    # capture.
    with kernel_warmup(enabled=True), torch.cuda.stream(capture_stream):
        _run_step(4, use_candidates=False, candidate_k=2048)
        _run_step(4, use_candidates=True, candidate_k=0)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        captured_full = _run_step(4, use_candidates=False, candidate_k=2048)
        captured_sparse = _run_step(4, use_candidates=True, candidate_k=0)

    monkeypatch.setattr(compile_monitor, "_serving", False)
    compile_monitor.mark_serving()
    try:
        with assert_no_cute_compile():
            q.normal_()
            weights.normal_()
            graph.replay()
            assert (captured_full[1] > 0).any()
            assert (captured_sparse[1] > 0).any()
            # Uncaptured serving batch sizes must hit warmed prefill plans.
            for unseen in (3, 7):
                full_out = _run_step(unseen, use_candidates=False, candidate_k=2048)
                sparse_out = _run_step(unseen, use_candidates=True, candidate_k=0)
                assert full_out[0].shape == (unseen, 512)
                assert full_out[2].shape == (unseen, 2048)
                assert sparse_out[0].shape == (unseen, 512)
    finally:
        compile_monitor.reopen_startup(())


@pytest.mark.parametrize("pages_per_row", [512, 1536])
def test_dsv41_deferred_candidate_extraction_matches_sync_in_graph(
    pages_per_row: int,
) -> None:
    """Verify deferred candidate extraction matches sync in graph replay."""
    tokens = 4
    (
        q,
        weights,
        cache,
        table,
        visible,
        positions,
        requests,
        owner_table,
        _,
    ) = _make_decode_inputs(
        tokens,
        pages_per_row=pages_per_row,
        seed=211 + pages_per_row,
        with_candidates=False,
    )

    def _run_sync():
        slots = dsv41.SelectionSlots(
            torch.empty((tokens, 512), dtype=torch.int32, device="cuda"),
            positions,
            requests,
            owner_table,
            1,
            cache.shape[0],
        )
        metadata = dsv41.new_index_metadata(
            table, visible, None, history_rows=None, replicated_kv=True
        )
        out = dsv41.index_topk(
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
        return (*out, slots.out)

    def _run_deferred():
        slots = dsv41.SelectionSlots(
            torch.empty((tokens, 512), dtype=torch.int32, device="cuda"),
            positions,
            requests,
            owner_table,
            1,
            cache.shape[0],
        )
        metadata = dsv41.new_index_metadata(
            table, visible, None, history_rows=None, replicated_kv=True
        )
        collector = DeferredCandidateExtraction()
        with defer_candidate_extraction(collector):
            out = dsv41.index_topk(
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
        assert collector.has_tasks
        collector.run()
        assert not collector.has_tasks
        return (*out, slots.out)

    with kernel_warmup(enabled=True):
        _run_sync()
        _run_deferred()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run_deferred()

    for shift in (0, 128, 1024):
        q.normal_()
        weights.normal_()
        visible.copy_((visible + shift).clamp_max(pages_per_row * 64))
        graph.replay()
        expected = _run_sync()
        # Lengths, block lengths, row multisets, and block multisets match.
        torch.testing.assert_close(captured[1], expected[1], rtol=0, atol=0)
        torch.testing.assert_close(captured[3], expected[3], rtol=0, atol=0)
        expected_slots = dsv41.global_slots(
            captured[0], positions, requests, owner_table, 1, cache.shape[0]
        )
        torch.testing.assert_close(captured[4], expected_slots, rtol=0, atol=0)
        capacity = pages_per_row * 64
        raw_scores, ref_ends, _ = native._paged_scores(
            pack_index_queries(q),
            cache.as_strided((cache.shape[0], 64 * 68), (cache.stride(0), 1)),
            weights.to(native.mqa_weights_dtype(sparse=False)).contiguous(),
            table,
            visible,
            capacity,
            64,
            None,
            0,
            tokens,
            False,
        )
        _check_score_multiset(raw_scores[:, :capacity], ref_ends, captured[0])
        block_ref, block_ends = _reference_block_scores(raw_scores, ref_ends, capacity)
        _check_score_multiset(block_ref, block_ends, captured[2])


def test_finish_write_candidates_no_recompile_and_int64_offsets() -> None:
    """Verify _finish_write_candidates avoids recompiles and int32 overflow."""
    previous_pdl = pdl_enabled()
    try:
        pdl_enabled(False)

        def _launch(rows: int, pad: int, pool_k: int) -> None:
            indices = torch.randint(
                -1, 4096, (rows, pool_k + pad), dtype=torch.int32, device="cuda"
            )[:, :pool_k]
            scores = torch.randn(
                (rows, 4096 + 8 * pad), dtype=torch.bfloat16, device="cuda"
            )
            ends = torch.randint(0, 4096, (rows,), dtype=torch.int32, device="cuda")
            blocks = torch.empty((rows + 1, pool_k), dtype=torch.int32, device="cuda")[
                1:
            ]
            block_lengths = torch.empty(
                (rows + pad,), dtype=torch.int32, device="cuda"
            )[pad:]
            finish_write_candidates((indices, scores, ends), blocks, block_lengths)

        with kernel_warmup(enabled=True):
            _launch(3, 0, 2048)
        _launch(7, 1, 2048)
        with assert_no_triton_compile(_finish_write_candidates):
            for rows, pad, pool_k in ((1, 3, 2048), (16, 0, 2048), (11, 2, 1024)):
                _launch(rows, pad, pool_k)

        # Exercise int64 row offsets past 2**31 by touching the far row via a
        # zero-strided base view backed by a small allocation.
        far_rows = (1 << 20) + 17
        stride = 2048
        assert (far_rows - 1) * stride >= (1 << 31)
        backing_idx = torch.arange(stride, dtype=torch.int32, device="cuda")
        backing_scores = torch.linspace(
            -1.0, 1.0, stride, dtype=torch.bfloat16, device="cuda"
        )
        indices_big = backing_idx.as_strided((far_rows, stride), (0, 1))
        scores_big = backing_scores.as_strided((far_rows, stride), (0, 1))
        ends_big = torch.full((far_rows,), stride, dtype=torch.int32, device="cuda")
        blocks_big = torch.empty((far_rows, stride), dtype=torch.int32, device="cuda")
        lengths_big = torch.empty((far_rows,), dtype=torch.int32, device="cuda")
        finish_write_candidates(
            (indices_big, scores_big, ends_big), blocks_big, lengths_big
        )
        torch.testing.assert_close(
            blocks_big[-1],
            torch.arange(stride, dtype=torch.int32, device="cuda"),
            rtol=0,
            atol=0,
        )
        assert int(lengths_big[-1].item()) == stride
    finally:
        pdl_enabled(previous_pdl)


def test_dsv41_sharded_kv_decode_uses_consistent_deepselect_tie_break() -> None:
    """Verify sharded and unspecified KV keep consistent DeepSelect ties."""
    tokens, pages_per_row = 2, 16
    (
        q,
        weights,
        cache,
        table,
        _,
        _,
        _,
        _,
        _,
    ) = _make_decode_inputs(
        tokens, pages_per_row=pages_per_row, seed=317, with_candidates=False
    )
    # Zero weights force 1,024 equal zero scores across every valid column so
    # all k=512 winners sit on a single cutoff tie.
    weights.zero_()
    valid_pages = torch.arange(pages_per_row, dtype=torch.int32, device="cuda") % 31 + 1
    table = valid_pages.unsqueeze(0).repeat(tokens, 1).contiguous()
    visible = torch.full(
        (tokens,), pages_per_row * 64, dtype=torch.int32, device="cuda"
    )
    meta_sharded = dsv41.new_index_metadata(
        table, visible, None, history_rows=None, replicated_kv=False
    )
    meta_unspecified = dsv41.new_index_metadata(table, visible, None, history_rows=None)
    rows_a, lens_a, _, _ = dsv41.index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        None,
        512,
        0,
        8,
        tokens,
        256,
        None,
        None,
        solution="deep_gemm",
        index_metadata=meta_sharded,
    )
    rows_b, lens_b, _, _ = dsv41.index_topk(
        q,
        weights,
        cache,
        table,
        visible,
        None,
        512,
        0,
        8,
        tokens,
        256,
        None,
        None,
        solution="deep_gemm",
        index_metadata=meta_unspecified,
    )
    # Compare against DeepSelect directly (decode=False) to confirm sharded and
    # unspecified metadata bypassed atomic-order GVR radix selection.
    flat_cache = cache.as_strided((cache.shape[0], 64 * 68), (cache.stride(0), 1))
    raw_scores, ref_ends, _ = native._paged_scores(
        pack_index_queries(q),
        flat_cache,
        weights.to(native.mqa_weights_dtype(sparse=False)).contiguous(),
        table,
        visible,
        pages_per_row * 64,
        64,
        None,
        0,
        tokens,
        False,
    )
    ref_indices = native._select_decode_indices(
        raw_scores, ref_ends, 512, max_seq_len=pages_per_row * 64, decode=False
    )
    ref_rows = torch.empty_like(rows_a)
    ref_lens = torch.empty_like(lens_a)
    native.finish_write_selection(
        (ref_indices, raw_scores, ref_ends, None, pages_per_row * 64, 1),
        None,
        (ref_rows, ref_lens, ref_rows[:, :0], torch.empty_like(ref_lens)),
        None,
        False,
    )
    torch.testing.assert_close(rows_a, rows_b, rtol=0, atol=0)
    torch.testing.assert_close(lens_a, lens_b, rtol=0, atol=0)
    torch.testing.assert_close(rows_a, ref_rows, rtol=0, atol=0)
    torch.testing.assert_close(lens_a, ref_lens, rtol=0, atol=0)
