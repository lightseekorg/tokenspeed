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

"""CPU tests for DSV4.1 deferred candidates and GVR decode top-k routing."""

from __future__ import annotations

import os
from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel import compile_monitor
from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
    dsv41_clean_logits_for_selection,
)
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsa import gvr_topk
from tokenspeed_kernel.ops.attention.dsv41 import (
    DeferredCandidateExtraction,
)
from tokenspeed_kernel.ops.attention.dsv41 import _metadata as dsv41_metadata
from tokenspeed_kernel.ops.attention.dsv41 import deep_gemm as native
from tokenspeed_kernel.ops.attention.dsv41 import (
    deep_select,
    defer_candidate_extraction,
)
from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41_triton
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm import indexer
from tokenspeed_kernel.ops.tuning import kernel_warmup


@dataclass
class _FakeCudaTensor:
    """Minimal CUDA-like tensor descriptor for CPU eligibility checks."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: torch.dtype
    ptr: int
    storage_nbytes: int
    offset: int = 0
    is_cuda: bool = True

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    def stride(self, dim: int) -> int:
        """Return element stride along ``dim``."""
        return self.strides[dim]

    def data_ptr(self) -> int:
        """Return simulated device base pointer."""
        return self.ptr

    def element_size(self) -> int:
        """Return bytes per scalar element."""
        return torch.empty((), dtype=self.dtype).element_size()

    def storage_offset(self) -> int:
        """Return simulated storage offset in elements."""
        return self.offset

    def is_contiguous(self) -> bool:
        """Whether the 1-D or 2-D strides are contiguous."""
        if len(self.shape) == 1:
            return self.strides == (1,)
        return self.strides == (self.shape[1], 1)

    def untyped_storage(self) -> _FakeStorage:
        """Return simulated storage object with ``nbytes()``."""
        return _FakeStorage(self.storage_nbytes)


@dataclass
class _FakeStorage:
    """Minimal storage wrapper exposing ``nbytes()`` for CPU checks."""

    size_bytes: int

    def nbytes(self) -> int:
        """Return total storage capacity in bytes."""
        return self.size_bytes


class _FakeGvrHost:
    """CPU stand-in for GVR's host module exercising routing and fallback."""

    def __init__(self, *, ready_shapes: set[tuple[int, int]]) -> None:
        self.ready_shapes = ready_shapes
        self.varlen_rows: list[int] = []
        self.prefill_calls: list[tuple[int, int, int]] = []
        self.warmup_prefill_calls: list[tuple[int, torch.dtype, bool]] = []

    def varlen_ready(
        self,
        logits: torch.Tensor,
        out: torch.Tensor,
        *,
        next_n: int,
        compress_ratio: int,
        max_seq_len: int,
        deterministic: bool,
        pdl: bool,
    ) -> bool:
        """Return whether ``(rows, topk)`` is marked compiled."""
        del next_n, compress_ratio, max_seq_len, deterministic, pdl
        return (logits.shape[0], out.shape[1]) in self.ready_shapes

    def warmup_prefill(
        self,
        topk: int,
        columns: int,
        *,
        dtype: torch.dtype,
        pdl: bool,
        deterministic: bool,
    ) -> None:
        """Record a prefill warmup request."""
        del columns, deterministic
        self.warmup_prefill_calls.append((topk, dtype, pdl))

    def run_varlen(
        self,
        logits: torch.Tensor,
        row_lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        workspace: torch.Tensor,
        sorting: str | None,
        next_n: int,
        compress_ratio: int,
        max_seq_len: int,
        deterministic: bool,
        pdl: bool,
    ) -> None:
        """Fill ``out`` with exact CPU top-k and mark the shape compiled."""
        del workspace, sorting, max_seq_len, deterministic, pdl
        assert next_n == 1 and compress_ratio == 1
        self.varlen_rows.append(logits.shape[0])
        self.ready_shapes.add((logits.shape[0], out.shape[1]))
        _cpu_exact_topk(logits, row_lengths, out)

    def run_prefill(
        self,
        logits: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        out: torch.Tensor,
        *,
        max_row_len: int,
        deterministic: bool,
        sorting: str | None,
        pdl: bool,
        workspace: torch.Tensor,
    ) -> None:
        """Fill ``out`` with exact CPU top-k for prefill-fallback rows."""
        del deterministic, sorting, pdl, workspace
        assert torch.equal(row_starts, torch.zeros_like(row_starts))
        assert bool((row_ends >= 0).all())
        assert bool((row_ends <= logits.shape[1]).all())
        self.prefill_calls.append((logits.shape[0], out.shape[1], max_row_len))
        _cpu_exact_topk(logits, row_ends, out)


def _cpu_exact_topk(
    logits: torch.Tensor, row_lengths: torch.Tensor, out: torch.Tensor
) -> None:
    """Write exact per-row top-k indices with identity+``-1`` short rows.

    Args:
        logits: 2-D score matrix ``[rows, width]``.
        row_lengths: 1-D int32 valid lengths ``[rows]``.
        out: 2-D int32 destination ``[rows, topk]``.
    """
    topk = out.shape[1]
    width = logits.shape[1]
    for row in range(logits.shape[0]):
        valid = max(0, min(int(row_lengths[row].item()), width))
        if valid <= topk:
            out[row].fill_(-1)
            if valid:
                out[row, :valid] = torch.arange(valid, dtype=torch.int32)
            continue
        chosen = logits[row, :valid].float().topk(topk).indices.to(torch.int32)
        out[row].copy_(chosen)


def test_deferred_candidate_extraction_lifecycle_and_cleanup() -> None:
    """Verify scope nesting, task ordering, and cleanup after an exception."""
    assert dsv41_metadata.current_deferred_candidate_extraction() is None
    outer = DeferredCandidateExtraction()
    inner = DeferredCandidateExtraction()
    assert not outer.has_tasks
    ran: list[str] = []

    with defer_candidate_extraction(outer) as active:
        assert active is outer
        assert dsv41_metadata.current_deferred_candidate_extraction() is outer
        outer.defer(lambda: ran.append("first"))
        with defer_candidate_extraction(inner):
            assert dsv41_metadata.current_deferred_candidate_extraction() is inner
            inner.defer(lambda: ran.append("inner"))
        assert dsv41_metadata.current_deferred_candidate_extraction() is outer
        outer.defer(lambda: ran.append("second"))

    assert dsv41_metadata.current_deferred_candidate_extraction() is None
    assert outer.has_tasks and inner.has_tasks
    inner.run()
    outer.run()
    assert ran == ["inner", "first", "second"]
    assert not outer.has_tasks and not inner.has_tasks

    failing = DeferredCandidateExtraction()

    def _boom() -> None:
        raise RuntimeError("boom")

    failing.defer(_boom)
    failing.defer(lambda: ran.append("unreachable"))
    with pytest.raises(RuntimeError, match="boom"):
        failing.run()
    assert not failing.has_tasks
    assert ran == ["inner", "first", "second"]


def test_gvr_decode_eligible_gates_mode_k_dtype_and_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GVR BF16 decode eligibility across mode, K, width, and layout."""
    monkeypatch.setattr(native, "has_gvr_topk", lambda: True)
    valid_scores = _FakeCudaTensor(
        shape=(4, 16384),
        strides=(16384, 1),
        dtype=torch.bfloat16,
        ptr=64,
        storage_nbytes=4 * 16384 * 2,
    )
    valid_ends = _FakeCudaTensor(
        shape=(4,),
        strides=(1,),
        dtype=torch.int32,
        ptr=64,
        storage_nbytes=16,
    )

    for topk in (512, 1024, 2048):
        assert native._gvr_decode_eligible(
            valid_scores, valid_ends, topk, max_seq_len=16384, decode=True
        )
        assert not native._gvr_decode_eligible(
            valid_scores, valid_ends, topk, max_seq_len=16384, decode=False
        )

    for unsupported_k in (1, 16, 32, 64, 513, 4096):
        assert not native._gvr_decode_eligible(
            valid_scores,
            valid_ends,
            unsupported_k,
            max_seq_len=16384,
            decode=True,
        )

    # Contexts > 16384 stay on DeepSelect to avoid GVR R=1 sparse-logit cliffs.
    assert not native._gvr_decode_eligible(
        valid_scores, valid_ends, 2048, max_seq_len=32768, decode=True
    )
    wide_scores = _FakeCudaTensor(
        shape=(4, 32768),
        strides=(32768, 1),
        dtype=torch.bfloat16,
        ptr=64,
        storage_nbytes=4 * 32768 * 2,
    )
    assert not native._gvr_decode_eligible(
        wide_scores, valid_ends, 2048, max_seq_len=16384, decode=True
    )

    # Real CPU tensors must be rejected.
    cpu_scores = torch.zeros((4, 16384), dtype=torch.bfloat16)
    cpu_ends = torch.full((4,), 1000, dtype=torch.int32)
    assert not native._gvr_decode_eligible(
        cpu_scores, cpu_ends, 512, max_seq_len=16384, decode=True
    )

    # FP32 scores, zero width, misaligned row stride/base, short storage, and
    # single-row unaligned width are rejected.
    bad_scores = (
        _FakeCudaTensor((4, 16384), (16384, 1), torch.float32, 64, 4 * 16384 * 4),
        _FakeCudaTensor((4, 0), (8, 1), torch.bfloat16, 64, 64),
        _FakeCudaTensor((4, 16384), (16388, 1), torch.bfloat16, 64, 4 * 16388 * 2),
        _FakeCudaTensor((4, 16384), (16384, 2), torch.bfloat16, 64, 4 * 16384 * 4),
        _FakeCudaTensor((4, 16384), (16384, 1), torch.bfloat16, 8, 4 * 16384 * 2),
        _FakeCudaTensor((1, 516), (520, 1), torch.bfloat16, 64, 520 * 2),
        _FakeCudaTensor((4, 16384), (16384, 1), torch.bfloat16, 64, 4 * 16384 * 2 - 2),
    )
    for scores in bad_scores:
        assert not native._gvr_decode_eligible(
            scores, valid_ends, 512, max_seq_len=16384, decode=True
        )

    # Non-contiguous, wrong-dtype, or wrong-length ends are rejected.
    bad_ends = (
        _FakeCudaTensor((4,), (2,), torch.int32, 64, 32),
        _FakeCudaTensor((4,), (1,), torch.int64, 64, 32),
        _FakeCudaTensor((3,), (1,), torch.int32, 64, 12),
    )
    for ends in bad_ends:
        assert not native._gvr_decode_eligible(
            valid_scores, ends, 512, max_seq_len=16384, decode=True
        )

    monkeypatch.setattr(native, "has_gvr_topk", lambda: False)
    assert not native._gvr_decode_eligible(
        valid_scores, valid_ends, 512, max_seq_len=16384, decode=True
    )


def test_gvr_row_decode_topk_warmup_and_serving_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify warmup skips row sweeps and serving uses prefill fallback."""
    fake_host = _FakeGvrHost(ready_shapes=set())
    monkeypatch.setattr(gvr_topk, "_gvr_host", fake_host)
    monkeypatch.setattr(
        gvr_topk, "gvr_workspace", lambda device: torch.zeros(16, dtype=torch.int32)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device: _NullContext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(compile_monitor, "_serving", False)

    # Empty batches return immediately without touching host plans.
    empty_out = torch.empty((0, 512), dtype=torch.int32)
    gvr_topk.gvr_row_decode_topk(
        torch.empty((0, 1024), dtype=torch.bfloat16),
        torch.empty((0,), dtype=torch.int32),
        max_seq_len=1024,
        out=empty_out,
    )
    assert not fake_host.varlen_rows and not fake_host.prefill_calls

    torch.manual_seed(7)
    logits = torch.randn((8, 1024), dtype=torch.bfloat16)
    lengths = torch.tensor([0, 3, 512, 513, 700, 900, 1024, 800], dtype=torch.int32)
    out = torch.empty((8, 512), dtype=torch.int32)

    with kernel_warmup(enabled=True):
        gvr_topk.gvr_row_decode_topk(
            logits,
            lengths,
            max_seq_len=1024,
            out=out,
        )

    # Warmup compiles only the requested batch shape (no 1..7 row sweep) plus
    # the shared prefill fallback plans.
    assert fake_host.varlen_rows == [8]
    assert len(fake_host.warmup_prefill_calls) >= 1
    assert fake_host.warmup_prefill_calls[0][0] == 512
    assert fake_host.warmup_prefill_calls[0][1] == torch.bfloat16
    assert not fake_host.prefill_calls

    expected = torch.empty_like(out)
    _cpu_exact_topk(logits, lengths, expected)
    assert torch.equal(out, expected)

    # Under serving, a compiled batch uses varlen while an uncompiled batch
    # uses the pre-warmed prefill fallback without compiling new decode plans.
    monkeypatch.setattr(compile_monitor, "_serving", True)
    warmup_count_before = len(fake_host.warmup_prefill_calls)

    out_cached = torch.empty((8, 512), dtype=torch.int32)
    gvr_topk.gvr_row_decode_topk(logits, lengths, max_seq_len=1024, out=out_cached)
    assert fake_host.varlen_rows == [8, 8]
    assert not fake_host.prefill_calls
    assert torch.equal(out_cached, expected)

    unseen_logits = logits[:5]
    unseen_lengths = torch.tensor([-2, 0, 512, 600, 2048], dtype=torch.int32)
    out_fallback = torch.empty((5, 512), dtype=torch.int32)
    gvr_topk.gvr_row_decode_topk(
        unseen_logits, unseen_lengths, max_seq_len=2048, out=out_fallback
    )
    assert fake_host.varlen_rows == [8, 8]
    assert fake_host.prefill_calls == [(5, 512, 1024)]
    assert len(fake_host.warmup_prefill_calls) == warmup_count_before

    expected_fallback = torch.empty_like(out_fallback)
    _cpu_exact_topk(unseen_logits, unseen_lengths, expected_fallback)
    assert torch.equal(out_fallback, expected_fallback)


class _NullContext:
    """No-op context manager standing in for ``torch.cuda.device`` on CPU."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


@pytest.mark.parametrize("case", ["source_prepared", "source_large"])
@pytest.mark.parametrize("chunk", [6, 4])
def test_deferred_index_topk_matches_synchronous_on_cpu_interpreter(
    monkeypatch: pytest.MonkeyPatch, case: str, chunk: int
) -> None:
    """Verify deferred candidate extraction matches sync output bit-for-bit.

    Runs the real ``deep_gemm.index_topk`` and Triton kernels under
    ``TRITON_INTERPRET=1`` on CPU for both ``capacity <= 65536``
    (``block_max_from_logits``) and ``capacity > 65536``
    (``prepare_native_block_scores``), across single-tile and multi-tile
    batches, confirming rows and slots are ready before ``collector.run()``
    and non-empty candidate blocks match synchronously afterward.
    """
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("runs Triton kernels on CPU under TRITON_INTERPRET=1")
    from ops.test_attention_dsv41 import (
        _deep_select_reference,
        _FakeDeepGemm,
        _native_selection_inputs,
    )

    columns = 1026 if case == "source_large" else 13
    inputs = _native_selection_inputs(6, columns, 4608, 1)
    # Use FP32 scores for the CPU Triton interpreter so finite comparisons stay
    # exact across Triton interpreter versions (Blackwell GPU tests cover BF16).
    inputs = (*inputs[:-1], inputs[-1].float())

    class _TypedFakeDeepGemm(_FakeDeepGemm):
        def fp8_fp4_paged_mqa_logits(
            self, *, weights, context_lens, max_context_len, **_
        ):
            rows = weights[:, 0].long()
            padded = -(-max_context_len // 512) * 512
            logits = torch.full(
                (rows.numel(), padded), torch.nan, dtype=self.history.dtype
            )
            scored = torch.arange(max_context_len)[None, :] < context_lens.view(-1, 1)
            logits[:, :max_context_len] = self.history[
                rows, :max_context_len
            ].masked_fill(~scored, torch.nan)
            return logits[:, :max_context_len]

    api = _TypedFakeDeepGemm(inputs[-1])
    topk = 16
    candidate_topk = 32

    def _fake_deep_select(scores, lengths, k, output):
        output.copy_(_deep_select_reference(scores, lengths, k))
        return output

    monkeypatch.setattr(native, "_api", lambda queries: api)
    monkeypatch.setattr(indexer, "_warmup_sparse_mqa", lambda *args: None)
    monkeypatch.setattr(
        native, "clean_logits_for_selection", dsv41_clean_logits_for_selection
    )
    for module in (native, deep_select, indexer):
        monkeypatch.setattr(module, "deep_select_alignment", lambda: (256, 32))
    monkeypatch.setattr(deep_select, "deep_select_topk", _fake_deep_select)
    monkeypatch.setattr(deep_select, "eligible", lambda *args: True)
    monkeypatch.setattr(dsv41_triton, "_same_device", lambda x, tensors: None)

    q, weights, cache, table, visible, positions, requests, owner, pages, _ = inputs
    rows = q.shape[0]
    metadata = dsv41.new_index_metadata(
        table, visible, None, history_rows=None, replicated_kv=True
    )

    def _run_native() -> tuple[torch.Tensor, ...]:
        out = tuple(
            torch.full(shape, 12345, dtype=torch.int32)
            for shape in ((rows, topk), (rows,), (rows, candidate_topk), (rows,))
        )
        slots = dsv41.SelectionSlots(
            torch.full((rows, topk), 4444, dtype=torch.int32),
            positions,
            requests,
            owner,
            1,
            pages,
        )
        native.index_topk(
            q,
            weights,
            cache,
            table,
            visible,
            None,
            topk,
            candidate_topk,
            8,
            chunk,
            256,
            None,
            out,
            metadata,
            slots,
        )
        return (*out, slots.out)

    sync_out = _run_native()
    assert (sync_out[1] > 0).sum() >= 3
    assert (sync_out[3] > 0).sum() >= 3
    assert (sync_out[4][sync_out[0] >= 0] >= 0).any()

    collector = DeferredCandidateExtraction()
    with defer_candidate_extraction(collector):
        deferred_out = _run_native()

    assert collector.has_tasks
    # Rows, row lengths, and physical slots are published before candidate work.
    assert torch.equal(deferred_out[0], sync_out[0])
    assert torch.equal(deferred_out[1], sync_out[1])
    assert torch.equal(deferred_out[4], sync_out[4])
    # Deferred final tile has not written candidate block counts yet.
    assert int(deferred_out[3][-1].item()) == 0

    collector.run()
    assert not collector.has_tasks
    assert torch.equal(deferred_out[2], sync_out[2])
    assert torch.equal(deferred_out[3], sync_out[3])
    assert dsv41.DeferredCandidateExtraction is DeferredCandidateExtraction


def test_new_index_metadata_records_replicated_kv_flag() -> None:
    """Verify new_index_metadata defaults and replicated_kv validation."""
    table = torch.zeros((2, 4), dtype=torch.int32)
    visible = torch.tensor([64, 128], dtype=torch.int32)
    unspecified = dsv41.new_index_metadata(table, visible, None, history_rows=None)
    sharded = dsv41.new_index_metadata(
        table, visible, None, history_rows=None, replicated_kv=False
    )
    replicated = dsv41.new_index_metadata(
        table, visible, None, history_rows=None, replicated_kv=True
    )
    assert unspecified.replicated_kv is False
    assert sharded.replicated_kv is False
    assert replicated.replicated_kv is True
    with pytest.raises(TypeError, match="replicated_kv"):
        dsv41.new_index_metadata(
            table, visible, None, history_rows=None, replicated_kv=1
        )
