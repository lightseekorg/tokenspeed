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

"""Tests for the DSA decode indexer top-k backends.

Covers the per-solution wrappers behind ``deep_gemm_dsa_decode_topk`` (the GVR
top-k it takes on SM 10.x is under ``test/nvidia/ops/attention``):
  * ``ragged_decode_topk`` errors when the CUDA persistent kernel is unavailable.
  * ``deterministic_decode_topk`` (flashinfer) pre-masked fallback path.
  * ``combine_topk_weights`` (Triton): bit-exactness against the unfused
    ``weights.float() * q_scale * softmax_scale`` reference chain.
  * ``quantize_index_query_weights`` (Triton): one compile per heads-per-program
    bucket (its parity with the NVIDIA quantizer is under ``test/nvidia/ops``).
  * ``_widen_logits_rows``: zero-copy widening of DeepGEMM's narrowed logits.

The wrapper-dispatch tests are CPU-only (monkeypatched kernels).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import cuda as cuda_dsa_topk
from tokenspeed_kernel.ops.attention.dsa import flashinfer as fi_dsa_topk
from tokenspeed_kernel.ops.attention.dsa.deep_gemm import _widen_logits_rows
from tokenspeed_kernel.ops.attention.dsa.triton import (
    combine_topk_weights,
    quantize_index_query_weights,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


# ---------------------------------------------------------------------------
# Wrapper dispatch (CPU, monkeypatched kernels)
# ---------------------------------------------------------------------------
def test_ragged_decode_topk_raises_when_persistent_kernel_unavailable(monkeypatch):
    monkeypatch.setattr(cuda_dsa_topk, "has_persistent_topk", lambda: False)

    logits = torch.randn(2, 8, dtype=torch.float32)
    output = torch.empty(2, 4, dtype=torch.int32)
    lengths = torch.tensor([3, 6], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="length-aware"):
        cuda_dsa_topk.ragged_decode_topk(
            logits,
            output,
            4,
            lengths=lengths,
            max_seq_len=8,
            enable_pdl=False,
            q_len_per_req=1,
        )


def test_deterministic_decode_topk_falls_back_to_flashinfer(monkeypatch):
    calls = {}
    indices = torch.tensor([[1, 0, 3], [2, 4, 1]], dtype=torch.int64)

    def fake_top_k(logits, k, *, deterministic, tie_break, dsa_graph_safe):
        calls["logits"] = logits
        calls["k"] = k
        calls["deterministic"] = deterministic
        calls["tie_break"] = tie_break
        calls["dsa_graph_safe"] = dsa_graph_safe
        return None, indices

    monkeypatch.setattr(fi_dsa_topk, "top_k", fake_top_k)
    monkeypatch.setattr(fi_dsa_topk, "TopKTieBreak", SimpleNamespace(SMALL="small"))

    logits = torch.randn(2, 8, dtype=torch.float32)
    output = torch.empty(2, 3, dtype=torch.int32)

    fi_dsa_topk.deterministic_decode_topk(logits, output, 3)

    assert torch.equal(output, indices.to(torch.int32))
    assert calls["logits"].is_contiguous()
    assert calls["k"] == 3
    assert calls["deterministic"] is True
    assert calls["tie_break"] == "small"
    assert calls["dsa_graph_safe"] is True


# ---------------------------------------------------------------------------
# combine_topk_weights (Triton fused weights * q_scale * softmax_scale)
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("weights_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("split_view", [False, True])
@pytest.mark.parametrize("tokens,heads", [(1, 64), (16, 64), (37, 64), (128, 32)])
def test_combine_topk_weights_bitexact(weights_dtype, split_view, tokens, heads):
    """Fused combine is bit-exact with the unfused fp32 reference chain.

    ``split_view=True`` mirrors production: ``weights`` is the trailing
    column-``split`` view of the fused ``wk_weights_proj`` output, so its rows
    are unit-stride but not compact.
    """
    torch.manual_seed(tokens * heads)
    softmax_scale = 0.08838834764831845 * (64**-0.5)
    if split_view:
        fused = torch.randn(tokens, 128 + heads, device="cuda", dtype=weights_dtype)
        weights = fused.split([128, heads], dim=-1)[1]
        # (a [1, heads] slice is trivially "contiguous"; multi-row ones are not)
        assert weights.stride(-1) == 1
        assert tokens == 1 or not weights.is_contiguous()
    else:
        weights = torch.randn(tokens, heads, device="cuda", dtype=weights_dtype)
    q_scale = torch.rand(tokens * heads, 1, device="cuda", dtype=torch.float32) + 0.01

    ref = (
        weights.float().unsqueeze(-1)
        * q_scale.view(tokens, heads, 1)
        * float(softmax_scale)
    ).squeeze(-1)
    got = combine_topk_weights(weights, q_scale, softmax_scale)

    assert got.dtype == torch.float32 and got.shape == (tokens, heads)
    assert got.is_contiguous()
    assert torch.equal(got, ref)


@requires_cuda
def test_combine_topk_weights_empty():
    out = combine_topk_weights(
        torch.empty(0, 64, device="cuda", dtype=torch.bfloat16),
        torch.empty(0, 1, device="cuda", dtype=torch.float32),
        0.5,
    )
    assert out.shape == (0, 64) and out.dtype == torch.float32


# ---------------------------------------------------------------------------
# quantize_index_query_weights (one launch for the query quantizer and combine)
# ---------------------------------------------------------------------------
@requires_cuda
def test_quantize_index_query_weights_compiles_once_per_bucket():
    """Token count, row pitches and the score scale stay runtime arguments
    within one heads-per-program bucket."""
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _quantize_index_query_weights_kernel,
    )
    from utils import assert_no_triton_compile

    def run(tokens, query_pitch, weights_pitch, softmax_scale):
        rows = torch.randn(tokens, query_pitch, device="cuda", dtype=torch.bfloat16)
        q = rows[:, : 32 * 128].view(tokens, 32, 128)
        fused = torch.randn(tokens, weights_pitch, device="cuda", dtype=torch.bfloat16)
        quantize_index_query_weights(q, fused[:, -32:], softmax_scale)

    run(3, 32 * 128, 160, 0.5)
    with assert_no_triton_compile(_quantize_index_query_weights_kernel):
        # A split view of a stacked projection, then contiguous queries.
        run(7, 5632, 160, 0.25)
        run(127, 32 * 128, 192, 0.125)


@requires_cuda
def test_quantize_index_query_weights_warmup_covers_both_buckets():
    """One launch under kernel_warmup prepares both (1, 1) and (8, 4)."""
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _quantize_index_query_weights_kernel,
    )
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_warmup_covers

    def run(tokens: int) -> None:
        q = torch.randn(tokens, 32, 128, device="cuda", dtype=torch.bfloat16)
        weights = torch.randn(tokens, 32, device="cuda", dtype=torch.bfloat16)
        quantize_index_query_weights(q, weights, 0.25)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            run(256)

    assert_warmup_covers(
        (_quantize_index_query_weights_kernel,),
        warm,
        run,
        (1, 16, 128, 129, 256),
    )


# ---------------------------------------------------------------------------
# DeepGEMM narrowed-logits widening
# ---------------------------------------------------------------------------
@requires_cuda
def test_widen_logits_rows_preserves_scores_and_storage():
    base = torch.arange(4 * 256, dtype=torch.float32, device="cuda").view(4, 256)
    narrow = base[:, :192]
    assert not narrow.is_contiguous()

    full = _widen_logits_rows(narrow)

    assert full.shape == (4, 256) and full.is_contiguous()
    assert torch.equal(full, base)
    full[1, 0] = -1.0
    assert narrow[1, 0] == -1.0
