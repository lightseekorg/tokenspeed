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

Covers the per-solution wrappers behind ``deep_gemm_dsa_decode_topk``:
  * ``ragged_decode_topk`` errors when the CUDA persistent kernel is unavailable.
  * ``deterministic_decode_topk`` (flashinfer) pre-masked fallback path.
  * ``cute_dsl_decode_topk`` (CuTe DSL cluster radix): per-row causal-window
    ``torch.topk`` accuracy across batch / next_n / top-k / context length /
    compression ratio, back-to-back launches on rows past the cluster capacity
    (the non-cluster multi-CTA kernel resets its own state), plus row-aligned
    (widened) logits equivalence.
  * ``combine_topk_weights`` (Triton): bit-exactness against the unfused
    ``weights.float() * q_scale * softmax_scale`` reference chain.
  * ``quantize_index_query_weights`` (Triton): one compile per heads-per-program
    bucket (its parity with the NVIDIA quantizer is under ``test/nvidia/ops``).
  * ``_prepare_logits_for_topk``: widening of DeepGEMM's narrowed logits
    slices plus the in-place NaN/inf -> -inf scrub.

The wrapper-dispatch tests are CPU-only (monkeypatched kernels); the CuTe DSL
kernel test needs NVIDIA Blackwell (sm_100+) and skips elsewhere.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsa import torch_dsa_logits_topk
from tokenspeed_kernel.ops.attention.dsa import cuda as cuda_dsa_topk
from tokenspeed_kernel.ops.attention.dsa import flashinfer as fi_dsa_topk
from tokenspeed_kernel.ops.attention.dsa.cute_dsl import (
    cute_dsl_decode_topk,
    has_cute_dsl_decode_topk,
)
from tokenspeed_kernel.ops.attention.dsa.deep_gemm import _prepare_logits_for_topk
from tokenspeed_kernel.ops.attention.dsa.triton import (
    combine_topk_weights,
    quantize_index_query_weights,
)

requires_kernel = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cute_dsl_decode_topk()),
    reason="CuTe DSL DSA decode top-k requires NVIDIA Blackwell (sm_100+)",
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
# CuTe DSL single-pass multi-CTA (cluster) kernel (NVIDIA Blackwell sm_100+)
# ---------------------------------------------------------------------------
def _row_window(seq_lens: torch.Tensor, row: int, next_n: int, num_cols: int) -> int:
    """Causal candidate window for output row ``row`` (see kernel contract)."""
    req = row // next_n
    win = int(seq_lens[req]) - next_n + (row % next_n) + 1
    return max(0, min(win, num_cols))


def _reference_topk_values(
    logits: torch.Tensor, seq_lens: torch.Tensor, topk: int, next_n: int
) -> torch.Tensor:
    """Per-row causal-window top-k values, sorted ascending, ``-inf`` padded."""
    columns = torch_dsa_logits_topk(logits, seq_lens, topk, next_n).long()
    out = torch.full(columns.shape, float("-inf"))
    for row, picked in enumerate(columns):
        picked = picked[picked >= 0]
        out[row, : picked.numel()] = logits[row, picked].sort().values.cpu()
    return out


def _gathered_topk_values(
    logits: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    topk: int,
    next_n: int,
) -> torch.Tensor:
    """Values selected by ``indices``, per row, sorted ascending, ``-inf`` pad."""
    num_rows, num_cols = logits.shape
    out = torch.full((num_rows, topk), float("-inf"))
    for r in range(num_rows):
        win = _row_window(seq_lens, r, next_n, num_cols)
        k = min(topk, win)
        if k > 0:
            sel = indices[r, :k].long()
            # Every selected index must be inside the causal window.
            assert (sel >= 0).all() and (
                sel < win
            ).all(), f"row {r}: index outside causal window [0,{win})"
            out[r, :k] = logits[r].gather(0, sel).sort().values.cpu()
    return out


@requires_kernel
@pytest.mark.parametrize("batch_size", [1, 4, 8, 16, 64])
@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize("index_topk", [2048, 512, 128])
@pytest.mark.parametrize("num_tokens", [4096, 8192, 16384, 32768, 65536, 131072])
@pytest.mark.parametrize("compress_ratio", [1, 4])
def test_cute_dsl_decode_topk(
    batch_size, next_n, index_topk, num_tokens, compress_ratio
):
    """cute_dsl_decode_topk selects the correct per-row causal-window top-k.

    ``num_tokens`` is the raw context length; the indexer selects over the
    compressed candidate columns ``ceil(num_tokens / compress_ratio)``. Each
    row's causal window (in compressed units) is derived from ``seq_lens``, and
    the selected columns must gather exactly the reference top-k values.
    """
    num_rows = batch_size * next_n
    num_cols = -(-num_tokens // compress_ratio)  # ceil(num_tokens / compress_ratio)
    torch.manual_seed(0)
    logits = torch.randn(num_rows, num_cols, device="cuda", dtype=torch.float32)
    # Per-request compressed lengths straddle top_k so both the window < top_k
    # and window >= top_k regimes are exercised.
    low = max(1, min(index_topk // 4, num_cols))
    seq_lens = torch.randint(
        low, num_cols + 1, (batch_size,), device="cuda", dtype=torch.int32
    )
    out = torch.empty(num_rows, index_topk, device="cuda", dtype=torch.int32)

    ret = cute_dsl_decode_topk(logits, seq_lens, index_topk, next_n=next_n, out=out)

    assert ret.data_ptr() == out.data_ptr(), "out must be written in place"
    assert ret.dtype == torch.int32 and ret.shape == (num_rows, index_topk)

    got = _gathered_topk_values(logits, ret, seq_lens, index_topk, next_n)
    ref = _reference_topk_values(logits, seq_lens, index_topk, next_n)
    assert torch.equal(got, ref), "selected top-k values differ from reference"


@requires_kernel
def test_cute_dsl_decode_topk_beyond_cluster_capacity():
    """Rows wider than one cluster holds select exactly, launch after launch.

    A 1M-token block table gives 1,049,088-column logits rows, past the
    cluster kernel's shared-memory capacity, so selection falls back to the
    non-cluster multi-CTA kernel, whose CTAs meet at barriers counted in a
    shared ``row_states`` buffer. The wrapper's call zeroes that buffer; the
    later launches, made on the runner directly, start from the state the
    previous launch left, so they select exactly only if each launch resets
    it on exit.
    """
    # The CuTe DSL runners import only where requires_kernel holds.
    from tokenspeed_kernel.thirdparty.cute_dsl.topk import (
        CuteDSLTopKDecodeSinglePassMultiCTARunner,
    )

    batch_size, num_cols, index_topk = 8, 1049088, 2048
    torch.manual_seed(2)
    seq_lens = torch.tensor(
        [num_cols - 512 - 97 * i for i in range(batch_size)],
        device="cuda",
        dtype=torch.int32,
    )
    out = torch.empty(batch_size, index_topk, device="cuda", dtype=torch.int32)
    for launch in range(3):
        logits = torch.randn(batch_size, num_cols, device="cuda")
        if launch == 0:
            cute_dsl_decode_topk(
                logits, seq_lens, index_topk, out=out, scan_cols=num_cols - 512
            )
        else:
            CuteDSLTopKDecodeSinglePassMultiCTARunner.forward(
                logits, seq_lens, index_topk, 1, output_indices=out
            )
        got = _gathered_topk_values(logits, out, seq_lens, index_topk, 1)
        ref = _reference_topk_values(logits, seq_lens, index_topk, 1)
        assert torch.equal(got, ref), f"launch {launch}: top-k values differ"


@requires_kernel
@pytest.mark.parametrize("next_n", [1, 2])
def test_cute_dsl_decode_topk_widened_rows_match_narrow(next_n):
    """Row-aligned (widened) logits select identically to the narrow slice.

    DeepGEMM row-aligns the logits allocation; ``deep_gemm_dsa_decode_topk``
    hands the widened compact view straight to the kernel instead of paying a
    ``.contiguous()`` copy of the narrow slice. The kernel is length-aware, so
    the padding columns -- poisoned with NaN here -- must never influence the
    selection.
    """
    batch_size, num_cols, aligned_cols, index_topk = 4, 4992, 5120, 2048
    num_rows = batch_size * next_n
    torch.manual_seed(1)
    buf = torch.full(
        (num_rows, aligned_cols), float("nan"), device="cuda", dtype=torch.float32
    )
    buf[:, :num_cols].normal_()
    narrow = buf[:, :num_cols]
    assert not narrow.is_contiguous()
    seq_lens = torch.randint(
        index_topk // 4, num_cols + 1, (batch_size,), device="cuda", dtype=torch.int32
    )

    out_narrow = torch.empty(num_rows, index_topk, device="cuda", dtype=torch.int32)
    cute_dsl_decode_topk(
        narrow.contiguous(), seq_lens, index_topk, next_n=next_n, out=out_narrow
    )
    out_wide = torch.empty(num_rows, index_topk, device="cuda", dtype=torch.int32)
    cute_dsl_decode_topk(buf, seq_lens, index_topk, next_n=next_n, out=out_wide)

    got = _gathered_topk_values(narrow, out_wide, seq_lens, index_topk, next_n)
    ref = _gathered_topk_values(narrow, out_narrow, seq_lens, index_topk, next_n)
    assert torch.equal(got, ref), "widened-view selection differs from narrow slice"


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


# ---------------------------------------------------------------------------
# _prepare_logits_for_topk (DeepGEMM narrowed-logits widening + NaN/inf scrub)
# ---------------------------------------------------------------------------
@requires_cuda
def test_prepare_logits_for_topk_widens_and_scrubs_each_rows_candidates():
    base = torch.arange(4 * 256, dtype=torch.float32, device="cuda").view(4, 256)
    base[0, 10] = float("nan")
    base[1, 20] = float("inf")
    base[2, 100] = float("nan")  # past row 2's 64 candidates
    base[2, 200] = float("-inf")  # padding column (>= 192)
    expected = base.clone()
    expected[0, 10] = expected[1, 20] = float("-inf")
    narrow = base[:, :192]
    assert not narrow.is_contiguous()
    lengths = torch.tensor([192, 192, 64, 0], device="cuda", dtype=torch.int32)

    full = _prepare_logits_for_topk(narrow, lengths, next_n=1)

    assert full.shape == (4, 256) and full.is_contiguous()
    # Scrubbed within each row's candidates, untouched past them.
    assert torch.equal(full.isnan(), expected.isnan())
    assert torch.equal(full.nan_to_num(), expected.nan_to_num())
    # The scrub is in place: the narrow slice aliases the cleaned storage.
    assert narrow[0, 10] == float("-inf") and narrow[1, 20] == float("-inf")
    # In-place edits through the widened view alias the narrow slice.
    full[1, 0] = -1.0
    assert narrow[1, 0] == -1.0


@requires_cuda
def test_prepare_logits_for_topk_scrub_follows_lengths_not_width():
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _scrub_nonfinite_logits_kernel,
    )
    from utils import assert_no_triton_compile

    def run(width, lengths):
        logits = torch.full((len(lengths), width), float("nan"), device="cuda")
        _prepare_logits_for_topk(
            logits, torch.tensor(lengths, device="cuda", dtype=torch.int32), next_n=1
        )
        return logits

    run(1024, [3])
    with assert_no_triton_compile(_scrub_nonfinite_logits_kernel):
        for width, lengths in ((4096, [4096, 17]), (70000, [1, 70000, 65536])):
            logits = run(width, lengths)
            for row, length in enumerate(lengths):
                assert (logits[row, :length] == float("-inf")).all()
                assert logits[row, length:].isnan().all()


@requires_cuda
def test_prepare_logits_for_topk_scrubs_each_verify_rows_causal_candidates():
    # Two requests of three verify rows: row j of a request of length L sees
    # L - 2 + j candidates; a request shorter than its rows clamps at zero.
    seq_lens = torch.tensor([10, 1], device="cuda", dtype=torch.int32)
    logits = torch.full((6, 16), float("nan"), device="cuda")

    _prepare_logits_for_topk(logits, seq_lens, next_n=3)

    for row, length in enumerate((8, 9, 10, 0, 0, 1)):
        assert (logits[row, :length] == float("-inf")).all()
        assert logits[row, length:].isnan().all()


@requires_cuda
def test_prepare_logits_for_topk_scrubs_only_inside_a_column_slice():
    # Column slices don't own their full rows: no widening, scrub only the
    # slice (the storage outside the view must stay untouched).
    owner = torch.full((4, 256), float("nan"), device="cuda")
    col_slice = owner[:, 64:192]
    lengths = torch.full((4,), 128, device="cuda", dtype=torch.int32)
    assert _prepare_logits_for_topk(col_slice, lengths, next_n=1) is col_slice
    assert (col_slice == float("-inf")).all()
    assert owner[:, :64].isnan().all() and owner[:, 192:].isnan().all()


def test_prepare_logits_for_topk_other_layouts_scrub_whole():
    lengths = torch.zeros(4, dtype=torch.int32)
    # Non-unit column stride: no widening, scrubbed in place.
    strided = torch.full((4, 256), float("inf"))[:, ::2]
    assert _prepare_logits_for_topk(strided, lengths, next_n=1) is strided
    assert (strided == float("-inf")).all()
    # 3-D tensors: no widening, scrubbed in place.
    cube = torch.full((2, 3, 4), float("nan"))
    assert _prepare_logits_for_topk(cube, lengths[:2], next_n=1) is cube
    assert (cube == float("-inf")).all()
