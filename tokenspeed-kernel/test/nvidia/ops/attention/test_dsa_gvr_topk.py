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

"""The GVR decode top-k (``gvr_decode_topk``) against ``torch.topk``.

Each row's selected values must equal the top of its causal window (equal
scores may pick any of the tied keys); a row of at most K candidates takes its
window in order and then ``-1``. Columns past a window hold +inf, so a read
past it would be selected. A warmup call compiles every smaller batch, and
CUDA graph replay follows new lengths and scores.
"""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_cute_compile, is_nvidia

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
from tokenspeed_kernel.ops.attention.dsa import cute_dsl  # noqa: E402
from tokenspeed_kernel.ops.attention.dsa.deep_gemm import (  # noqa: E402
    _causal_row_lengths,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402

if not cute_dsl.has_gvr_topk():
    pytest.skip("GVR top-k runs on SM 10.0, 10.3 and 10.7", allow_module_level=True)

# Block-table capacity: the envelope every call of a server shares.
WIDTH = 1 << 17


def _fill(logits: torch.Tensor, row_lengths: torch.Tensor, seed: int) -> None:
    """Random scores in each causal window, +inf past it."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits.fill_(float("inf"))
    for row, length in enumerate(row_lengths.tolist()):
        scores = torch.randn(length, generator=generator, device="cuda")
        logits[row, :length] = scores.to(logits.dtype)


def _decode_case(lengths, q_len_per_req: int, dtype: torch.dtype, seed: int):
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    row_lengths = _causal_row_lengths(seq_lens, q_len_per_req).clamp_min(0)
    logits = torch.empty(row_lengths.numel(), WIDTH, dtype=dtype, device="cuda")
    _fill(logits, row_lengths, seed)
    return logits, seq_lens, row_lengths


def _decode_select(logits, seq_lens, q_len_per_req: int, topk: int) -> torch.Tensor:
    out = torch.full(
        (logits.shape[0], topk), 0x5A5A5A5A, dtype=torch.int32, device="cuda"
    )
    return cute_dsl.gvr_decode_topk(
        logits, seq_lens, q_len_per_req=q_len_per_req, max_seq_len=WIDTH, out=out
    )


def _check(logits, row_lengths, out) -> None:
    topk = out.shape[1]
    for row, length in enumerate(row_lengths.tolist()):
        chosen = out[row]
        if length <= topk:
            want = torch.full_like(chosen, -1)
            want[:length] = torch.arange(length, device="cuda")
            assert torch.equal(chosen, want), row
            continue
        assert bool(((chosen >= 0) & (chosen < length)).all()), row
        assert chosen.unique().numel() == topk, row
        got = logits[row, chosen.long()].float().sort().values
        want = logits[row, :length].float().topk(topk).values.sort().values
        assert torch.equal(got, want), row


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("q_len_per_req", [1, 8])
@pytest.mark.parametrize("topk", [512, 2048])
def test_decode_selects_the_top_of_each_window(dtype, q_len_per_req, topk) -> None:
    lengths = [5, topk, topk + 1, 40_000, WIDTH]
    logits, seq_lens, row_lengths = _decode_case(
        lengths, q_len_per_req, dtype, seed=topk + q_len_per_req
    )
    out = _decode_select(logits, seq_lens, q_len_per_req, topk)
    _check(logits, row_lengths, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_warmup_compiles_every_smaller_batch(dtype) -> None:
    q_len_per_req = 2
    logits, seq_lens, _ = _decode_case([3000] * 6, q_len_per_req, dtype, seed=7)
    with kernel_warmup(enabled=True):
        _decode_select(logits, seq_lens, q_len_per_req, 2048)
    with assert_no_cute_compile():
        for requests in range(1, 7):
            lengths = [2100 + 997 * r for r in range(requests)]
            logits, seq_lens, row_lengths = _decode_case(
                lengths, q_len_per_req, dtype, seed=requests
            )
            out = _decode_select(logits, seq_lens, q_len_per_req, 2048)
            _check(logits, row_lengths, out)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_graph_replay_follows_new_lengths_and_scores(dtype) -> None:
    q_len_per_req = 4
    logits, seq_lens, row_lengths = _decode_case(
        [9000, 30, 70_000], q_len_per_req, dtype, seed=11
    )
    out = torch.empty(logits.shape[0], 2048, dtype=torch.int32, device="cuda")
    cute_dsl.gvr_decode_topk(
        logits, seq_lens, q_len_per_req=q_len_per_req, max_seq_len=WIDTH, out=out
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cute_dsl.gvr_decode_topk(
            logits, seq_lens, q_len_per_req=q_len_per_req, max_seq_len=WIDTH, out=out
        )
    for seed, lengths in ((12, [100_000, 2200, 4]), (13, [WIDTH, WIDTH, 2049])):
        seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        row_lengths = _causal_row_lengths(seq_lens, q_len_per_req).clamp_min(0)
        _fill(logits, row_lengths, seed)
        graph.replay()
        _check(logits, row_lengths, out)
