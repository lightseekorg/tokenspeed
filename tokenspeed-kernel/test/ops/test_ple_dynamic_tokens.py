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

import pytest
import torch
from tokenspeed_kernel.ops.ple import ple_ngram_ids
from tokenspeed_kernel.ops.ple.triton import _ngram_ids_kernel
from utils import assert_no_triton_compile


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_ngram_reuses_kernel_for_variable_token_counts():
    device = "cuda"
    multipliers = torch.tensor([12345678901, 31415926535], device=device)
    vocab_sizes = torch.tensor([1013], device=device)
    offsets = torch.zeros(1, dtype=torch.int64, device=device)

    def run(length, batch_size, index_mode):
        lengths = [length] * batch_size
        if index_mode == "ragged":
            lengths[-1] += 3
        lens = torch.tensor(lengths, device=device)
        starts = lens.cumsum(0) - lens
        req = torch.repeat_interleave(torch.arange(batch_size, device=device), lens)
        col = torch.arange(sum(lengths), device=device) - starts[req]
        ids = torch.arange(sum(lengths), device=device) + 1
        initial = torch.full((batch_size, 1), 5, dtype=torch.int64, device=device)
        actual, _ = ple_ngram_ids(
            ids,
            initial,
            req,
            col,
            lens,
            starts,
            multipliers,
            vocab_sizes,
            offsets,
            ngram_size=2,
            heads_per_ngram=1,
            eos_token_id=0,
            uniform_length=0 if index_mode == "ragged" else length,
            mod_reciprocals=None,
            need_tail=False,
        )
        return actual

    run(1476, 1, "single")
    with assert_no_triton_compile(_ngram_ids_kernel):
        for index_mode in ("ragged", "uniform", "single"):
            for length, batch_size in ((1499, 3), (1620, 4), (2064, 16)):
                actual = run(
                    length, 1 if index_mode == "single" else batch_size, index_mode
                )
                assert actual.shape == (
                    (length if index_mode == "single" else length * batch_size)
                    + (3 if index_mode == "ragged" else 0),
                    1,
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_bucket_index_with_padding_rows_matches_the_live_rows():
    """The fixed index of a prefill graph's bucket: rows past the live tokens
    continue the last live request past its length, unused request slots have
    no tokens. The n-gram ids and the short conv of the live rows, and every
    live request's final state, equal those of the unpadded call."""
    from tokenspeed_kernel.ops.ple import ple_conv_sequences

    device = "cuda"
    torch.manual_seed(0)
    lengths, slots, bucket, channels = [5, 9, 2], 4, 32, 64
    live = sum(lengths)
    multipliers = torch.tensor([12345678901, 31415926535, 2718281828], device=device)
    vocab_sizes = torch.tensor([1013, 1019], device=device)
    offsets = torch.tensor([0, 1013], device=device)
    initial_ids = torch.randint(1, 500, (slots, 2), device=device)
    initial_conv = torch.randn(slots, channels, 6, device=device).bfloat16()
    weight = torch.randn(channels, 4, device=device).bfloat16()
    ids = torch.randint(1, 500, (bucket,), device=device)
    values = torch.randn(bucket, channels, device=device).bfloat16()

    def index(rows, bs):
        lens = torch.tensor(lengths + [0] * (bs - len(lengths)), device=device)
        starts = lens.cumsum(0) - lens
        positions = torch.arange(rows, device=device)
        req = torch.searchsorted(starts[1 : len(lengths)], positions, right=True)
        col = positions - starts[req]
        return req, col, lens, starts

    def run(rows, bs):
        req, col, lens, starts = index(rows, bs)
        hashed, _ = ple_ngram_ids(
            ids[:rows],
            initial_ids[:bs],
            req,
            col,
            lens,
            starts,
            multipliers,
            vocab_sizes,
            offsets,
            ngram_size=3,
            heads_per_ngram=1,
            eos_token_id=0,
            uniform_length=0,
            mod_reciprocals=None,
            need_tail=False,
        )
        conv, final, _ = ple_conv_sequences(
            values[:rows],
            initial_conv[:bs],
            weight,
            req,
            col,
            lens,
            starts,
            total_tokens=rows,
            batch_size=bs,
            dilation=3,
            kernel_size=3,
            state_len=6,
            write_final=True,
            weights_independent=True,
            compact_windows=False,
        )
        return hashed, conv, final

    live_ids, live_conv, live_final = run(live, len(lengths))
    bucket_ids, bucket_conv, bucket_final = run(bucket, slots)
    assert torch.equal(bucket_ids[:live], live_ids)
    assert torch.equal(bucket_conv[:live], live_conv)
    assert torch.equal(bucket_final[: len(lengths)], live_final)
    # An unused slot carries its state unchanged.
    assert torch.equal(bucket_final[len(lengths) :], initial_conv[len(lengths) :])
