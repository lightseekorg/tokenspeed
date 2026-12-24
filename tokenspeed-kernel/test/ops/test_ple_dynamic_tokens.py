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
from tokenspeed_kernel.ops.ple import ple_device_gather, ple_ngram_ids
from tokenspeed_kernel.ops.ple.triton import _ngram_ids_kernel, _ple_host_gather_kernel
from tokenspeed_kernel.ops.tuning import kernel_warmup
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
def test_device_gather_reuses_kernel_at_large_table_offsets():
    dim = 160
    rows = 2**31 // dim + 2
    if torch.cuda.mem_get_info()[0] < rows * dim + 2**30:
        pytest.skip("large FP8 table test needs 3 GiB of free device memory")
    table = torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device="cuda")
    table[-1].copy_(torch.full((dim,), 3.5, device="cuda"))

    def check(tokens):
        ids = torch.full((tokens, 1), rows - 1, device="cuda")
        out = torch.empty((tokens, dim), dtype=torch.bfloat16, device="cuda")
        ple_device_gather(table, ids, out, 0.5, shard_range=None)
        torch.testing.assert_close(out, torch.full_like(out, 1.75), atol=0, rtol=0)

    # Warmup prepares the four-row prefill tile as well as the decode tile.
    with kernel_warmup(enabled=True):
        check(1)
    with assert_no_triton_compile(_ple_host_gather_kernel):
        check(16)
        check(513)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("rows", [255, 256, 1027])
@pytest.mark.parametrize("shard_range", [None, (64, 192)], ids=["complete", "shard"])
def test_device_gather_matches_reference_across_row_tiles(rows, shard_range):
    capacity, dim, scale = 128, 160, 0.1234567
    values = torch.arange(capacity * dim, device="cuda").view(capacity, dim) % 61 - 30
    table = values.float().to(torch.float8_e4m3fn)
    start = 0 if shard_range is None else shard_range[0]
    # IDs run past both ends of the table, or of the shard.
    ids = start + torch.arange(rows, device="cuda") % 200 - 30
    out = torch.empty((rows, dim), dtype=torch.bfloat16, device="cuda")

    def expected():
        if shard_range is None:
            local = ids.clamp(0, capacity - 1)
            inside = torch.ones_like(ids, dtype=torch.bool)
        else:
            local = ids - start
            inside = (local >= 0) & (local < shard_range[1] - start)
        gathered = table.float()[local.clamp(0, capacity - 1)] * inside[:, None]
        return (gathered * scale).bfloat16()

    ple_device_gather(table, ids, out, scale, shard_range=shard_range)
    torch.testing.assert_close(out, expected(), atol=0, rtol=0)
    # The tile is chosen from the shape on the host, so a captured gather
    # replays with new IDs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ple_device_gather(table, ids, out, scale, shard_range=shard_range)
    ids.add_(37)
    graph.replay()
    torch.testing.assert_close(out, expected(), atol=0, rtol=0)
