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

"""One request's many prefill rows score over its owned keys once and select what the paged leaf selects."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import deep_gemm, dsa_index_candidates
from tokenspeed_kernel.platform import current_platform

platform = current_platform()
PAGE_SIZE = 64

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not platform.is_blackwell
    or not deep_gemm._HAS_DEEP_GEMM,
    reason="the ragged leaf serves sm100's DeepGEMM kernels",
)


def _inputs(rows_per_request, seed, *, heads=32):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    local_pages, columns = 96, 40
    cache = torch.randint(
        0, 0x7E, (local_pages * PAGE_SIZE, 132), dtype=torch.uint8, device="cuda",
        generator=generator,
    )  # fmt: skip
    # UE8M0 scale bytes of 2**-1 .. 2**1 for every key.
    cache.view(local_pages, -1)[:, PAGE_SIZE * 128 :] = torch.randint(
        126, 129, (local_pages, PAGE_SIZE * 4), dtype=torch.uint8, device="cuda",
        generator=generator,
    )  # fmt: skip
    pages = torch.randperm(local_pages - 1, device="cuda", generator=generator) + 1
    table = pages[: 2 * columns].view(2, columns).int()
    # The second request owns fewer pages, with a hole.
    table[1, 30:] = -1
    table[1, 7] = -1
    requests, causal = [], []
    for request, count in enumerate(rows_per_request):
        last = columns * PAGE_SIZE - 17 * request
        requests += [request] * count
        causal += list(range(last - count + 1, last + 1))
    requests = torch.tensor(requests, dtype=torch.int32, device="cuda")
    causal = torch.tensor(causal, dtype=torch.int32, device="cuda")
    rows = requests.numel()
    q = torch.randn((rows, heads, 128), device="cuda", generator=generator).bfloat16()
    weights = torch.randn((rows, heads), device="cuda", generator=generator)
    return q, weights.bfloat16(), cache, table, requests, causal


def _candidates(inputs, *, logits_dtype=torch.float32, **kwargs):
    q, weights, cache, table, requests, causal = inputs
    logical, values = dsa_index_candidates(
        q,
        weights,
        cache,
        table,
        requests,
        causal,
        page_size=PAGE_SIZE,
        topk=512,
        softmax_scale=0.1,
        solution="deep_gemm",
        logits_dtype=logits_dtype,
        **kwargs,
    )
    order = logical.argsort(dim=1)
    return logical.gather(1, order), values.gather(1, order)


def _recorded(monkeypatch):
    taken = []
    ragged = deep_gemm._deep_gemm_dsa_index_candidates_ragged

    def recorded(*args, **kwargs):
        # One request, so every row's keys start at the workspace's first row.
        assert args[3].shape[0] == 1
        taken.append(args[0].shape[0])
        return ragged(*args, **kwargs)

    monkeypatch.setattr(deep_gemm, "_deep_gemm_dsa_index_candidates_ragged", recorded)
    return taken


# Past or at the threshold, full or holed pages, rows ending mid block, causal or shuffled, 32 or 64 heads.
@pytest.mark.parametrize(
    "extra, table_row, heads, shuffled",
    [
        (153, 1, 32, False),
        (752, 0, 32, False),
        (0, 0, 32, False),
        (153, 0, 32, True),
        (77, 1, 64, False),
    ],
)
@pytest.mark.parametrize("windows", [(0, 0), (4, 8)])
def test_ragged_rows_select_the_paged_leaf_candidates_bit_for_bit(
    monkeypatch, extra, table_row, heads, shuffled, windows
):
    rows = deep_gemm._ragged_rows(heads) + extra
    q, weights, cache, table, requests, causal = _inputs(
        (rows,), seed=rows, heads=heads
    )
    if shuffled:
        order = torch.randperm(rows, device="cuda")
        q, weights, requests, causal = (
            q[order],
            weights[order],
            requests[order],
            causal[order],
        )
    # The leaf's one request: row 0 or row 1 of the two-request table.
    inputs = (q, weights, cache, table[table_row : table_row + 1], requests, causal)
    windows = dict(initial_tokens=windows[0], local_tokens=windows[1])
    taken = _recorded(monkeypatch)
    logical, values = _candidates(inputs, **windows)
    assert taken == [rows]
    assert (logical >= 0).all(dim=1).any()
    # The same call with the threshold out of reach takes the paged leaf.
    monkeypatch.setattr(deep_gemm, "_ragged_rows", lambda heads: 1 << 30)
    paged_logical, paged_values = _candidates(inputs, **windows)
    assert taken == [rows]
    assert torch.equal(logical, paged_logical)
    assert torch.equal(values.view(torch.int32), paged_values.view(torch.int32))


def test_bf16_ragged_logits_select_the_paged_leaf_scores(monkeypatch):
    # BF16 scores tie often, and GVR picks among positions tied at the k-th score freely: the scores still match.
    rows = deep_gemm._ragged_rows(32) + 100
    q, weights, cache, table, requests, causal = _inputs((rows,), seed=9)
    inputs = (q, weights, cache, table[:1], requests, causal)
    windows = dict(initial_tokens=0, local_tokens=0)
    taken = _recorded(monkeypatch)
    _, values = _candidates(inputs, logits_dtype=torch.bfloat16, **windows)
    assert taken == [rows]
    monkeypatch.setattr(deep_gemm, "_ragged_rows", lambda heads: 1 << 30)
    _, paged_values = _candidates(inputs, logits_dtype=torch.bfloat16, **windows)
    assert torch.equal(
        values.float().sort(dim=1).values.view(torch.int32),
        paged_values.float().sort(dim=1).values.view(torch.int32),
    )


def test_short_or_several_requests_keep_the_paged_leaf(monkeypatch):
    taken = _recorded(monkeypatch)
    windows = dict(initial_tokens=0, local_tokens=0)
    threshold = deep_gemm._ragged_rows(32)
    q, weights, cache, table, requests, causal = _inputs((threshold - 1,), seed=3)
    logical, _ = _candidates(
        (q, weights, cache, table[:1], requests, causal), **windows
    )
    assert (logical >= 0).any()
    # A 4-row query block spans keys from its rows' smallest start, so calls of two requests stay paged.
    for rows_per_request in ((1100, 1000), (1101, 999), (1500, 1)):
        logical, _ = _candidates(_inputs(rows_per_request, seed=4), **windows)
        assert (logical >= 0).any()
    assert not taken
