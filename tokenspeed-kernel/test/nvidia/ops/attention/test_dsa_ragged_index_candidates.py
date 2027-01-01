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


def _paged(inputs):
    """The same call with an unused second table row: compaction is identical, and two rows keep it paged."""
    q, weights, cache, table, requests, causal = inputs
    return (
        q,
        weights,
        cache,
        torch.cat([table, torch.full_like(table, -1)]),
        requests,
        causal,
    )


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


# Past or at the threshold, full or holed pages, rows ending mid block, causal or shuffled.
@pytest.mark.parametrize(
    "extra, table_row, heads, shuffled",
    [
        (153, 1, 32, False),
        (752, 0, 32, False),
        (0, 0, 32, False),
        (153, 0, 32, True),
        (77, 1, 32, False),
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
        generator = torch.Generator(device="cuda").manual_seed(rows)
        order = torch.randperm(rows, device="cuda", generator=generator)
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
    paged_logical, paged_values = _candidates(_paged(inputs), **windows)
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
    _, paged_values = _candidates(
        _paged(inputs), logits_dtype=torch.bfloat16, **windows
    )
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
    # 64-head indexers measured slower until about 4000 rows.
    q, weights, cache, table, requests, causal = _inputs((2000,), seed=5, heads=64)
    logical, _ = _candidates(
        (q, weights, cache, table[:1], requests, causal), **windows
    )
    assert not taken and (logical >= 0).any()


def test_planned_pages_tiles_and_short_rows_select_the_paged_leaf_candidates(
    monkeypatch,
):
    # Pages planned once at a narrower width than the table, scored in two tiles; rows from empty to long.
    from tokenspeed_kernel.ops.attention.dsa import plan_dsa_index_candidates

    threshold = deep_gemm._ragged_rows(32)
    rows = 2 * threshold + 60
    q, weights, cache, table, requests, _ = _inputs((rows,), seed=17)
    table = table[:1].clone()
    # The first pages are absent, so the first rows see no keys, then fewer than topk.
    table[0, :3] = -1
    causal = torch.arange(rows, dtype=torch.int32, device="cuda") + 100
    # 24 columns hold 1536 tokens: the longest rows overflow them.
    pages = plan_dsa_index_candidates(
        q, weights, cache, table, requests, causal, query_group_size=None,
        logits_dtype=torch.float32, page_size=PAGE_SIZE, solution="deep_gemm", columns=24,
    )  # fmt: skip
    assert pages is not None
    taken = _recorded(monkeypatch)
    half = rows // 2
    windows = dict(initial_tokens=4, local_tokens=8)
    empty = []
    for start, end in ((0, half), (half, rows)):
        inputs = (
            q[start:end],
            weights[start:end],
            cache,
            table,
            requests[start:end],
            causal[start:end],
        )
        tile = pages.rows(start, end)
        scores = torch.empty((end - start, 512), device="cuda")
        logical, values = _candidates(
            inputs,
            pages=tile,
            scores_out=scores,
            logits_dtype=torch.bfloat16,
            **windows,
        )
        paged_logical, paged_values = _candidates(
            _paged(inputs), pages=tile, logits_dtype=torch.bfloat16, **windows
        )
        empty.append(bool((logical < 0).all(dim=1).any()))
        # BF16 scores: the same values, tied positions free.
        assert torch.equal(
            values.sort(dim=1).values.view(torch.int32),
            paged_values.float().sort(dim=1).values.view(torch.int32),
        )
    assert taken == [half, rows - half] and empty == [True, False]


def test_verify_groups_keep_the_paged_leaf(monkeypatch):
    taken = _recorded(monkeypatch)
    rows = deep_gemm._ragged_rows(32) + 2
    q, weights, cache, table, requests, causal = _inputs((rows,), seed=19)
    inputs = (q, weights, cache, table[:1], requests, causal)
    logical, _ = _candidates(
        inputs, query_group_size=2, initial_tokens=0, local_tokens=0
    )
    assert not taken and (logical >= 0).any()


def test_warm_up_compiles_the_ragged_leaf_serving_takes(monkeypatch):
    from tokenspeed_kernel.ops.attention.dsa._triton import topk as dsa_topk
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_no_triton_compile

    taken = _recorded(monkeypatch)
    windows = dict(initial_tokens=0, local_tokens=0)
    q, weights, cache, table, requests, causal = _inputs((1,), seed=23)
    with kernel_warmup(enabled=True):
        _candidates((q, weights, cache, table[:1], requests, causal), **windows)
    # The short warm-up call scored the ragged leaf too, then answered paged.
    assert taken == [1]
    rows = deep_gemm._ragged_rows(32) + 40
    q, weights, cache, table, requests, causal = _inputs((rows,), seed=29)
    with assert_no_triton_compile(dsa_topk._gather_index_k_workspace_kernel):
        _candidates((q, weights, cache, table[1:], requests, causal), **windows)
    assert taken == [1, rows]
