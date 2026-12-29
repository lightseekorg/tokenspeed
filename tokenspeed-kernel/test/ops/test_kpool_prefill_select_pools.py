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

"""Planned KPool prefill selection as pool ids, and their FlatKV expansion.

The pair must give the fused ``kpool_prefill_topk`` selection, and a subset
of the rows must select what those rows select in the whole batch: the
attention-TP runtime splits a prefill's rows over its ranks on that.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.kpool import (
    kpool_expand_pools,
    kpool_prefill_select_pools,
    kpool_prefill_topk,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    encode_index_k_scale,
    round_index_k_scale,
)
from utils import assert_kpool_selections_match

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

# GLM-5.3-Flash's indexer geometry, which every platform's leaf serves.
_POOL, _PAGE, _KV_PAGE, _HEADS, _DIM, _TOPK_POOLS = 4, 16, 64, 32, 128, 512
_FP8_MAX = 448.0
_SCALE = _DIM**-0.5 * _HEADS**-0.5
_MAX_LOGITS_BYTES = 64 << 20


def _batch(prefixes: list[int], extends: list[int], seed: int) -> dict:
    """A planned prefill batch over shuffled index and FlatKV pages.

    Returns the selection inputs of every row: queries, weights, the index
    cache, page tables, and the plan (request ids, visible lengths, and the
    request-major pool workspace with each row's range in it).
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)
    totals = [prefix + extend for prefix, extend in zip(prefixes, extends)]
    index_cols = max(totals) // _POOL // _PAGE + 1
    kv_cols = max(totals) // _KV_PAGE + 1
    requests = len(totals)
    index_table = (
        torch.randperm(requests * index_cols, device="cuda", generator=generator)
        .to(torch.int32)
        .view(requests, index_cols)
    )
    kv_table = (
        torch.randperm(requests * kv_cols, device="cuda", generator=generator)
        .to(torch.int32)
        .view(requests, kv_cols)
    )
    num_pages = requests * index_cols
    values = torch.randn(num_pages * _PAGE, _DIM, device="cuda", generator=generator)
    scales = round_index_k_scale(
        values.abs().amax(-1, keepdim=True).clamp(min=1e-4) / _FP8_MAX
    )
    quantized = (values / scales).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    cache = torch.zeros(num_pages, _PAGE * (_DIM + 4), dtype=torch.uint8, device="cuda")
    cache[:, : _PAGE * _DIM] = quantized.view(torch.uint8).view(num_pages, -1)
    cache[:, _PAGE * _DIM :] = (
        encode_index_k_scale(scales).contiguous().view(torch.uint8).view(num_pages, -1)
    )

    req_ids, causal_lens, row_starts, row_ends, slots = [], [], [], [], []
    workspace_start = 0
    for request, (prefix, extend, total) in enumerate(
        zip(prefixes, extends, totals, strict=True)
    ):
        for offset in range(extend):
            causal = prefix + offset + 1
            req_ids.append(request)
            causal_lens.append(causal)
            row_starts.append(workspace_start)
            row_ends.append(workspace_start + causal // _POOL)
        pools = torch.arange(total // _POOL, device="cuda")
        pages = index_table[request, pools // _PAGE].to(torch.int64)
        slots.append(pages * _PAGE + pools % _PAGE)
        workspace_start += total // _POOL

    rows = len(req_ids)

    def int32(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    return {
        "q": (
            torch.randn(rows, _HEADS, _DIM, device="cuda", generator=generator) * 0.3
        ).to(torch.bfloat16),
        "weights": torch.randn(rows, _HEADS, device="cuda", generator=generator).to(
            torch.bfloat16
        ),
        "cache": cache,
        "keys": quantized.float() * scales,
        "index_table": index_table,
        "kv_table": kv_table,
        "req_ids": int32(req_ids),
        "causal_lens": int32(causal_lens),
        "row_starts": int32(row_starts),
        "row_ends": int32(row_ends),
        "pool_workspace_slots": torch.cat(slots).contiguous(),
        "max_num_pools": max(totals) // _POOL,
        "query_start_loc": int32([0, *torch.tensor(extends).cumsum(0).tolist()]),
    }


def _select_pools(batch: dict, rows: torch.Tensor) -> torch.Tensor:
    return kpool_prefill_select_pools(
        batch["q"].index_select(0, rows),
        batch["cache"],
        batch["weights"].index_select(0, rows),
        batch["index_table"],
        req_ids=batch["req_ids"][rows].contiguous(),
        causal_lens=batch["causal_lens"][rows].contiguous(),
        pool_workspace_slots=batch["pool_workspace_slots"],
        row_starts=batch["row_starts"][rows].contiguous(),
        row_ends=batch["row_ends"][rows].contiguous(),
        max_num_pools=batch["max_num_pools"],
        pool_size=_POOL,
        page_size=_PAGE,
        topk_pools=_TOPK_POOLS,
        softmax_scale=_SCALE,
        apply_relu=True,
        max_logits_bytes=_MAX_LOGITS_BYTES,
    )


def _expand(batch: dict, pools: torch.Tensor, rows: torch.Tensor):
    return kpool_expand_pools(
        pools,
        batch["causal_lens"][rows].contiguous(),
        batch["req_ids"][rows].contiguous(),
        batch["kv_table"],
        pool_size=_POOL,
        kv_page_size=_KV_PAGE,
        append_tail=True,
        out=None,
        lens_out=None,
    )


def _assert_match(batch: dict, rows: torch.Tensor, got, want) -> None:
    assert_kpool_selections_match(
        got,
        want,
        q=batch["q"][rows],
        weights=batch["weights"][rows],
        keys=batch["keys"],
        index_table=batch["index_table"],
        kv_table=batch["kv_table"],
        req_ids=batch["req_ids"][rows].tolist(),
        causal_lens=batch["causal_lens"][rows].tolist(),
        softmax_scale=_SCALE,
        pool_size=_POOL,
        index_page_size=_PAGE,
        kv_page_size=_KV_PAGE,
        topk_pools=_TOPK_POOLS,
    )


# A long request (two 8192-pool scoring windows), a mid one and a fresh one.
_PREFIXES = [33_000, 5_000, 0]
_EXTENDS = [40, 24, 12]


def test_selected_pools_expand_to_the_fused_selection() -> None:
    batch = _batch(_PREFIXES, _EXTENDS, seed=3)
    rows = torch.arange(batch["q"].shape[0], device="cuda")
    pools = _select_pools(batch, rows)
    # Scored rows return request-local pool ids even after the first request.
    visible = batch["causal_lens"] // _POOL
    scored = visible > _TOPK_POOLS
    selected = pools[scored]
    assert torch.all((selected >= 0) & (selected < visible[scored, None]))
    slots, lens = _expand(batch, pools, rows)
    fused = kpool_prefill_topk(
        batch["q"],
        batch["cache"],
        batch["weights"],
        batch["causal_lens"] - 1,
        batch["query_start_loc"],
        batch["index_table"],
        batch["kv_table"],
        pool_size=_POOL,
        page_size=_PAGE,
        kv_page_size=_KV_PAGE,
        topk_pools=_TOPK_POOLS,
        softmax_scale=_SCALE,
        req_ids=batch["req_ids"],
        causal_lens=batch["causal_lens"],
        pool_workspace_slots=batch["pool_workspace_slots"],
        row_starts=batch["row_starts"],
        row_ends=batch["row_ends"],
        max_num_pools=batch["max_num_pools"],
        max_logits_bytes=_MAX_LOGITS_BYTES,
    )

    _assert_match(batch, rows, (slots, lens), fused)
    # Every row past its first 2048 + 3 visible tokens selects topk pools plus its tail.
    expected = torch.minimum(
        batch["causal_lens"],
        _TOPK_POOLS * _POOL + batch["causal_lens"] % _POOL,
    )
    assert torch.equal(lens, expected)


@pytest.mark.parametrize("share", ["strided", "contiguous"])
def test_a_row_subset_selects_what_the_whole_batch_selects(share: str) -> None:
    batch = _batch(_PREFIXES, _EXTENDS, seed=5)
    num_rows = batch["q"].shape[0]
    every_row = torch.arange(num_rows, device="cuda")
    whole_slots, whole_lens = _expand(batch, _select_pools(batch, every_row), every_row)

    tp_size = 4
    for rank in range(tp_size):
        if share == "strided":
            rows = every_row[rank::tp_size]
        else:
            per_rank = -(-num_rows // tp_size)
            rows = every_row[rank * per_rank : (rank + 1) * per_rank]
        subset = _expand(batch, _select_pools(batch, rows), rows)
        _assert_match(batch, rows, subset, (whole_slots[rows], whole_lens[rows]))


def test_rows_with_at_most_topk_pools_expand_every_pool() -> None:
    # 2051 visible tokens: 512 pools and a 3-token tail, nothing to score.
    batch = _batch([2000], [51], seed=7)
    rows = torch.arange(51, device="cuda")
    pools = _select_pools(batch, rows).fill_(-7)
    slots, lens = _expand(batch, pools, rows)

    assert torch.equal(lens, batch["causal_lens"])
    for row, causal in enumerate(batch["causal_lens"].tolist()):
        tokens = torch.arange(causal, device="cuda")
        pages = batch["kv_table"][0, tokens // _KV_PAGE].to(torch.int64)
        assert torch.equal(
            slots[row, :causal].to(torch.int64), pages * _KV_PAGE + tokens % _KV_PAGE
        )
