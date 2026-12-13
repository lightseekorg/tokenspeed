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

"""KPool decode selection split over parts of every row's index pages.

Merging the parts' candidates must select what the whole-row decode
selection selects, in eager launches and in a replayed CUDA graph whose
context lengths changed after capture.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import dsa_merge_candidates
from tokenspeed_kernel.ops.attention.kpool import (
    kpool_decode_expand_pools,
    kpool_decode_select_candidates,
    kpool_decode_topk,
)
from tokenspeed_kernel.ops.attention.kpool import triton as kpool_triton
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    encode_index_k_scale,
    round_index_k_scale,
)
from utils import assert_kpool_selections_match, assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

_POOL, _PAGE, _KV_PAGE, _HEADS, _DIM, _TOPK_POOLS = 4, 16, 64, 32, 128, 512
_FP8_MAX = 448.0
_SCALE = _DIM**-0.5 * _HEADS**-0.5
_Q_LEN = 4
# The static context bound a CUDA graph's launch shapes follow.
_MAX_SEQ_LEN = 1 << 16
# A long history (several pages per part), a mid one, one whose 512 pools
# take every pool, and one shorter than a page.
_SEQ_LENS = [41_003, 9_001, 2_051, 37]


def _batch(seed: int) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    requests = len(_SEQ_LENS)
    index_cols = _MAX_SEQ_LEN // _POOL // _PAGE
    kv_cols = _MAX_SEQ_LEN // _KV_PAGE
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
    rows = requests * _Q_LEN
    return {
        "keys": quantized.float() * scales,
        "q": (
            torch.randn(rows, _HEADS, _DIM, device="cuda", generator=generator) * 0.3
        ).to(torch.bfloat16),
        "weights": torch.randn(rows, _HEADS, device="cuda", generator=generator).to(
            torch.bfloat16
        ),
        "cache": cache,
        "seq_lens": torch.tensor(_SEQ_LENS, dtype=torch.int32, device="cuda"),
        "index_table": torch.randperm(num_pages, device="cuda", generator=generator)
        .to(torch.int32)
        .view(requests, index_cols),
        "kv_table": torch.randperm(
            requests * kv_cols, device="cuda", generator=generator
        )
        .to(torch.int32)
        .view(requests, kv_cols),
    }


def _whole(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return kpool_decode_topk(
        batch["q"],
        batch["cache"],
        batch["weights"],
        batch["seq_lens"],
        batch["index_table"],
        batch["kv_table"],
        pool_size=_POOL,
        page_size=_PAGE,
        kv_page_size=_KV_PAGE,
        topk_pools=_TOPK_POOLS,
        softmax_scale=_SCALE,
        q_len_per_req=_Q_LEN,
        max_seq_len=_MAX_SEQ_LEN,
    )


def _split(
    batch: dict, num_parts: int, out: torch.Tensor, lens_out: torch.Tensor
) -> None:
    records = []
    for part in range(num_parts):
        pools, scores = kpool_decode_select_candidates(
            batch["q"],
            batch["cache"],
            batch["weights"],
            batch["seq_lens"],
            batch["index_table"],
            part=part,
            num_parts=num_parts,
            pool_size=_POOL,
            page_size=_PAGE,
            topk_pools=_TOPK_POOLS,
            softmax_scale=_SCALE,
            q_len_per_req=_Q_LEN,
            apply_relu=True,
            max_seq_len=_MAX_SEQ_LEN,
        )
        records.append(torch.stack((pools, scores.view(torch.int32)), dim=-1))
    pool_ids, _ = dsa_merge_candidates(
        torch.stack(records), topk=_TOPK_POOLS, solution=None
    )
    kpool_decode_expand_pools(
        pool_ids,
        batch["seq_lens"],
        batch["kv_table"],
        q_len_per_req=_Q_LEN,
        pool_size=_POOL,
        kv_page_size=_KV_PAGE,
        append_tail=True,
        out=out,
        lens_out=lens_out,
    )


def _assert_match(batch: dict, got, want) -> None:
    rows = range(batch["q"].shape[0])
    seq_lens = batch["seq_lens"].tolist()
    assert_kpool_selections_match(
        got,
        want,
        q=batch["q"],
        weights=batch["weights"],
        keys=batch["keys"],
        index_table=batch["index_table"],
        kv_table=batch["kv_table"],
        req_ids=[row // _Q_LEN for row in rows],
        causal_lens=[
            seq_lens[row // _Q_LEN] - (_Q_LEN - 1) + row % _Q_LEN for row in rows
        ],
        softmax_scale=_SCALE,
        pool_size=_POOL,
        index_page_size=_PAGE,
        kv_page_size=_KV_PAGE,
        topk_pools=_TOPK_POOLS,
    )


def _outputs(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    rows = batch["q"].shape[0]
    width = _TOPK_POOLS * _POOL + _POOL - 1
    return (
        torch.empty((rows, width), dtype=torch.int32, device="cuda"),
        torch.empty(rows, dtype=torch.int32, device="cuda"),
    )


@pytest.mark.parametrize("num_parts", [1, 3, 4])
def test_merged_parts_select_what_the_whole_row_selects(num_parts: int) -> None:
    batch = _batch(seed=1)
    whole = _whole(batch)
    slots, lens = _outputs(batch)
    _split(batch, num_parts, slots, lens)

    _assert_match(batch, (slots, lens), whole)


def test_parts_partition_every_rows_pools() -> None:
    batch = _batch(seed=2)
    num_parts = 4
    seen = {}
    for part in range(num_parts):
        pools, scores = kpool_decode_select_candidates(
            batch["q"],
            batch["cache"],
            batch["weights"],
            batch["seq_lens"],
            batch["index_table"],
            part=part,
            num_parts=num_parts,
            pool_size=_POOL,
            page_size=_PAGE,
            topk_pools=_TOPK_POOLS,
            softmax_scale=_SCALE,
            q_len_per_req=_Q_LEN,
            apply_relu=True,
            max_seq_len=_MAX_SEQ_LEN,
        )
        valid = pools >= 0
        assert torch.equal(valid, scores > -float("inf"))
        for row in range(pools.shape[0]):
            ids = pools[row][valid[row]].tolist()
            # Only the part's own pages, each pool at most once.
            assert all((pool // _PAGE) % num_parts == part for pool in ids)
            assert len(set(ids)) == len(ids)
            seen.setdefault(row, []).extend(ids)
    for row, ids in seen.items():
        causal = _SEQ_LENS[row // _Q_LEN] - (_Q_LEN - 1) + row % _Q_LEN
        visible = causal // _POOL
        # Every visible pool of a short row is a candidate of its part.
        if visible <= _TOPK_POOLS:
            assert sorted(ids) == list(range(visible))
        assert all(0 <= pool < visible for pool in ids)


def test_replayed_graph_follows_new_context_lengths() -> None:
    batch = _batch(seed=3)
    slots, lens = _outputs(batch)
    _split(batch, 4, slots, lens)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _split(batch, 4, slots, lens)

    batch["seq_lens"].copy_(
        torch.tensor([7_777, 40_001, 100, 12_345], dtype=torch.int32)
    )
    graph.replay()
    torch.cuda.synchronize()

    _assert_match(batch, (slots, lens), _whole(batch))


def test_parts_and_batches_share_one_binary() -> None:
    batch = _batch(seed=4)

    def select(rows: int, part: int, num_parts: int) -> None:
        kpool_decode_select_candidates(
            batch["q"][:rows],
            batch["cache"],
            batch["weights"][:rows],
            batch["seq_lens"],
            batch["index_table"],
            part=part,
            num_parts=num_parts,
            pool_size=_POOL,
            page_size=_PAGE,
            topk_pools=_TOPK_POOLS,
            softmax_scale=_SCALE,
            q_len_per_req=_Q_LEN,
            apply_relu=True,
            max_seq_len=_MAX_SEQ_LEN,
        )

    # Rows and parts change per batch and rank; the static bound does not.
    select(16, 0, 4)
    with assert_no_triton_compile(
        kpool_triton._kpool_decode_part_metadata_kernel,
        kpool_triton._kpool_part_candidates_kernel,
    ):
        select(12, 3, 4)
        select(16, 1, 2)


def test_mixed_batch_decode_rows_expand_from_any_row() -> None:
    """A mixed batch's decode rows follow its extend rows: they expand into
    the forward's top-k workspaces, and read the context lengths and page
    table, from the first decode request on. Every offset expands the slots
    a batch of its own does, with the binaries of the first."""
    from tokenspeed_kernel.ops.attention.kpool._triton import expand

    batch = _batch(seed=5)
    rows = batch["q"].shape[0]
    records = [
        torch.stack((pools, scores.view(torch.int32)), dim=-1)
        for pools, scores in (
            kpool_decode_select_candidates(
                batch["q"],
                batch["cache"],
                batch["weights"],
                batch["seq_lens"],
                batch["index_table"],
                part=0,
                num_parts=1,
                pool_size=_POOL,
                page_size=_PAGE,
                topk_pools=_TOPK_POOLS,
                softmax_scale=_SCALE,
                q_len_per_req=_Q_LEN,
                apply_relu=True,
                max_seq_len=_MAX_SEQ_LEN,
            ),
        )
    ]
    pool_ids, _ = dsa_merge_candidates(
        torch.stack(records), topk=_TOPK_POOLS, solution=None
    )

    def expand_at(extend_requests: int, extend_rows: int):
        seq_lens = torch.cat(
            (
                torch.full((extend_requests,), 5, dtype=torch.int32, device="cuda"),
                batch["seq_lens"],
            )
        )
        kv_table = torch.cat(
            (
                torch.zeros(
                    (extend_requests, batch["kv_table"].shape[1]),
                    dtype=torch.int32,
                    device="cuda",
                ),
                batch["kv_table"],
            )
        )
        width = _TOPK_POOLS * _POOL + _POOL - 1
        slots = torch.empty(
            (extend_rows + rows, width), dtype=torch.int32, device="cuda"
        )
        lens = torch.empty(extend_rows + rows, dtype=torch.int32, device="cuda")
        kpool_decode_expand_pools(
            pool_ids,
            seq_lens[extend_requests:],
            kv_table[extend_requests:],
            q_len_per_req=_Q_LEN,
            pool_size=_POOL,
            kv_page_size=_KV_PAGE,
            append_tail=True,
            out=slots[extend_rows:],
            lens_out=lens[extend_rows:],
        )
        return slots[extend_rows:], lens[extend_rows:]

    want = expand_at(0, 0)
    with assert_no_triton_compile(
        kpool_triton._kpool_decode_metadata_kernel, expand._kpool_expand_slots_kernel
    ):
        for extend_requests, extend_rows in ((1, 1001), (2, 333), (3, 7)):
            got = expand_at(extend_requests, extend_rows)
            assert torch.equal(got[1], want[1])
            for row in range(rows):
                count = int(want[1][row])
                assert torch.equal(got[0][row, :count], want[0][row, :count])
