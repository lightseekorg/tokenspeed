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

"""GFX950 Gluon QSA decode (verify-row union) sparse attention checks."""

from __future__ import annotations

import pytest
import torch
from qsa_sparse_helpers import (
    BLOCK,
    DIM,
    HEADS,
    INT32_SLOTS,
    KV_HEADS,
    PAGE,
    TOPK_BLOCKS,
    WIDTH,
    Pool,
    attend,
    capture,
    fp8_scales,
)
from qsa_sparse_helpers import per_row as per_row_kernel
from qsa_sparse_helpers import (
    queries,
    reference,
    slots_from_blocks,
)
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import tokenspeed_kernel.ops.attention.qsa  # noqa: E402,F401
from tokenspeed_kernel.ops.attention.qsa import (  # noqa: E402
    qsa_sparse_attention,
    select_qsa_sparse_attention_kernel,
)
from tokenspeed_kernel.ops.attention.qsa.metadata import (  # noqa: E402
    QSASparseMetadata,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention import (  # noqa: E402
    gluon_qsa_sparse_attention_merge_gfx950,
    launch_gluon_qsa_sparse_attention_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention_decode import (  # noqa: E402
    gluon_qsa_sparse_attention_decode_gfx950,
    gluon_qsa_sparse_attention_decode_union_gfx950,
    launch_gluon_qsa_sparse_attention_decode_gfx950,
)


def _decode_selection(pool, contexts, query_rows, overlap, generator):
    """Logical blocks and physical slots of the verify rows of each request.

    Request ``r`` decodes ``query_rows`` consecutive positions ending at
    ``contexts[r] - 1``; each row selects up to 512 distinct blocks below
    ``(position + 1) // 4`` in increasing order, ``overlap`` of them from a
    window shared by the request's rows (real decode rows share 55-97%).
    """
    rows = len(contexts) * query_rows
    blocks = torch.full((rows, TOPK_BLOCKS), -1, dtype=torch.int64, device="cuda")
    positions = torch.empty(rows, dtype=torch.int64, device="cuda")
    for request, context in enumerate(contexts):
        last = (context + 1) // BLOCK
        shared = torch.randperm(last + 1, generator=generator, device="cuda")[
            : int(TOPK_BLOCKS * 1.3)
        ]
        for i in range(query_rows):
            row = request * query_rows + i
            position = context - query_rows + i
            positions[row] = position
            complete = (position + 1) // BLOCK
            count = min(TOPK_BLOCKS, complete)
            if count == 0:
                continue
            own_shared = shared[shared < complete]
            picked = own_shared[: int(count * overlap)]
            pool_ids = torch.randperm(complete, generator=generator, device="cuda")
            rest = pool_ids[~torch.isin(pool_ids, picked)][: count - picked.numel()]
            chosen = torch.cat([picked, rest]).sort().values
            blocks[row, : chosen.numel()] = chosen
    requests = torch.arange(len(contexts), device="cuda").repeat_interleave(query_rows)
    return blocks.int(), slots_from_blocks(pool, requests, blocks, positions)


def _check(output, expected):
    # BF16 P and outputs: the per-row kernel meets the same bound.
    torch.testing.assert_close(output.float(), expected, atol=4e-3, rtol=1e-2)


def _launch(q, pool, slots, blocks, query_rows, caches=None):
    k_cache, v_cache = caches or (pool.k_cache, pool.v_cache)
    return launch_gluon_qsa_sparse_attention_decode_gfx950(
        q,
        k_cache,
        v_cache,
        slots,
        blocks,
        scale=DIM**-0.5,
        query_rows=query_rows,
        block_size=BLOCK,
        **fp8_scales(k_cache.dtype),
    )


# Verify rows (4 a request) and other query widths, from one request (the
# union split over many workgroups) to many (no split), with overlapping,
# independent and identical selections, requests near their start (fewer
# than 512 complete blocks, tails of every length) and long contexts.
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    ("contexts", "query_rows", "overlap"),
    [
        pytest.param([9000], 4, 0.7, id="one-request"),
        pytest.param([3000, 9000, 40, 2051, 6000], 4, 0.6, id="mixed"),
        pytest.param([7000] * 3, 4, 0.0, id="independent"),
        pytest.param([5000] * 2, 4, 1.0, id="identical"),
        pytest.param([4000, 1500, 9000], 2, 0.7, id="two-rows"),
        pytest.param([4000, 8000], 8, 0.7, id="eight-rows"),
    ],
)
def test_decode_union_matches_reference(cache_dtype, contexts, query_rows, overlap):
    pool = Pool(1024, cache_dtype, 1, len(contexts), 10240)
    generator = torch.Generator(device="cuda").manual_seed(2)
    blocks, slots = _decode_selection(pool, contexts, query_rows, overlap, generator)
    q = queries(slots.shape[0], 3)
    output = _launch(q, pool, slots, blocks, query_rows)
    expected = reference(q, pool.k_cache, pool.v_cache, slots, DIM**-0.5)
    _check(output, expected)
    # The per-row kernel rounds the same way: same inputs, same BF16 steps.
    per_row = per_row_kernel(q, pool.k_cache, pool.v_cache, slots, query_rows)
    torch.testing.assert_close(output, per_row, atol=4e-3, rtol=1e-2)


# 40 requests: one workgroup per (request, KV head), no split or merge.
def test_decode_union_without_splits_matches_reference():
    contexts = [3000 + 97 * r for r in range(40)]
    pool = Pool(5200, torch.bfloat16, 4, len(contexts), 8192)
    generator = torch.Generator(device="cuda").manual_seed(5)
    blocks, slots = _decode_selection(pool, contexts, 4, 0.7, generator)
    q = queries(slots.shape[0], 6)
    output = _launch(q, pool, slots, blocks, 4)
    rows = torch.tensor([0, 1, 2, 3, 77, 158, 159], device="cuda")
    expected = reference(q[rows], pool.k_cache, pool.v_cache, slots[rows], DIM**-0.5)
    _check(output[rows], expected)


# The slots are the source of truth: rows out of order share nothing but
# stay exact, logical ids that disagree with the slots are not shared, and
# holes, an empty request (graph padding), tail-only rows and rows without a
# tail attend exactly their own valid slots.
def test_decode_union_is_exact_for_any_block_order_and_holes():
    contexts = [6000, 6000, 3000]
    pool = Pool(1024, torch.bfloat16, 7, len(contexts), 8192)
    generator = torch.Generator(device="cuda").manual_seed(8)
    blocks, slots = _decode_selection(pool, contexts, 4, 0.8, generator)
    # Request 0: row 2's list reversed (valid prefix out of order, slots too).
    count = int((blocks[2] >= 0).sum())
    order = torch.arange(count - 1, -1, -1, device="cuda")
    blocks[2, :count] = blocks[2, order]
    slots[2, : count * BLOCK] = (
        slots[2, : count * BLOCK].view(count, BLOCK)[order].reshape(-1)
    )
    # Request 1: a logical id that names another row's block but not its slot.
    blocks[5, 10] = blocks[4, 11]
    slots[6, 400:500] = -1  # whole blocks dropped from a row
    slots[7, : TOPK_BLOCKS * BLOCK] = -1  # tail only
    slots[4, TOPK_BLOCKS * BLOCK :] = -1  # no tail
    # Request 2: no valid slot at all.
    slots[8:12] = -1
    blocks[8:12] = -1
    q = queries(slots.shape[0], 9)
    output = _launch(q, pool, slots, blocks, 4)
    expected = reference(q, pool.k_cache, pool.v_cache, slots, DIM**-0.5)
    _check(output, expected)
    assert torch.all(output[8:12] == 0)


# Serving caches exceed 2 GiB: slots at the far end of a larger-than-2^31-byte
# cache.
def test_decode_union_reads_caches_beyond_2gib():
    pool = Pool(65, torch.bfloat16, 10, 2, 2048)
    k_cache, v_cache, shift = pool.beyond_2gib()
    generator = torch.Generator(device="cuda").manual_seed(11)
    blocks, slots = _decode_selection(pool, [2000, 1500], 4, 0.7, generator)
    slots = torch.where(slots > 0, slots + shift, slots).int()
    q = queries(slots.shape[0], 12)
    output = _launch(q, pool, slots, blocks, 4, (k_cache, v_cache))
    expected = reference(q, k_cache, v_cache, slots, DIM**-0.5)
    _check(output, expected)
    assert int(slots.max()) > INT32_SLOTS


def test_decode_union_does_not_recompile_per_batch():
    pool = Pool(4200, torch.bfloat16, 13, 64, 4096)
    generator = torch.Generator(device="cuda").manual_seed(14)
    blocks, slots = _decode_selection(pool, [3000] * 64, 4, 0.7, generator)

    def run(requests):
        rows = 4 * requests
        _launch(
            queries(rows, requests),
            pool,
            slots[:rows].contiguous(),
            blocks[:rows].contiguous(),
            4,
        )

    # Warm the split and the unsplit variants and every merge width.
    for requests in (1, 2, 3, 5, 9, 17, 33, 64):
        run(requests)
    with assert_no_triton_compile(
        gluon_qsa_sparse_attention_decode_gfx950,
        gluon_qsa_sparse_attention_decode_union_gfx950,
        gluon_qsa_sparse_attention_merge_gfx950,
    ):
        for requests in (1, 4, 7, 16, 23, 40, 63, 64):
            run(requests)


def _metadata(blocks, pool, query_rows):
    rows = blocks.shape[0]
    requests = rows // query_rows
    return QSASparseMetadata(
        selected_blocks=blocks,
        block_table=pool.page_table[:requests].int(),
        token_to_request=torch.arange(requests, dtype=torch.int32, device="cuda")
        .repeat_interleave(query_rows)
        .contiguous(),
        query_positions=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        query_start_loc=tuple(range(0, rows + 1, query_rows)),
        page_size=PAGE,
        block_size=BLOCK,
        workspace=None,
        seq_lens=torch.zeros(requests, dtype=torch.int32, device="cuda"),
    )


# The registry picks the union kernel for uniform decode of 2-8 rows a
# request from 16 requests on, with logical metadata; one-row drafts, smaller
# batches and calls without metadata keep the per-row kernel.
@pytest.mark.parametrize(
    ("requests", "query_rows", "with_metadata", "expected"),
    [
        (16, 4, True, "gluon_qsa_sparse_attention_decode_gfx950"),
        (64, 4, True, "gluon_qsa_sparse_attention_decode_gfx950"),
        (32, 2, True, "gluon_qsa_sparse_attention_decode_gfx950"),
        (15, 4, True, "gluon_qsa_sparse_attention_gfx950"),
        (64, 1, True, "gluon_qsa_sparse_attention_gfx950"),
        (64, 3, True, "gluon_qsa_sparse_attention_gfx950"),
        (64, 4, False, "gluon_qsa_sparse_attention_gfx950"),
    ],
)
def test_decode_union_is_selected_for_verify_rows(
    requests, query_rows, with_metadata, expected
):
    pool = Pool(1024, torch.bfloat16, 15, requests, 2048)
    rows = requests * query_rows
    q = queries(rows, 16)
    slots = torch.zeros((rows, WIDTH), dtype=torch.int32, device="cuda")
    blocks = torch.zeros((rows, TOPK_BLOCKS), dtype=torch.int32, device="cuda")
    kernel = select_qsa_sparse_attention_kernel(
        q,
        pool.k_cache,
        pool.v_cache,
        slots,
        max_seqlen_q=query_rows,
        k_scale=None,
        v_scale=None,
        sparse_metadata=_metadata(blocks, pool, query_rows) if with_metadata else None,
        override=None,
        solution=None,
    )
    assert kernel.name == expected


# A graph captured at a fixed row count replays any selections: the union is
# rebuilt on device each replay, and padding requests produce zeros.
def test_decode_union_replays_in_a_captured_graph():
    requests = 20
    pool = Pool(2048, torch.bfloat16, 17, requests, 8192)
    generator = torch.Generator(device="cuda").manual_seed(18)
    blocks, slots = _decode_selection(pool, [5000] * requests, 4, 0.7, generator)
    q = queries(slots.shape[0], 19)
    metadata = _metadata(blocks, pool, 4)

    def run():
        return attend(q, pool.k_cache, pool.v_cache, slots, metadata, max_seqlen_q=4)

    graph, captured = capture(run)
    for live, context, overlap in (
        (requests, 7000, 0.5),
        (11, 2500, 0.9),
        (3, 800, 0.0),
    ):
        new_blocks, new_slots = _decode_selection(
            pool, [context] * requests, 4, overlap, generator
        )
        new_slots[4 * live :] = -1
        new_blocks[4 * live :] = -1
        blocks.copy_(new_blocks)
        slots.copy_(new_slots)
        graph.replay()
        torch.cuda.synchronize()
        check = torch.tensor([0, 3, 4 * live - 1], device="cuda")
        expected = reference(
            q[check], pool.k_cache, pool.v_cache, slots[check], DIM**-0.5
        )
        _check(captured[check], expected)
        assert torch.count_nonzero(captured[4 * live :]) == 0
