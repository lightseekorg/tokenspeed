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

import bisect

import pytest
import torch
from qsa_sparse_helpers import (
    BLOCK,
    DIM,
    HEADS,
    INT32_SLOTS,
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

import tokenspeed_kernel.ops.activation.triton as activation_triton  # noqa: E402
from tokenspeed_kernel.ops.attention.qsa import (  # noqa: E402
    qsa_sparse_attention,
    select_qsa_sparse_attention_kernel,
)
from tokenspeed_kernel.ops.attention.qsa.metadata import (  # noqa: E402
    QSASparseMetadata,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention import (  # noqa: E402
    gluon_qsa_sparse_attention_gfx950 as per_row_jit,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention import (  # noqa: E402
    gluon_qsa_sparse_attention_merge_gfx950,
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


def _reference_union(blocks, slots, query_rows):
    """Union entries (first slot, row mask) of each request, in kernel order.

    Rows in increasing id order: a block is shared with an earlier row that
    holds the same id at the same slot (a lower-bound search of the id), the
    first row holding it owns the entry, and the mask names every row holding
    it. A request with a row out of order shares nothing. Only blocks with
    valid slots have entries, in row-major order.
    """
    no_block = 2**31 - 1
    unions = []
    for first_row in range(0, blocks.shape[0], query_rows):
        keys = [
            [b if b >= 0 else no_block for b in blocks[first_row + r].tolist()]
            for r in range(query_rows)
        ]
        first = [
            slots[first_row + r, : TOPK_BLOCKS * BLOCK : BLOCK].tolist()
            for r in range(query_rows)
        ]
        in_order = all(
            row[j] < row[j + 1] or row[j + 1] == no_block
            for row in keys
            for j in range(TOPK_BLOCKS - 1)
        )
        held_earlier = [[False] * TOPK_BLOCKS for _ in range(query_rows)]
        masks = [[1 << r] * TOPK_BLOCKS for r in range(query_rows)]
        if in_order:
            for r in range(query_rows):
                for s in range(r):
                    for j in range(TOPK_BLOCKS):
                        pos = min(bisect.bisect_left(keys[s], keys[r][j]), 511)
                        if keys[s][pos] == keys[r][j] and first[s][pos] == first[r][j]:
                            held_earlier[r][j] = True
                            masks[s][pos] |= 1 << r
        unions.append(
            [
                (first[r][j], masks[r][j])
                for r in range(query_rows)
                for j in range(TOPK_BLOCKS)
                if first[r][j] > 0 and not held_earlier[r][j]
            ]
        )
    return unions


def _union(blocks, slots, query_rows):
    requests = blocks.shape[0] // query_rows
    elems = query_rows * TOPK_BLOCKS
    union_slots = torch.empty((requests, elems), dtype=torch.int32, device="cuda")
    union_masks = torch.empty_like(union_slots)
    union_counts = torch.empty((requests,), dtype=torch.int32, device="cuda")
    gluon_qsa_sparse_attention_decode_union_gfx950[(requests,)](
        slots,
        blocks,
        union_slots,
        union_masks,
        union_counts,
        blocks.shape[0],
        slots.stride(0),
        blocks.stride(0),
        NUM_BLOCKS=TOPK_BLOCKS,
        BLOCK_SIZE=BLOCK,
        QUERY_ROWS=query_rows,
        num_warps=8,
    )
    return [
        list(zip(union_slots[r, :count].tolist(), union_masks[r, :count].tolist()))
        for r, count in enumerate(union_counts.tolist())
    ]


# The union lists are the same whether a request's rows nest (contexts within
# the 512-block budget attend every block: each row is a prefix of the next,
# and the kernel derives the sharing from the columns) or need the searches,
# including the cases that only look nested: a row that repeats the ids of
# the row above at other slots, ids and slots that disagree on which entries
# exist, a longer row above a shorter one, a hole, an unsorted row.
def test_decode_union_lists_match_the_search_for_nested_rows():
    contexts = [1400, 400, 2051, 9, 3000, 1200, 1300, 1000, 900, 800, 700, 7]
    pool = Pool(1024, torch.bfloat16, 30, len(contexts), 4096)
    generator = torch.Generator(device="cuda").manual_seed(31)
    blocks, slots = _decode_selection(pool, contexts, 4, 0.7, generator)
    # Request 5: row 1 holds row 0's ids at other slots (nothing shared there).
    count = int((blocks[20] >= 0).sum())
    slots[21, : count * BLOCK] = (
        slots[22, : count * BLOCK].view(count, BLOCK).flip(0).reshape(-1)
    )
    # Request 6: an id without slots, and slots without an id.
    slots[25, 40 * BLOCK : 41 * BLOCK] = -1
    blocks[26, 17] = -1
    # Request 7: row 0 is longer than the rows after it.
    blocks[29:32, 200:] = -1
    slots[29:32, 200 * BLOCK : TOPK_BLOCKS * BLOCK] = -1
    # Request 8: a hole in the middle of row 2.
    blocks[34, 100:120] = -1
    slots[34, 100 * BLOCK : 120 * BLOCK] = -1
    # Request 9: row 3 out of order.
    count = int((blocks[39] >= 0).sum())
    order = torch.arange(count - 1, -1, -1, device="cuda")
    blocks[39, :count] = blocks[39, order]
    slots[39, : count * BLOCK] = (
        slots[39, : count * BLOCK].view(count, BLOCK)[order].reshape(-1)
    )
    # Request 10: graph padding.
    blocks[40:44] = -1
    slots[40:44] = -1
    assert _union(blocks, slots, 4) == _reference_union(blocks, slots, 4)
    q = queries(slots.shape[0], 32)
    output = _launch(q, pool, slots, blocks, 4)
    expected = reference(q, pool.k_cache, pool.v_cache, slots, DIM**-0.5)
    _check(output, expected)
    assert torch.all(output[40:44] == 0)


# Graph padding and short unions leave splits without slots: they store no
# partial and the merge skips them, so stale scratch (NaN here, left in the
# allocator's blocks of the partials' sizes) never reaches an output, and
# padding requests produce zeros. Per-row kernel (8 requests) and union
# kernel (40 requests), 5 live requests each.
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("requests", [8, 40])
def test_decode_padding_and_empty_splits_leave_no_partials(cache_dtype, requests):
    live = 5
    pool = Pool(1024, cache_dtype, 33, requests, 2048)
    generator = torch.Generator(device="cuda").manual_seed(34)
    contexts = [40, 400, 900, 1400, 2040] + [8] * (requests - live)
    blocks, slots = _decode_selection(pool, contexts, 4, 1.0, generator)
    blocks[4 * live :] = -1
    slots[4 * live :] = -1
    q = queries(slots.shape[0], 35)
    metadata = _metadata(blocks, pool, 4)

    def run():
        return attend(q, pool.k_cache, pool.v_cache, slots, metadata, max_seqlen_q=4)

    clean = run()
    torch.cuda.synchronize()
    for _ in range(3):
        # Same-size blocks return to the allocator poisoned.
        for num_splits in range(1, 33):
            stale = torch.full(
                (q.shape[0], HEADS, num_splits, DIM), float("nan"), device="cuda"
            )
            del stale
        output = run()
        assert torch.equal(output, clean)
    expected = reference(q, pool.k_cache, pool.v_cache, slots, DIM**-0.5)
    _check(output, expected)
    assert torch.all(output[4 * live :] == 0)


def _check(output, expected):
    # BF16 P and outputs: the per-row kernel meets the same bound.
    torch.testing.assert_close(output.float(), expected, atol=4e-3, rtol=1e-2)


def _launch(q, pool, slots, blocks, query_rows, caches=None, output_gate=None):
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
        output_gate=output_gate,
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


# The output gate: bit for bit sigmoid_mul of the ungated output, from the
# merge of a split launch and from the attention kernel of an unsplit one
# (more than 256 requests).
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("requests", [16, 64, 272])
def test_decode_union_gates_like_sigmoid_mul(cache_dtype, requests):
    from tokenspeed_kernel.ops.activation.triton import sigmoid_mul

    pool = Pool(1200, cache_dtype, 21, requests, 1024)
    generator = torch.Generator(device="cuda").manual_seed(22)
    blocks, slots = _decode_selection(pool, [900] * requests, 4, 0.8, generator)
    rows = slots.shape[0]
    q = queries(rows, 23)
    # Gate logits as the model's projection packs them: a strided view.
    packed = (
        torch.randn((rows, q.shape[1], 2, DIM), generator=generator, device="cuda") * 3
    ).bfloat16()
    packed[0, 0, 1, :4] = torch.tensor(
        [float("inf"), float("-inf"), 90.0, -90.0], device="cuda"
    ).bfloat16()
    gate = packed.unbind(dim=2)[1]
    plain = _launch(q, pool, slots, blocks, 4)
    expected = sigmoid_mul(plain.reshape(rows, -1).clone(), gate).view_as(plain)
    assert torch.count_nonzero(expected) > expected.numel() // 2
    for layout in (gate, gate.contiguous()):
        gated = _launch(q, pool, slots, blocks, 4, output_gate=layout)
        assert torch.equal(gated.view(torch.int16), expected.view(torch.int16))


# The gate costs no launch: a captured decode call with ``output_gate``
# launches the attention kernels it launches without one and no separate
# gate kernel (counted by each kernel's pre-run hook while capturing), and
# every replay is sigmoid_mul of the ungated output, bit for bit. Per-row
# kernel (8 requests) and union kernel (40 requests) with graph padding.
@pytest.mark.parametrize(
    ("requests", "expected"),
    [
        (8, {"gluon_qsa_sparse_attention_gfx950": 1, "merge": 1}),
        (
            40,
            {
                "gluon_qsa_sparse_attention_decode_union_gfx950": 1,
                "gluon_qsa_sparse_attention_decode_gfx950": 1,
                "merge": 1,
            },
        ),
    ],
)
def test_decode_gate_adds_no_launch_to_a_captured_graph(requests, expected):
    live = requests - 3
    pool = Pool(1024, torch.bfloat16, 50, requests, 4096)
    generator = torch.Generator(device="cuda").manual_seed(51)
    blocks, slots = _decode_selection(pool, [1400] * requests, 4, 1.0, generator)
    blocks[4 * live :] = -1
    slots[4 * live :] = -1
    q = queries(slots.shape[0], 52)
    gate = (
        torch.randn((q.shape[0], HEADS, 2, DIM), generator=generator, device="cuda") * 3
    ).bfloat16()[:, :, 1]
    metadata = _metadata(blocks, pool, 4)

    def run(output_gate):
        return qsa_sparse_attention(
            q,
            pool.k_cache,
            pool.v_cache,
            slots,
            scale=DIM**-0.5,
            max_seqlen_q=4,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
            override=None,
            solution=None,
            sparse_metadata=metadata,
            output_gate=output_gate,
        )

    kernels = {
        "gluon_qsa_sparse_attention_gfx950": per_row_jit,
        "gluon_qsa_sparse_attention_decode_union_gfx950": (
            gluon_qsa_sparse_attention_decode_union_gfx950
        ),
        "gluon_qsa_sparse_attention_decode_gfx950": (
            gluon_qsa_sparse_attention_decode_gfx950
        ),
        "merge": gluon_qsa_sparse_attention_merge_gfx950,
        "sigmoid_mul": activation_triton._sigmoid_mul_kernel,
    }
    run(gate)  # warm outside the count
    launches = dict.fromkeys(kernels, 0)
    hooks = {}
    for name, kernel in kernels.items():

        def count(*args, _name=name, **kwargs):
            launches[_name] += 1

        hooks[name] = count
        kernel.pre_run_hooks.append(count)
    try:
        graph, gated = capture(lambda: run(gate))
    finally:
        for name, kernel in kernels.items():
            kernel.pre_run_hooks.remove(hooks[name])
    # capture() warms once and captures once.
    assert launches == {name: 2 * expected.get(name, 0) for name in kernels}, launches
    for seed in (53, 54):
        gate.copy_(torch.randn_like(gate.float()).bfloat16() * (seed - 50))
        q.copy_(queries(q.shape[0], seed))
        graph.replay()
        torch.cuda.synchronize()
        plain = run(None)
        reference_output = activation_triton.sigmoid_mul(
            plain.reshape(q.shape[0], -1).clone(), gate
        )
        assert torch.equal(
            gated.reshape(q.shape[0], -1).view(torch.int16),
            reference_output.view(torch.int16),
        )
    assert torch.all(gated[4 * live :] == 0)
