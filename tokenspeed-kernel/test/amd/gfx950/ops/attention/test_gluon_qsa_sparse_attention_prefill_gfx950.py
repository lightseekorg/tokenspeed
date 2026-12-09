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

"""GFX950 Gluon QSA prefill row-group sparse attention checks."""

from __future__ import annotations

import pytest
import torch
from qsa_sparse_helpers import (
    BLOCK,
    DIM,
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

from tokenspeed_kernel.ops.attention.qsa import (  # noqa: E402
    select_qsa_sparse_attention_kernel,
)
from tokenspeed_kernel.ops.attention.qsa.metadata import (  # noqa: E402
    QSASparseMetadata,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention_prefill import (  # noqa: E402
    gluon_qsa_sparse_attention_prefill_gfx950,
    launch_gluon_qsa_sparse_attention_prefill_gfx950,
)


def _prefill_selection(pool, request, first_position, rows, overlap, generator):
    """Selected slots of consecutive prefill rows of one request.

    Row ``p`` selects up to 512 distinct blocks below ``(p + 1) // 4``, then
    the in-progress group's tail. ``overlap`` is the share of a row's blocks
    drawn from a shared window pool (adjacent rows overlap as real text does);
    0 selects independent random blocks.
    """
    positions = first_position + torch.arange(rows, device="cuda")
    complete = (positions + 1) // BLOCK
    blocks = torch.full((rows, TOPK_BLOCKS), -1, dtype=torch.int64, device="cuda")
    shared = torch.randperm(
        int(complete.max()) + 1, generator=generator, device="cuda"
    )[: int(TOPK_BLOCKS * 1.6)]
    for i in range(rows):
        count = min(TOPK_BLOCKS, int(complete[i]))
        if count == 0:
            continue
        own_shared = shared[shared < complete[i]]
        want_shared = int(count * overlap)
        picked = own_shared[
            torch.randperm(own_shared.numel(), generator=generator, device="cuda")[
                :want_shared
            ]
        ]
        pool_ids = torch.randperm(int(complete[i]), generator=generator, device="cuda")
        rest = pool_ids[~torch.isin(pool_ids, picked)][: count - picked.numel()]
        chosen = torch.cat([picked, rest]).sort().values
        blocks[i, : chosen.numel()] = chosen
    return slots_from_blocks(pool, request, blocks, positions)


def _check(output, expected, rows):
    # BF16 P and outputs: the per-row kernel meets the same bound.
    torch.testing.assert_close(output[rows], expected[rows], atol=4e-3, rtol=1e-2)


def _launch(q, pool, selected, caches=None, page_size=PAGE):
    k_cache, v_cache = caches or (pool.k_cache, pool.v_cache)
    return launch_gluon_qsa_sparse_attention_prefill_gfx950(
        q,
        k_cache,
        v_cache,
        selected,
        scale=DIM**-0.5,
        block_size=BLOCK,
        page_size=page_size,
        **fp8_scales(k_cache.dtype),
    )


# Rows of one request at a context of several thousand tokens: neighbouring
# rows select overlapping blocks (0.8 shared), independent blocks (no overlap
# beyond chance), the start of a request (fewer than 512 complete blocks, tails
# of every length), and a ragged last group (rows not a multiple of eight).
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    ("first_position", "rows", "overlap"),
    [
        pytest.param(2800, 67, 0.8, id="overlapping-ragged"),
        pytest.param(2800, 64, 0.0, id="independent"),
        pytest.param(0, 40, 0.5, id="request-start"),
        pytest.param(1990, 33, 1.0, id="all-shared"),
    ],
)
def test_prefill_groups_match_reference(cache_dtype, first_position, rows, overlap):
    pool = Pool(1024, cache_dtype, seed=1)
    generator = torch.Generator(device="cuda").manual_seed(2)
    selected = _prefill_selection(pool, 0, first_position, rows, overlap, generator)
    q = queries(rows, 3)
    output = _launch(q, pool, selected)
    expected = reference(q, pool.k_cache, pool.v_cache, selected, DIM**-0.5)
    _check(output.float(), expected, slice(None))
    # The per-row kernel rounds the same way: same inputs, same bf16 steps.
    per_row = per_row_kernel(q, pool.k_cache, pool.v_cache, selected)
    torch.testing.assert_close(output, per_row, atol=4e-3, rtol=1e-2)


# Rows with fewer selected blocks, holes inside a row, an empty row, a row of
# only tail slots and groups that straddle two requests with their own pages.
def test_prefill_groups_handle_short_empty_and_cross_request_rows():
    pool = Pool(1024, torch.bfloat16, seed=4, num_requests=2)
    generator = torch.Generator(device="cuda").manual_seed(5)
    first = _prefill_selection(pool, 0, 3000, 11, 0.7, generator)
    second = _prefill_selection(pool, 1, 1200, 14, 0.7, generator)
    selected = torch.cat([first, second]).contiguous()
    selected[3, 400:500] = -1  # blocks dropped from a row
    selected[5, :] = -1  # a row without slots
    selected[7, : TOPK_BLOCKS * BLOCK] = -1  # tail only
    selected[9, 2048:] = -1  # no tail
    rows = selected.shape[0]
    q = queries(rows, 6)
    output = _launch(q, pool, selected)
    expected = reference(q, pool.k_cache, pool.v_cache, selected, DIM**-0.5)
    _check(output.float(), expected, slice(None))
    assert torch.all(output[5] == 0)


# Short requests at their start: rows below position 3 select no complete
# block, only their in-progress group. Whole groups of such rows (no union
# tile at all) attend their tails, next to a group that does select blocks.
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_prefill_groups_of_tail_only_rows_attend_their_tails(cache_dtype):
    starts = 6
    pool = Pool(1024, cache_dtype, seed=24, num_requests=starts + 1)
    generator = torch.Generator(device="cuda").manual_seed(25)
    selected = torch.cat(
        [
            _prefill_selection(pool, request, 0, BLOCK - 1, 0.0, generator)
            for request in range(starts)
        ]
        + [_prefill_selection(pool, starts, 2000, 9, 0.7, generator)]
    ).contiguous()
    tail_only = starts * (BLOCK - 1)
    # Two whole groups and the start of a third hold only tails.
    assert tail_only > 16
    assert torch.all(selected[:tail_only, : TOPK_BLOCKS * BLOCK] <= 0)
    assert torch.all(selected[:tail_only, TOPK_BLOCKS * BLOCK] > 0)
    rows = selected.shape[0]
    q = queries(rows, 26)
    output = _launch(q, pool, selected)
    expected = reference(q, pool.k_cache, pool.v_cache, selected, DIM**-0.5)
    _check(output.float(), expected, slice(None))
    per_row = per_row_kernel(q, pool.k_cache, pool.v_cache, selected)
    torch.testing.assert_close(output, per_row, atol=4e-3, rtol=1e-2)


# A group whose rows share nothing (union of 8 x 512 blocks) fills the whole
# table.
def test_prefill_groups_without_overlap_fill_the_table():
    pool = Pool(2048, torch.bfloat16, seed=7, max_tokens=32768)
    rows = 16
    # Row i selects blocks i, i + 16, ...: 16 rows, 512 distinct blocks each.
    blocks = torch.stack(
        [torch.arange(i, 16 * TOPK_BLOCKS, 16, device="cuda") for i in range(rows)]
    )
    assert blocks.shape == (rows, TOPK_BLOCKS)
    positions = torch.full((rows,), 32767, device="cuda")
    selected = slots_from_blocks(pool, 0, blocks, positions)
    q = queries(rows, 8)
    output = _launch(q, pool, selected)
    expected = reference(q, pool.k_cache, pool.v_cache, selected, DIM**-0.5)
    _check(output.float(), expected, slice(None))


# Serving caches exceed 2 GiB: slots at the far end of a larger-than-2^31-byte
# cache, and a first-slot key hash that must not depend on small slot ids.
def test_prefill_groups_read_caches_beyond_2gib():
    pool = Pool(33, torch.bfloat16, seed=9, max_tokens=2048)
    k_cache, v_cache, shift = pool.beyond_2gib()
    generator = torch.Generator(device="cuda").manual_seed(10)
    rows = 24
    selected = _prefill_selection(pool, 0, 1500, rows, 0.8, generator)
    # Page 0 of the small pool is the NaN page, never selected.
    selected = torch.where(selected > 0, selected + shift, selected).int()
    q = queries(rows, 11)
    output = _launch(q, pool, selected, (k_cache, v_cache))
    expected = reference(q, k_cache, v_cache, selected, DIM**-0.5)
    _check(output.float(), expected, slice(None))
    assert int(selected.max()) > INT32_SLOTS


def test_prefill_groups_do_not_recompile_per_batch():
    pool = Pool(1024, torch.bfloat16, seed=12)
    generator = torch.Generator(device="cuda").manual_seed(13)
    selected = _prefill_selection(pool, 0, 2000, 300, 0.8, generator)

    def run(rows):
        _launch(queries(rows, rows), pool, selected[:rows].contiguous())

    for rows in (8, 100):
        run(rows)
    with assert_no_triton_compile(gluon_qsa_sparse_attention_prefill_gfx950):
        for rows in (1, 7, 9, 17, 64, 129, 256, 299, 300):
            run(rows)


# The registry picks the row-group kernel for prefill rows with logical
# metadata from 512 rows on, the decode union kernel for verify rows, and
# keeps the per-row kernel for one-row decode, small prefills and calls
# without metadata.
def _metadata(rows, pool):
    positions = torch.arange(rows, dtype=torch.int32, device="cuda")
    return QSASparseMetadata(
        selected_blocks=torch.zeros(
            (rows, TOPK_BLOCKS), dtype=torch.int32, device="cuda"
        ),
        block_table=pool.page_table.int(),
        token_to_request=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        query_positions=positions,
        query_start_loc=(0, rows),
        page_size=PAGE,
        block_size=BLOCK,
        workspace=None,
        seq_lens=torch.tensor([rows], dtype=torch.int32, device="cuda"),
    )


@pytest.mark.parametrize(
    ("rows", "max_seqlen_q", "with_metadata", "expected"),
    [
        (512, None, True, "gluon_qsa_sparse_attention_prefill_gfx950"),
        (4096, None, True, "gluon_qsa_sparse_attention_prefill_gfx950"),
        (511, None, True, "gluon_qsa_sparse_attention_gfx950"),
        (4096, None, False, "gluon_qsa_sparse_attention_gfx950"),
        (4096, 4, True, "gluon_qsa_sparse_attention_decode_gfx950"),
        (4096, 1, True, "gluon_qsa_sparse_attention_gfx950"),
    ],
)
def test_prefill_groups_are_selected_for_prefill_rows(
    rows, max_seqlen_q, with_metadata, expected
):
    pool = Pool(1024, torch.bfloat16, seed=14, max_tokens=4096)
    q = queries(rows, 15)
    selected = torch.zeros((rows, WIDTH), dtype=torch.int32, device="cuda")
    kernel = select_qsa_sparse_attention_kernel(
        q,
        pool.k_cache,
        pool.v_cache,
        selected,
        max_seqlen_q=max_seqlen_q,
        k_scale=None,
        v_scale=None,
        sparse_metadata=_metadata(rows, pool) if with_metadata else None,
        override=None,
        solution=None,
    )
    assert kernel.name == expected


def test_prefill_groups_reject_blocks_crossing_pages():
    pool = Pool(65, torch.bfloat16, seed=19)
    selected = torch.zeros((8, WIDTH), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="cross cache pages"):
        _launch(queries(8, 20), pool, selected, page_size=PAGE + 2)


# The union's hash table needs a power-of-two block count that fills the
# workgroup's lanes and fits its shared memory: other selection widths are
# rejected before any compile.
@pytest.mark.parametrize("num_blocks", [384, 16, 2048])
def test_prefill_groups_reject_unsupported_block_counts(num_blocks):
    pool = Pool(65, torch.bfloat16, seed=27)
    width = num_blocks * BLOCK + BLOCK - 1
    selected = torch.zeros((8, width), dtype=torch.int32, device="cuda")
    with assert_no_triton_compile(gluon_qsa_sparse_attention_prefill_gfx950):
        with pytest.raises(ValueError, match="power-of-two block count"):
            _launch(queries(8, 28), pool, selected)


# Block counts other than the indexer's 512, at both ends of the range.
@pytest.mark.parametrize("num_blocks", [32, 1024])
def test_prefill_groups_match_reference_at_other_block_counts(num_blocks):
    pool = Pool(1024, torch.bfloat16, seed=29, max_tokens=16384)
    generator = torch.Generator(device="cuda").manual_seed(30)
    rows = 21
    positions = 16000 + torch.arange(rows, device="cuda")
    blocks = torch.stack(
        [
            torch.randperm(3000, generator=generator, device="cuda")[:num_blocks]
            .sort()
            .values
            for _ in range(rows)
        ]
    )
    blocks[4, num_blocks // 2 :] = -1
    selected = slots_from_blocks(pool, 0, blocks, positions)
    q = queries(rows, 31)
    output = _launch(q, pool, selected)
    per_row = per_row_kernel(q, pool.k_cache, pool.v_cache, selected)
    torch.testing.assert_close(output, per_row, atol=4e-3, rtol=1e-2)
    expected = reference(q, pool.k_cache, pool.v_cache, selected, DIM**-0.5)
    _check(output.float(), expected, slice(None))


# A graph captured at a fixed row extent replays any live rows: the slots are
# read on device, and padding rows (no valid slot) produce zeros.
def test_prefill_groups_replay_in_a_captured_graph():
    pool = Pool(1024, torch.bfloat16, seed=21, max_tokens=4096)
    rows = 520
    generator = torch.Generator(device="cuda").manual_seed(22)
    q = queries(rows, 23)
    selected = _prefill_selection(pool, 0, 3000, rows, 0.8, generator)
    metadata = _metadata(rows, pool)

    def run(selected_slots):
        return attend(q, pool.k_cache, pool.v_cache, selected_slots, metadata)

    buffer = selected.clone()
    graph, captured = capture(lambda: run(buffer))
    for live in (rows, 301, 9):
        replayed = _prefill_selection(pool, 0, 2000 + live, rows, 0.6, generator)
        replayed[live:] = -1
        buffer.copy_(replayed)
        graph.replay()
        torch.cuda.synchronize()
        expected = reference(
            q[:live], pool.k_cache, pool.v_cache, replayed[:live], DIM**-0.5
        )
        _check(captured[:live].float(), expected, slice(None))
        assert torch.count_nonzero(captured[live:]) == 0


# The row-group kernel does not gate: the op runs the separate sigmoid_mul
# after it, and the result is that of the ungated call.
def test_prefill_groups_are_gated_by_the_op():
    from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
    from tokenspeed_kernel.ops.attention.qsa import qsa_sparse_attention

    pool = Pool(1024, torch.bfloat16, seed=31, max_tokens=4096)
    rows = 520
    generator = torch.Generator(device="cuda").manual_seed(32)
    q = queries(rows, 33)
    selected = _prefill_selection(pool, 0, 3000, rows, 0.8, generator)
    metadata = _metadata(rows, pool)
    gate = (
        (
            torch.randn((rows, q.shape[1], 2, DIM), generator=generator, device="cuda")
            * 3
        )
        .bfloat16()
        .unbind(dim=2)[1]
    )
    plain = attend(q, pool.k_cache, pool.v_cache, selected, metadata)
    expected = sigmoid_mul(plain.reshape(rows, -1).clone(), gate).view_as(plain)
    gated = qsa_sparse_attention(
        q,
        pool.k_cache,
        pool.v_cache,
        selected,
        scale=DIM**-0.5,
        max_seqlen_q=None,
        metadata_capacity_rows=None,
        k_scale=None,
        v_scale=None,
        override=None,
        solution=None,
        sparse_metadata=metadata,
        output_gate=gate,
    )
    assert gated.shape == plain.shape
    assert torch.equal(gated.view(torch.int16), expected.view(torch.int16))
    assert not torch.equal(gated, plain)
