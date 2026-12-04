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
    launch_gluon_qsa_sparse_attention_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention_prefill import (  # noqa: E402
    gluon_qsa_sparse_attention_prefill_gfx950,
    launch_gluon_qsa_sparse_attention_prefill_gfx950,
)

_PAGE = 64
_BLOCK = 4
_TOPK_BLOCKS = 512
_WIDTH = _TOPK_BLOCKS * _BLOCK + _BLOCK - 1
_HEADS, _KV_HEADS, _DIM = 16, 2, 256


def _reference(q, k_cache, v_cache, selected_slots, scale, k_scale=1.0, v_scale=1.0):
    """fp32 softmax attention over each row's valid slots (fp32 math)."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = q.shape[1] // k_cache.shape[1]
    for row in range(q.shape[0]):
        slots = selected_slots[row][selected_slots[row] > 0].long()
        if slots.numel() == 0:
            continue
        keys = k_cache[slots].float() * k_scale
        values = v_cache[slots].float() * v_scale
        for kv in range(k_cache.shape[1]):
            heads = q[row, kv * group : (kv + 1) * group].float()
            probs = torch.softmax((heads @ keys[:, kv].T) * scale, dim=-1)
            out[row, kv * group : (kv + 1) * group] = probs @ values[:, kv]
    return out


class _Pool:
    """A paged KV pool and the page table of requests placed in it."""

    def __init__(self, num_pages, cache_dtype, seed, num_requests=1, max_tokens=4096):
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.max_tokens = max_tokens
        slots = num_pages * _PAGE
        self.k_cache = torch.randn(
            (slots, _KV_HEADS, _DIM), generator=self.generator, device="cuda"
        ).to(cache_dtype)
        self.v_cache = torch.randn(
            (slots, _KV_HEADS, _DIM), generator=self.generator, device="cuda"
        ).to(cache_dtype)
        # Slot 0 may hold NaN; slot 1 must be finite.
        self.k_cache[0] = float("nan")
        self.v_cache[0] = float("nan")
        pages_per_request = max_tokens // _PAGE
        order = torch.randperm(num_pages - 1, generator=self.generator, device="cuda")
        self.page_table = (order[: num_requests * pages_per_request] + 1).view(
            num_requests, pages_per_request
        )

    def slot(self, request, token):
        # Tokens past the request's pages only feed masked-out lookups.
        token = token.clamp(max=self.max_tokens - 1)
        return self.page_table[request, token // _PAGE] * _PAGE + token % _PAGE


def _prefill_selection(pool, request, first_position, rows, overlap, generator):
    """Selected slots of consecutive prefill rows of one request.

    Row ``p`` selects up to 512 distinct blocks below ``(p + 1) // 4``, then
    the in-progress group's tail. ``overlap`` is the share of a row's blocks
    drawn from a shared window pool (adjacent rows overlap as real text does);
    0 selects independent random blocks.
    """
    positions = first_position + torch.arange(rows, device="cuda")
    complete = (positions + 1) // _BLOCK
    blocks = torch.full((rows, _TOPK_BLOCKS), -1, dtype=torch.int64, device="cuda")
    shared = torch.randperm(
        int(complete.max()) + 1, generator=generator, device="cuda"
    )[: int(_TOPK_BLOCKS * 1.6)]
    for i in range(rows):
        count = min(_TOPK_BLOCKS, int(complete[i]))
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
    return _slots_from_blocks(pool, request, blocks, positions, complete)


def _slots_from_blocks(pool, request, blocks, positions, complete):
    rows = blocks.shape[0]
    members = torch.arange(_BLOCK, device="cuda")
    tokens = (blocks.clamp(min=0)[:, :, None] * _BLOCK + members).reshape(rows, -1)
    slots = pool.slot(request, tokens)
    valid = (blocks >= 0)[:, :, None].expand(-1, -1, _BLOCK).reshape(rows, -1)
    slots = torch.where(valid, slots, -1)
    tail_tokens = complete[:, None] * _BLOCK + torch.arange(_BLOCK - 1, device="cuda")
    tail = torch.where(
        tail_tokens <= positions[:, None], pool.slot(request, tail_tokens), -1
    )
    return torch.cat([slots, tail], dim=1).int().contiguous()


def _queries(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(
        (rows, _HEADS, _DIM), generator=generator, device="cuda"
    ).bfloat16()


def _check(output, expected, rows):
    # BF16 P and outputs: the per-row kernel meets the same bound.
    torch.testing.assert_close(output[rows], expected[rows], atol=4e-3, rtol=1e-2)


def _launch(q, pool, selected, cache_dtype):
    fp8 = cache_dtype == torch.float8_e4m3fn
    return launch_gluon_qsa_sparse_attention_prefill_gfx950(
        q,
        pool.k_cache,
        pool.v_cache,
        selected,
        scale=_DIM**-0.5,
        block_size=_BLOCK,
        page_size=_PAGE,
        k_scale=1.0 if fp8 else None,
        v_scale=1.0 if fp8 else None,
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
    pool = _Pool(1024, cache_dtype, seed=1)
    generator = torch.Generator(device="cuda").manual_seed(2)
    selected = _prefill_selection(pool, 0, first_position, rows, overlap, generator)
    q = _queries(rows, 3)
    output = _launch(q, pool, selected, cache_dtype)
    expected = _reference(q, pool.k_cache, pool.v_cache, selected, _DIM**-0.5)
    _check(output.float(), expected, slice(None))
    # The per-row kernel rounds the same way: same inputs, same bf16 steps.
    per_row = launch_gluon_qsa_sparse_attention_gfx950(
        q,
        pool.k_cache,
        pool.v_cache,
        selected,
        scale=_DIM**-0.5,
        max_seqlen_q=None,
        metadata_capacity_rows=None,
        k_scale=1.0 if cache_dtype == torch.float8_e4m3fn else None,
        v_scale=1.0 if cache_dtype == torch.float8_e4m3fn else None,
    )
    torch.testing.assert_close(output, per_row, atol=4e-3, rtol=1e-2)


# Rows with fewer selected blocks, holes inside a row, an empty row, a row of
# only tail slots and groups that straddle two requests with their own pages.
def test_prefill_groups_handle_short_empty_and_cross_request_rows():
    pool = _Pool(1024, torch.bfloat16, seed=4, num_requests=2)
    generator = torch.Generator(device="cuda").manual_seed(5)
    first = _prefill_selection(pool, 0, 3000, 11, 0.7, generator)
    second = _prefill_selection(pool, 1, 1200, 14, 0.7, generator)
    selected = torch.cat([first, second]).contiguous()
    selected[3, 400:500] = -1  # blocks dropped from a row
    selected[5, :] = -1  # a row without slots
    selected[7, : _TOPK_BLOCKS * _BLOCK] = -1  # tail only
    selected[9, 2048:] = -1  # no tail
    rows = selected.shape[0]
    q = _queries(rows, 6)
    output = _launch(q, pool, selected, torch.bfloat16)
    expected = _reference(q, pool.k_cache, pool.v_cache, selected, _DIM**-0.5)
    _check(output.float(), expected, slice(None))
    assert torch.all(output[5] == 0)


# A group whose rows share nothing (union of 8 x 512 blocks) fills the whole
# table.
def test_prefill_groups_without_overlap_fill_the_table():
    pool = _Pool(2048, torch.bfloat16, seed=7, max_tokens=32768)
    rows = 16
    # Row i selects blocks i, i + 16, ...: 16 rows, 512 distinct blocks each.
    blocks = torch.stack(
        [torch.arange(i, 16 * _TOPK_BLOCKS, 16, device="cuda") for i in range(rows)]
    )
    assert blocks.shape == (rows, _TOPK_BLOCKS)
    positions = torch.full((rows,), 32767, device="cuda")
    complete = (positions + 1) // _BLOCK
    selected = _slots_from_blocks(pool, 0, blocks, positions, complete)
    q = _queries(rows, 8)
    output = _launch(q, pool, selected, torch.bfloat16)
    expected = _reference(q, pool.k_cache, pool.v_cache, selected, _DIM**-0.5)
    _check(output.float(), expected, slice(None))


# Serving caches exceed 2 GiB: slots at the far end of a larger-than-2^31-byte
# cache, and a first-slot key hash that must not depend on small slot ids.
def test_prefill_groups_read_caches_beyond_2gib():
    pool = _Pool(33, torch.bfloat16, seed=9, max_tokens=2048)
    small = pool.k_cache.shape[0]
    slots = 2**31 // (_KV_HEADS * _DIM * 2) + 4 * small
    k_cache = torch.empty((slots, _KV_HEADS, _DIM), dtype=torch.bfloat16, device="cuda")
    v_cache = torch.empty_like(k_cache)
    k_cache[:2] = pool.k_cache[:2]
    v_cache[:2] = pool.v_cache[:2]
    k_cache[-small:] = pool.k_cache
    v_cache[-small:] = pool.v_cache
    generator = torch.Generator(device="cuda").manual_seed(10)
    rows = 24
    selected = _prefill_selection(pool, 0, 1500, rows, 0.8, generator)
    # Page 0 of the small pool is the NaN page, never selected.
    shift = slots - small
    selected = torch.where(selected > 0, selected + shift, selected).int()
    q = _queries(rows, 11)
    output = launch_gluon_qsa_sparse_attention_prefill_gfx950(
        q,
        k_cache,
        v_cache,
        selected,
        scale=_DIM**-0.5,
        block_size=_BLOCK,
        page_size=_PAGE,
        k_scale=None,
        v_scale=None,
    )
    expected = _reference(q, k_cache, v_cache, selected, _DIM**-0.5)
    _check(output.float(), expected, slice(None))
    assert int(selected.max()) > 2**31 // (_KV_HEADS * _DIM * 2)


def test_prefill_groups_do_not_recompile_per_batch():
    pool = _Pool(1024, torch.bfloat16, seed=12)
    generator = torch.Generator(device="cuda").manual_seed(13)
    selected = _prefill_selection(pool, 0, 2000, 300, 0.8, generator)

    def run(rows):
        _launch(
            _queries(rows, rows), pool, selected[:rows].contiguous(), torch.bfloat16
        )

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
            (rows, _TOPK_BLOCKS), dtype=torch.int32, device="cuda"
        ),
        block_table=pool.page_table.int(),
        token_to_request=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        query_positions=positions,
        query_start_loc=(0, rows),
        page_size=_PAGE,
        block_size=_BLOCK,
        workspace=None,
        seq_lens=torch.tensor([rows], dtype=torch.int32, device="cuda"),
    )


@pytest.mark.parametrize(
    ("rows", "max_seqlen_q", "with_metadata", "expected"),
    [
        (512, None, True, "gluon_qsa_sparse_attention_prefill_gfx950"),
        (4096, None, True, "gluon_qsa_sparse_attention_prefill_gfx950"),
        (511, None, True, "gluon_qsa_sparse_attention_gfx950"),
        (4096, 4, True, "gluon_qsa_sparse_attention_decode_gfx950"),
        (4096, 1, True, "gluon_qsa_sparse_attention_gfx950"),
        (4096, None, False, "gluon_qsa_sparse_attention_gfx950"),
    ],
)
def test_prefill_groups_are_selected_for_prefill_rows(
    rows, max_seqlen_q, with_metadata, expected
):
    pool = _Pool(1024, torch.bfloat16, seed=14, max_tokens=4096)
    q = _queries(rows, 15)
    selected = torch.zeros((rows, _WIDTH), dtype=torch.int32, device="cuda")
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


def test_prefill_groups_run_through_the_op():
    pool = _Pool(1024, torch.bfloat16, seed=16, max_tokens=4096)
    generator = torch.Generator(device="cuda").manual_seed(17)
    rows = 520
    selected = _prefill_selection(pool, 0, 3000, rows, 0.8, generator)
    q = _queries(rows, 18)
    output = qsa_sparse_attention(
        q,
        pool.k_cache,
        pool.v_cache,
        selected,
        scale=_DIM**-0.5,
        max_seqlen_q=None,
        metadata_capacity_rows=None,
        k_scale=None,
        v_scale=None,
        override=None,
        solution=None,
        sparse_metadata=_metadata(rows, pool),
    )
    expected = _reference(q, pool.k_cache, pool.v_cache, selected, _DIM**-0.5)
    check = torch.tensor([0, 1, 7, 8, 255, 256, 511, 512, 519], device="cuda")
    _check(output.float(), expected, check)


def test_prefill_groups_reject_blocks_crossing_pages():
    pool = _Pool(65, torch.bfloat16, seed=19)
    selected = torch.zeros((8, _WIDTH), dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="cross cache pages"):
        launch_gluon_qsa_sparse_attention_prefill_gfx950(
            _queries(8, 20),
            pool.k_cache,
            pool.v_cache,
            selected,
            scale=0.0625,
            block_size=_BLOCK,
            page_size=_PAGE + 2,
            k_scale=None,
            v_scale=None,
        )


# A graph captured at a fixed row extent replays any live rows: the slots are
# read on device, and padding rows (no valid slot) produce zeros.
def test_prefill_groups_replay_in_a_captured_graph():
    pool = _Pool(1024, torch.bfloat16, seed=21, max_tokens=4096)
    rows = 520
    generator = torch.Generator(device="cuda").manual_seed(22)
    q = _queries(rows, 23)
    selected = _prefill_selection(pool, 0, 3000, rows, 0.8, generator)
    metadata = _metadata(rows, pool)

    def run(selected_slots):
        return qsa_sparse_attention(
            q,
            pool.k_cache,
            pool.v_cache,
            selected_slots,
            scale=_DIM**-0.5,
            max_seqlen_q=None,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
            override=None,
            solution=None,
            sparse_metadata=metadata,
        )

    buffer = selected.clone()
    run(buffer)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(buffer)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(buffer)
    for live in (rows, 301, 9):
        replayed = _prefill_selection(pool, 0, 2000 + live, rows, 0.6, generator)
        replayed[live:] = -1
        buffer.copy_(replayed)
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference(
            q[:live], pool.k_cache, pool.v_cache, replayed[:live], _DIM**-0.5
        )
        _check(captured[:live].float(), expected, slice(None))
        assert torch.count_nonzero(captured[live:]) == 0
