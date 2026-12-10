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

"""GFX1250 DSA scoring of mxfp4 queries over mxfp4 index-K pages.

The pages are DSV4.1's 68-byte index rows, page planar, as on GFX950
(``test_gluon_dsa_mxfp4_index_k.py``). The writer must match DSV4.1's
``cache_pack`` byte for byte; the grouped rows scorer's scaled WMMA must
score decode, prefill and owned rows as FP32 over the ``cache_unpack``
queries and keys (E2M1 times a power of two is exact, so only the summation
order differs); and the decode, prefill and index-candidate facades must
reach it only when the caller names the format.
"""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.ops.attention import dsa as dsa_ops
from tokenspeed_kernel.ops.attention.dsv41.triton import cache_pack, cache_unpack
from tokenspeed_kernel.ops.kvcache.triton import index_k_layernorm_fp8_scatter
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD GFX1250 is required for the mxfp4 grouped rows scorer",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa import (  # isort: skip
    owned_rows_logits,
    sparse_mla,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.owned_rows_logits import (  # isort: skip
    launch_gluon_dsa_owned_rows_logits_gfx1250,
)

_PAGE, _DIM, _SCALE = 64, 128, 0.0123


def _mxfp4_plane(keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[slots, 128]`` keys as a packed ``[slots, 68]`` page-planar plane,
    and the keys it dequantizes to."""
    packed = cache_pack(keys, "index", None).view(-1, _PAGE, 68)
    plane = torch.cat(
        (
            packed[:, :, :64].reshape(-1, _PAGE * 64),
            packed[:, :, 64:].reshape(-1, _PAGE * 4),
        ),
        dim=1,
    ).view(-1, 68)
    return plane.contiguous(), cache_unpack(packed.view(-1, 68), "index", None).float()


def _mxfp4_query(tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """32-head mxfp4 query codes and scale words, and the queries they
    dequantize to."""
    q = torch.randn(tokens, 32, _DIM, device="cuda", dtype=torch.bfloat16) * 3
    codes, scales = dsa_ops.dsa_quantize_index_query_mxfp4(q)
    packed = cache_pack(q.reshape(-1, _DIM), "index", None)
    values = cache_unpack(packed, "index", None).float().view(tokens, 32, _DIM)
    return codes, scales, values


def _random_plane(pages: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )


def _reference(values, weights, keys):
    dots = torch.einsum("thd,nd->thn", values, keys)
    return _SCALE * (torch.relu(dots) * weights[:, :, None]).sum(1)


def _assert_scores(got: torch.Tensor, want: torch.Tensor) -> None:
    assert (got - want).abs().max().item() <= 1e-5 * want.abs().max().item() + 1e-6


@pytest.fixture
def captured_logits(monkeypatch):
    logits = []
    select = sparse_mla._dsa_topk_indices

    def spy(scores, *args, **kwargs):
        logits.append(scores.clone())
        return select(scores, *args, **kwargs)

    monkeypatch.setattr(sparse_mla, "_dsa_topk_indices", spy)
    return logits


@pytest.mark.parametrize("masked", [False, True])
def test_writer_matches_dsv41_codec(masked):
    torch.manual_seed(3)
    pages, tokens = 12, 500
    x = torch.randn(tokens, 160, device="cuda", dtype=torch.bfloat16)[:, :_DIM] * 3
    weight = torch.rand(_DIM, device="cuda") + 0.5
    bias = torch.randn(_DIM, device="cuda") * 0.1
    loc = torch.randperm(pages * _PAGE, device="cuda")[:tokens]
    mask = torch.rand(tokens, device="cuda") > 0.3 if masked else None
    buf = torch.full((pages * _PAGE, 68), 0xA5, device="cuda", dtype=torch.uint8)
    index_k_layernorm_fp8_scatter(
        buf,
        x,
        weight,
        bias,
        loc,
        eps=1e-6,
        page_size=_PAGE,
        group_size=32,
        write_mask=mask,
        index_k_format="mxfp4",
    )
    normed = torch.nn.functional.layer_norm(x.float(), (_DIM,), weight, bias, 1e-6)
    rows = torch.full_like(buf, 0xA5)
    keep = slice(None) if mask is None else mask
    rows[loc[keep]] = cache_pack(normed.bfloat16()[keep].float(), "index", None)
    rows = rows.view(pages, _PAGE, 68)
    want = torch.cat(
        (rows[:, :, :64].reshape(pages, -1), rows[:, :, 64:].reshape(pages, -1)), 1
    )
    assert torch.equal(buf.view(pages, -1), want)


def test_selects_mxfp4_leaves():
    signature = format_signature(
        q=dsa_ops.MXFP4_INDEX_QUERY_FORMAT,
        weights=dense_tensor_format(torch.bfloat16),
    )
    traits = {
        "logits_dtype": torch.float32,
        "index_heads": 32,
        "head_dim": _DIM,
        "page_size": _PAGE,
        "index_k_format": "mxfp4",
        "index_k_layout": "packed",
    }
    for mode in ("dsa_decode_topk", "dsa_prefill_topk", "dsa_index_candidates"):
        mode_traits = dict(traits)
        if mode != "dsa_index_candidates":
            mode_traits["topk"] = 2048
        kernel = select_kernel("attention", mode, signature, traits=mode_traits)
        assert kernel.name.endswith("_mxfp4_gfx1250"), (mode, kernel.name)


# One request (the single-request kernel) and four (the balanced kernel), at
# every row-block width; 6 is MTP's five drafts, padded to an 8-row block.
# 24 MTP requests stream their pages through the key ring and score the six
# rows as a four-row and a two-row block; 8-row groups take the ring at any
# request count.
@pytest.mark.parametrize(
    ("requests", "q_len"),
    [(1, 1), (4, 1), (4, 2), (4, 4), (1, 6), (4, 6), (1, 8), (4, 8), (24, 6)],
)
def test_decode_scores(captured_logits, requests, q_len):
    torch.manual_seed(0)
    pages = 96
    plane, keys = _random_plane(pages)
    seq_lens = torch.tensor(
        ([3000, 777, 4100, 64] + [6, 65, 1023, 4096, 129, 2500] * 4)[:requests],
        device="cuda",
        dtype=torch.int32,
    )
    table = torch.stack(
        [torch.randperm(pages, device="cuda")[:66] for _ in range(requests)]
    ).to(torch.int32)
    q, q_scales, values = _mxfp4_query(requests * q_len)
    weights = torch.rand(requests * q_len, 32, device="cuda")
    common = dict(
        page_size=_PAGE,
        topk=2048,
        softmax_scale=_SCALE,
        batch_invariant=False,
        q_len_per_req=q_len,
        index_k_cache=plane,
        q_scales=q_scales,
        slot_order="selection",
    )
    dsa_ops.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        table,
        index_k_format="mxfp4",
        **common,
        logits_dtype=torch.float32,
    )
    (logits,) = captured_logits
    offsets = torch.arange(_PAGE, device="cuda")
    for row in range(requests * q_len):
        req = row // q_len
        visible = int(seq_lens[req]) - (q_len - 1) + row % q_len
        slots = (table[req].long()[:, None] * _PAGE + offsets).reshape(-1)[:visible]
        want = _reference(values[row : row + 1], weights[row : row + 1], keys[slots])
        _assert_scores(logits[row, :visible], want[0])
    # The same bytes read as fp8_scaled select no scorer.
    with pytest.raises(NoKernelFoundError):
        dsa_ops.dsa_decode_topk(
            q, weights, seq_lens, table, **common, logits_dtype=torch.float32
        )


# One chunk, and logits capped to three chunks of 100 rows.
@pytest.mark.parametrize("max_logits_bytes", [None, 100 * 3000 * 4])
def test_prefill_scores(captured_logits, max_logits_bytes):
    torch.manual_seed(1)
    pages, rows, tokens = 80, 3000, 300
    plane, keys = _random_plane(pages)
    workspace = torch.randperm(pages * _PAGE, device="cuda")[:rows]
    q, q_scales, values = _mxfp4_query(tokens)
    weights = torch.rand(tokens, 32, device="cuda")
    ends = torch.randint(1, rows + 1, (tokens,), device="cuda", dtype=torch.int32)
    starts = (ends // 3).to(torch.int32)
    sparse_mla.launch_gluon_dsa_prefill_topk_standard_gfx1250(
        q,
        weights,
        workspace,
        starts,
        ends,
        topk=2048,
        softmax_scale=_SCALE,
        index_k_cache=plane,
        page_size=_PAGE,
        q_scales=q_scales,
        max_logits_bytes=max_logits_bytes,
        index_k_format="mxfp4",
    )
    logits = torch.cat(captured_logits)
    assert len(captured_logits) == (1 if max_logits_bytes is None else 3)
    columns = torch.arange(rows, device="cuda")[None]
    live = (columns >= starts[:, None]) & (columns < ends[:, None])
    want = _reference(values, weights, keys[workspace])
    _assert_scores(torch.where(live, logits, 0.0), torch.where(live, want, 0.0))


def test_prefill_rows_count_nan_head_scores_as_zero():
    # NaN UE8M0 scales (0xFF) for some keys and for one query head: those head
    # scores add zero to their rows' logits, as negative ones do.
    torch.manual_seed(4)
    pages, rows, tokens = 8, 512, 16
    plane, keys = _random_plane(pages)
    page_bytes = plane.view(-1, _PAGE * 68)
    for slot in (5, 100, 333):
        base = _PAGE * 64 + 4 * (slot % _PAGE)
        page_bytes[slot // _PAGE, base : base + 4] = 0xFF
        keys[slot] = float("nan")
    workspace = torch.randperm(pages * _PAGE, device="cuda")[:rows]
    q, q_scales, values = _mxfp4_query(tokens)
    q_scales.view(torch.uint8).view(tokens, 32, -1)[3, 7] = 0xFF
    values[3, 7] = float("nan")
    weights = torch.rand(tokens, 32, device="cuda")
    starts = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    ends = torch.full((tokens,), rows, device="cuda", dtype=torch.int32)
    logits = owned_rows_logits.launch_gluon_dsa_prefill_rows_logits_gfx1250(
        q,
        q_scales,
        weights,
        plane,
        workspace,
        starts,
        ends,
        page_size=_PAGE,
        softmax_scale=_SCALE,
    )
    dots = torch.einsum("thd,nd->thn", values, keys[workspace]).nan_to_num(nan=0.0)
    want = _SCALE * (torch.relu(dots) * weights[:, :, None]).sum(1)
    assert torch.isfinite(logits).all()
    _assert_scores(logits, want)


# Four sequences, each row over its own sequence's history: given the host
# row lengths, the prefill facade scores into logits as wide as the longest
# row (the wide plan's 65536 here) and selects the same columns in the same
# order, also given the sequences' first rows, which keep the scorer's
# 16-row groups within sequences. 12 rows per sequence: 16-row groups
# straddle two sequences and the split plan selects; 75: one program per
# row, or with the cap 100 rows per pass of the workspace-wide logits and 244
# of the narrower ones.
@pytest.mark.parametrize(
    ("rows_per_sequence", "capped"), [(12, False), (75, False), (75, True)]
)
def test_prefill_sequences_select_from_row_logits(
    captured_logits, rows_per_sequence, capped
):
    torch.manual_seed(5)
    sequences, history = 4, 40000
    span = history + rows_per_sequence
    width = sequences * span
    pages = -(-width // _PAGE)
    plane, _ = _random_plane(pages)
    workspace = torch.randperm(pages * _PAGE, device="cuda")[:width]
    tokens = sequences * rows_per_sequence
    q, q_scales, _ = _mxfp4_query(tokens)
    weights = torch.rand(tokens, 32, device="cuda")
    rows = torch.arange(tokens)
    starts_cpu = rows // rows_per_sequence * span
    lens_cpu = history + rows % rows_per_sequence + 1
    common = dict(
        topk=2048,
        softmax_scale=_SCALE,
        batch_invariant=False,
        index_k_cache=plane,
        page_size=_PAGE,
        q_scales=q_scales,
        max_logits_bytes=100 * width * 4 if capped else None,
        slot_order="selection",
        index_k_format="mxfp4",
        logits_dtype=torch.float32,
    )
    args = (
        q,
        weights,
        workspace,
        starts_cpu.to(device="cuda", dtype=torch.int32),
        (starts_cpu + lens_cpu).to(device="cuda", dtype=torch.int32),
    )
    want, want_lens = dsa_ops.dsa_prefill_topk(*args, **common)
    passes = len(captured_logits)
    for first_rows in (
        None,
        tuple(range(rows_per_sequence, tokens, rows_per_sequence)),
    ):
        got, got_lens = dsa_ops.dsa_prefill_topk(
            *args, candidate_lens_cpu=lens_cpu, request_first_rows=first_rows, **common
        )
        assert torch.equal(got_lens, want_lens)
        assert torch.equal(got, want)
    assert {logits.shape[1] for logits in captured_logits[:passes]} == {width}
    assert {logits.shape[1] for logits in captured_logits[passes:]} == {65536}


# The grouped scorer's row table for a pass's rows [start, end) given the
# rows at which another request's rows begin: a group starts at every
# request's first row and every 16 rows within one, so no group holds two
# requests' rows; no table where every request begins on a 16-row boundary
# of the pass. The test above checks those selections against the
# full-width logits' at 12 and 75 rows per sequence.
@pytest.mark.parametrize(
    ("first_rows", "start", "end", "groups"),
    [
        ((12, 24, 36), 0, 48, [0, 12, 24, 36, 48]),
        ((40,), 0, 80, [0, 16, 32, 40, 56, 72, 80]),
        ((32, 48), 0, 96, None),
        ((), 0, 75, None),
        ((40, 300), 32, 96, [0, 8, 24, 40, 56, 64]),
        ((40, 300), 24, 96, None),
    ],
)
def test_prefill_row_groups_follow_the_requests(first_rows, start, end, groups):
    group, device = owned_rows_logits._PREFILL_ROWS, torch.device("cuda")
    table = sparse_mla._request_group_rows(first_rows, start, end, group, device)
    if groups is None:
        assert table is None
    else:
        assert table.dtype == torch.int32 and table.tolist() == groups
        again = sparse_mla._request_group_rows(first_rows, start, end, group, device)
        assert again is table


# KVP's owned pages: single rows, and MTP verify groups of six (and eight)
# whose rows see one more key each.
@pytest.mark.parametrize(
    ("requests", "group"), [(8, 1), (512, 1), (1, 6), (40, 6), (3, 8)]
)
def test_owned_rows_scores(requests, group):
    torch.manual_seed(2)
    pages, owned_pages = 64, 20
    plane, keys = _random_plane(pages)
    rows = requests * group
    q, q_scales, values = _mxfp4_query(rows)
    weights = torch.rand(rows, 32, device="cuda")
    owned = torch.randperm(pages, device="cuda")[:owned_pages].to(torch.int32)
    table = owned[None].expand(rows, -1).contiguous()
    last = torch.randint(group, owned_pages * _PAGE + 1, (requests,), device="cuda")
    lengths = (
        (last[:, None] - (group - 1) + torch.arange(group, device="cuda")[None])
        .reshape(-1)
        .to(torch.int32)
    )
    logits = launch_gluon_dsa_owned_rows_logits_gfx1250(
        q,
        q_scales,
        weights,
        plane,
        table,
        lengths,
        page_size=_PAGE,
        softmax_scale=_SCALE,
        query_group_size=group,
    )
    slots = (
        owned.long()[:, None] * _PAGE + torch.arange(_PAGE, device="cuda")
    ).reshape(-1)
    want = _reference(values, weights, keys[slots])
    live = torch.arange(want.shape[1], device="cuda")[None] < lengths[:, None]
    _assert_scores(torch.where(live, logits, 0.0), torch.where(live, want, 0.0))


# NaN UE8M0 scales (0xFF) for some keys and for one query head: those head
# scores add zero to the decode rows' logits, as negative ones do (and as in
# prefill): KVP owned rows in balanced groups of six (ring and register
# tiles), single rows, one request's verify rows, and decode rows over a
# block table.
@pytest.mark.parametrize(
    ("requests", "group", "seq_lens"),
    [(40, 6, False), (3, 6, False), (8, 1, False), (1, 8, False), (3, 8, True)],
)
def test_decode_rows_count_nan_head_scores_as_zero(requests, group, seq_lens):
    torch.manual_seed(8)
    pages, owned_pages = 64, 20
    plane, keys = _random_plane(pages)
    owned = torch.randperm(pages, device="cuda")[:owned_pages].to(torch.int32)
    page_bytes = plane.view(-1, _PAGE * 68)
    for page, key in ((0, 5), (3, 40), (11, 63)):
        slot = int(owned[page]) * _PAGE + key
        base = _PAGE * 64 + 4 * key
        page_bytes[slot // _PAGE, base : base + 4] = 0xFF
        keys[slot] = float("nan")
    rows = requests * group
    q, q_scales, values = _mxfp4_query(rows)
    q_scales.view(torch.uint8).view(rows, 32, -1)[rows // 2, 7] = 0xFF
    values[rows // 2, 7] = float("nan")
    weights = torch.rand(rows, 32, device="cuda")
    last = torch.randint(group, owned_pages * _PAGE + 1, (requests,), device="cuda")
    ends = (
        (last[:, None] - (group - 1) + torch.arange(group, device="cuda")[None])
        .reshape(-1)
        .to(torch.int32)
    )
    if seq_lens:
        logits = owned_rows_logits.launch_gluon_dsa_decode_rows_logits_gfx1250(
            q,
            q_scales,
            weights,
            plane,
            owned[None].expand(requests, -1).contiguous(),
            last.to(torch.int32),
            page_size=_PAGE,
            softmax_scale=_SCALE,
            q_len_per_req=group,
        )
    else:
        logits = launch_gluon_dsa_owned_rows_logits_gfx1250(
            q,
            q_scales,
            weights,
            plane,
            owned[None].expand(rows, -1).contiguous(),
            ends,
            page_size=_PAGE,
            softmax_scale=_SCALE,
            query_group_size=group,
        )
    slots = (
        owned.long()[:, None] * _PAGE + torch.arange(_PAGE, device="cuda")
    ).reshape(-1)
    dots = torch.einsum("thd,nd->thn", values, keys[slots]).nan_to_num(nan=0.0)
    want = _SCALE * (torch.relu(dots) * weights[:, :, None]).sum(1)
    live = torch.arange(want.shape[1], device="cuda")[None] < ends[:, None]
    assert torch.isfinite(logits[live]).all()
    _assert_scores(torch.where(live, logits, 0.0), torch.where(live, want, 0.0))


# The key ring scores 8-row groups as the 128-key register tiles do, bit for
# bit: decode rows of one and of three requests, and owned rows.
@pytest.mark.parametrize(("requests", "seq_lens"), [(1, True), (3, True), (3, False)])
def test_ring_scores_match_register_tiles(requests, seq_lens):
    torch.manual_seed(6)
    pages, columns, group = 200, 196, 8
    plane, _ = _random_plane(pages)
    rows = requests * group
    q, q_scales, _ = _mxfp4_query(rows)
    weights = torch.rand(rows, 32, device="cuda")
    table = torch.stack(
        [torch.randperm(pages, device="cuda")[:columns] for _ in range(requests)]
    ).to(torch.int32)
    last = torch.tensor([12345, 64, 9][:requests], device="cuda", dtype=torch.int32)
    offsets = torch.arange(group, device="cuda")
    ends = (last[:, None] - (group - 1) + offsets).reshape(-1)
    if seq_lens:
        lengths = last
    else:
        table = table.repeat_interleave(group, dim=0)
        lengths = ends.to(torch.int32)
    common = dict(
        rows=rows,
        page_size=_PAGE,
        softmax_scale=_SCALE,
        group_size=group,
        seq_lens=seq_lens,
    )
    ring = owned_rows_logits._launch_rows_logits(
        q, q_scales, weights, plane, table, lengths, **common
    )
    tiles = owned_rows_logits._launch_rows_logits(
        q, q_scales, weights, plane, table, lengths, ring=False, **common
    )
    for row in range(rows):
        visible = int(ends[row])
        assert torch.equal(
            ring[row, :visible].view(torch.int32),
            tiles[row, :visible].view(torch.int32),
        )


# One request's decode rows take each program's ring pages at a stride of the
# program count (owned rows keep the balanced ring): spans shorter than one
# page per program, about one, and several (the ring's slots wrap), with -1
# columns past the span as KVP tables have.
@pytest.mark.parametrize("seq_lens", [True, False])
@pytest.mark.parametrize("last", [9, 64, 12345, 70001, 300000])
def test_one_request_ring_scores_match_register_tiles(seq_lens, last):
    torch.manual_seed(7)
    pages, group = 200, 8
    columns = math.ceil(300000 / _PAGE) + 3
    plane, _ = _random_plane(pages)
    q, q_scales, _ = _mxfp4_query(group)
    weights = torch.rand(group, 32, device="cuda")
    table = torch.randint(0, pages, (1, columns), device="cuda", dtype=torch.int32)
    table[:, math.ceil(last / _PAGE) :] = -1
    ends = last - (group - 1) + torch.arange(group, device="cuda")
    if seq_lens:
        lengths = torch.tensor([last], device="cuda", dtype=torch.int32)
    else:
        table = table.repeat_interleave(group, dim=0)
        lengths = ends.to(torch.int32)
    common = dict(
        rows=group,
        page_size=_PAGE,
        softmax_scale=_SCALE,
        group_size=group,
        seq_lens=seq_lens,
    )
    ring = owned_rows_logits._launch_rows_logits(
        q, q_scales, weights, plane, table, lengths, **common
    )
    tiles = owned_rows_logits._launch_rows_logits(
        q, q_scales, weights, plane, table, lengths, ring=False, **common
    )
    for row in range(group):
        visible = int(ends[row])
        assert torch.equal(
            ring[row, :visible].view(torch.int32),
            tiles[row, :visible].view(torch.int32),
        )


def test_owned_rows_scores_long_shares():
    """MTP groups over long owned runs, so each program's share streams more
    key pages than the ring has slots and may span requests, of which some
    see one tile and some every page."""
    torch.manual_seed(5)
    pages, owned_pages, requests, group = 64, 640, 24, 6
    plane, keys = _random_plane(pages)
    rows = requests * group
    q, q_scales, values = _mxfp4_query(rows)
    weights = torch.rand(rows, 32, device="cuda")
    owned = torch.randint(
        0, pages, (requests, owned_pages), device="cuda", dtype=torch.int32
    )
    last = torch.randint(group, owned_pages * _PAGE + 1, (requests,), device="cuda")
    last[::5] = owned_pages * _PAGE
    last[1::7] = group
    lengths = (
        (last[:, None] - (group - 1) + torch.arange(group, device="cuda")[None])
        .reshape(-1)
        .to(torch.int32)
    )
    logits = launch_gluon_dsa_owned_rows_logits_gfx1250(
        q,
        q_scales,
        weights,
        plane,
        owned.repeat_interleave(group, dim=0),
        lengths,
        page_size=_PAGE,
        softmax_scale=_SCALE,
        query_group_size=group,
    )
    columns = torch.arange(owned_pages * _PAGE, device="cuda")[None]
    for request in range(requests):
        group_rows = slice(request * group, (request + 1) * group)
        slots = (
            owned[request].long()[:, None] * _PAGE + torch.arange(_PAGE, device="cuda")
        ).reshape(-1)
        want = _reference(values[group_rows], weights[group_rows], keys[slots])
        live = columns < lengths[group_rows, None]
        _assert_scores(
            torch.where(live, logits[group_rows], 0.0), torch.where(live, want, 0.0)
        )


def test_index_candidates_facade():
    """KVP8 rank 3's view of an MTP batch, as the decode indexer plans and
    selects it: page j of a request lives on rank ``j % 8``, foreign columns
    of the global-order table are -1, and every owned key fits the top-k."""
    lens, q_len, degree, rank = [9_000, 3_001, 700, 2_565], 6, 8, 3
    torch.manual_seed(4)
    table = torch.full(
        (len(lens), max(math.ceil(n / _PAGE) for n in lens)), -1, dtype=torch.int32
    )
    physical = 1  # Page 0 is the null page.
    for request, length in enumerate(lens):
        for column in range(rank, math.ceil(length / _PAGE), degree):
            table[request, column] = physical
            physical += 1
    table = table.cuda()
    plane, keys = _random_plane(physical)
    rows = len(lens) * q_len
    requests = torch.arange(len(lens), device="cuda", dtype=torch.int32)
    requests = requests.repeat_interleave(q_len)
    causal = torch.tensor(lens, device="cuda", dtype=torch.int32).repeat_interleave(
        q_len
    ) - (q_len - 1)
    causal += torch.arange(q_len, device="cuda", dtype=torch.int32).repeat(len(lens))
    q, q_scales, values = _mxfp4_query(rows)
    weights = torch.rand(rows, 32, device="cuda")
    common = dict(page_size=_PAGE, logits_dtype=torch.float32, index_k_format="mxfp4")
    pages = dsa_ops.plan_dsa_index_candidates(
        q, weights, plane, table, requests, causal, **common
    )
    assert pages is not None
    assert pages.kernel == "gluon_dsa_index_candidates_mxfp4_gfx1250"
    offsets, scores = dsa_ops.dsa_index_candidates(
        q,
        weights,
        plane,
        table,
        requests,
        causal,
        topk=2048,
        softmax_scale=_SCALE,
        initial_tokens=0,
        local_tokens=0,
        solution=None,
        pages=pages,
        q_scales=q_scales,
        query_group_size=q_len,
        **common,
    )
    positions = torch.arange(table.shape[1] * _PAGE, device="cuda")
    for row in range(rows):
        page_ids = table[requests[row].long()][positions // _PAGE]
        owned = (page_ids > 0) & (positions < causal[row])
        valid = offsets[row] >= 0
        selected = offsets[row][valid].long()
        assert int(valid.sum()) == int(owned.sum()), row
        assert bool(owned[selected].all()), row
        slots = page_ids[selected].long() * _PAGE + selected % _PAGE
        want = _reference(values[row : row + 1], weights[row : row + 1], keys[slots])
        _assert_scores(scores[row][valid], want[0])
