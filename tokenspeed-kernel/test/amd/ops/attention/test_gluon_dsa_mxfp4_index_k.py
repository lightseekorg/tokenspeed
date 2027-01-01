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

"""GFX950 DSA scoring of mxfp4 queries over mxfp4 index-K pages.

Each page holds 64 rows of 64 nibble-packed E2M1 code bytes, then each row's
four UE8M0 scales as one 4-byte word: DSV4.1's 68-byte index rows, page
planar. The writer must match DSV4.1's ``cache_pack`` byte for byte; the
decode, prefill and owned-page scorers must score as FP32 over the
``cache_unpack`` queries and keys (E2M1 times a power of two is exact, so
only the summation order differs); and the decode facade must reach them
only when the caller names the format, a bare uint8 plane staying fp8_scaled.
"""

from __future__ import annotations

import pytest
import torch
from dsa_helpers import make_dsa_decode_plan
from tokenspeed_kernel.ops.attention import dsa as dsa_ops
from tokenspeed_kernel.ops.attention.dsv41.triton import cache_pack, cache_unpack
from tokenspeed_kernel.ops.kvcache.triton import index_k_layernorm_fp8_scatter
from tokenspeed_kernel.selection import NoKernelFoundError
from utils import assert_warmup_covers, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD GFX950 is required for the mxfp4 multi-row Gluon scorers",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import sparse_mla  # isort: skip
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.index_candidates import (  # isort: skip
    launch_gluon_dsa_index_candidates_gfx950,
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


def _mxfp4_query(
    tokens: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """mxfp4 query codes and scale words, and the queries they dequantize to."""
    q = torch.randn(tokens, heads, _DIM, device="cuda", dtype=torch.bfloat16) * 3
    codes, scales = dsa_ops.dsa_quantize_index_query_mxfp4(q)
    packed = cache_pack(q.reshape(-1, _DIM), "index", None)
    values = cache_unpack(packed, "index", None).float().view(tokens, heads, _DIM)
    return codes, scales, values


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


# Each head count at one row and at a wider row block; every row block once.
@pytest.mark.parametrize(
    ("q_len", "heads"),
    [
        pytest.param(1, 32, id="1-32"),
        pytest.param(4, 32, id="4-32"),
        pytest.param(5, 32, id="5-32"),
        pytest.param(6, 32, id="6-32"),
        pytest.param(7, 32, id="7-32"),
        pytest.param(8, 32, id="8-32"),
        pytest.param(1, 64, id="1-64"),
        pytest.param(8, 64, id="8-64"),
    ],
)
def test_decode_scores(captured_logits, heads, q_len):
    torch.manual_seed(0)
    pages = 96
    plane, keys = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    seq_lens = torch.tensor([3000, 777, 4100, 64], device="cuda", dtype=torch.int32)
    table = torch.stack(
        [torch.randperm(pages, device="cuda")[:66] for _ in range(4)]
    ).to(torch.int32)
    q, q_scales, values = _mxfp4_query(4 * q_len, heads)
    weights = torch.rand(4 * q_len, heads, device="cuda")
    geometry = dict(
        page_size=_PAGE,
        topk=2048,
        batch_invariant=False,
        q_len_per_req=q_len,
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    plan = make_dsa_decode_plan(
        q, weights, seq_lens, plane, index_k_format="mxfp4", **geometry
    )
    dsa_ops.dsa_decode_topk(
        q,
        weights,
        seq_lens,
        table,
        plan=plan,
        softmax_scale=_SCALE,
        index_k_cache=plane,
        q_scales=q_scales,
    )
    (logits,) = captured_logits
    offsets = torch.arange(_PAGE, device="cuda")
    for row in range(4 * q_len):
        req = row // q_len
        visible = int(seq_lens[req]) - (q_len - 1) + row % q_len
        slots = (table[req].long()[:, None] * _PAGE + offsets).reshape(-1)[:visible]
        want = _reference(values[row : row + 1], weights[row : row + 1], keys[slots])
        _assert_scores(logits[row, :visible], want[0])
    # The same bytes read as fp8_scaled select no scorer.
    with pytest.raises(NoKernelFoundError):
        make_dsa_decode_plan(q, weights, seq_lens, plane, **geometry)


def _check_prefill_scores(captured_logits, heads, **launch) -> None:
    """Score 300 ragged rows over 3000 workspace keys against the FP32
    reference."""
    torch.manual_seed(1)
    pages, rows, tokens = 80, 3000, 300
    plane, keys = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    workspace = torch.randperm(pages * _PAGE, device="cuda")[:rows]
    q, q_scales, values = _mxfp4_query(tokens, heads)
    weights = torch.rand(tokens, heads, device="cuda")
    ends = torch.randint(1, rows + 1, (tokens,), device="cuda", dtype=torch.int32)
    starts = (ends // 3).to(torch.int32)
    sparse_mla.launch_gluon_dsa_prefill_topk_fp8_rows_gfx950(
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
        index_k_format="mxfp4",
        slot_order="selection",
        **launch,
    )
    logits = torch.cat(captured_logits)
    columns = torch.arange(rows, device="cuda")[None]
    live = (columns >= starts[:, None]) & (columns < ends[:, None])
    want = _reference(values, weights, keys[workspace])
    _assert_scores(torch.where(live, logits, 0.0), torch.where(live, want, 0.0))


@pytest.mark.parametrize("heads", [32, 64])
def test_prefill_scores(captured_logits, heads):
    _check_prefill_scores(captured_logits, heads)


@pytest.mark.parametrize("tile", sparse_mla._MXFP4_PREFILL_TILES[32])
def test_prefill_scores_on_every_tile(captured_logits, monkeypatch, tile):
    monkeypatch.setattr(sparse_mla, "_MXFP4_PREFILL_TILES", {32: (tile,)})
    _check_prefill_scores(captured_logits, 32)


def test_prefill_scores_under_the_logits_budget(captured_logits):
    """A 200-row logits budget scores the 300 rows over several launches."""
    _check_prefill_scores(captured_logits, 32, max_logits_bytes=200 * 3000 * 4)


def test_prefill_warmup_covers_every_tile():
    torch.manual_seed(4)
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    # From this width on, 1024 rows of 16-row programs give every CU two.
    width = 2048 * ((2 * cus + 63) // 64)
    plane, _ = _mxfp4_plane(
        torch.randn(width, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    q, q_scales, _ = _mxfp4_query(1024, 32)
    weights = torch.rand(1024, 32, device="cuda")

    def score(shape, warm_variants=False):
        tokens, rows, row_relative = shape
        ends = torch.randint(1, rows + 1, (tokens,), device="cuda", dtype=torch.int32)
        # Row-relative: every row at most half the workspace, given host lengths.
        starts = ends - ends // 2 if row_relative else ends // 3
        sparse_mla.launch_gluon_dsa_prefill_topk_fp8_rows_gfx950(
            q[:tokens],
            weights[:tokens],
            torch.randperm(width, device="cuda")[:rows],
            starts.to(torch.int32),
            ends,
            topk=2048,
            softmax_scale=_SCALE,
            index_k_cache=plane,
            page_size=_PAGE,
            q_scales=q_scales[:tokens],
            index_k_format="mxfp4",
            warm_variants=warm_variants,
            slot_order="selection",
            candidate_lens_cpu=(ends - starts).cpu().long() if row_relative else None,
        )

    # Each tile in turn: the widest, the narrower chunk, the 8-row tile; then
    # the row-relative scorer at two of them.
    assert_warmup_covers(
        (sparse_mla.gluon_dsa_prefill_topk_fp8_rows_gfx950,),
        lambda: score((64, 4608, False), warm_variants=True),
        score,
        (
            (1024, width, False),
            (1024, width // 2, False),
            (64, 4608, False),
            (1024, width, True),
            (64, 4608, True),
        ),
    )


@pytest.mark.parametrize("slot_order", ["selection", "sorted"])
@pytest.mark.parametrize("budget_rows", [None, 40])
def test_prefill_row_relative_logits_select_alike(
    captured_logits, monkeypatch, slot_order, budget_rows
):
    """Rows of three sequences, each over its own history in one workspace,
    given host row lengths: logits as wide as the longest row hold each row's
    workspace-wide scores from its first row on and select the same scores,
    with sequences meeting inside a program's rows and, under a logits
    budget, over fewer launches than the workspace-wide logits."""
    # One tile at both widths, so the scores agree bit for bit.
    tiles = sparse_mla._MXFP4_PREFILL_TILES
    monkeypatch.setattr(sparse_mla, "_MXFP4_PREFILL_TILES", {32: tiles[32][:1]})
    torch.manual_seed(6)
    histories, extends = (3000, 1100, 2500), (37, 51, 24)
    columns = sum(histories)
    pages = -(-columns // _PAGE) + 4
    plane, _ = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    workspace = torch.randperm(pages * _PAGE, device="cuda")[:columns]
    starts, ends, first = [], [], 0
    for history, extend in zip(histories, extends):
        starts += [first] * extend
        ends += range(first + history - extend + 1, first + history + 1)
        first += history
    starts = torch.tensor(starts, device="cuda", dtype=torch.int32)
    ends = torch.tensor(ends, device="cuda", dtype=torch.int32)
    q, q_scales, _ = _mxfp4_query(starts.numel(), 32)
    weights = torch.rand(starts.numel(), 32, device="cuda")

    def select(lens_cpu):
        captured_logits.clear()
        out, lens = sparse_mla.launch_gluon_dsa_prefill_topk_fp8_rows_gfx950(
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
            max_logits_bytes=budget_rows and budget_rows * columns * 4,
            index_k_format="mxfp4",
            slot_order=slot_order,
            candidate_lens_cpu=lens_cpu,
        )
        return out, lens, list(captured_logits)

    wide_out, wide_lens, wide = select(None)
    out, lens, narrow = select((ends - starts).cpu().long())
    if budget_rows:
        assert 1 < len(narrow) < len(wide)
    wide, narrow = torch.cat(wide), torch.cat(narrow)
    assert narrow.shape[1] == max(histories)
    offsets = torch.arange(narrow.shape[1], device="cuda")[None]
    live = offsets < (ends - starts)[:, None]
    from_start = wide.gather(1, (starts[:, None] + offsets).clamp(max=columns - 1))
    assert torch.equal(narrow[live], from_start[live])

    selected = out >= 0
    assert torch.equal(lens, wide_lens)
    assert torch.equal(selected.sum(1).to(torch.int32), lens)
    assert bool((out < (ends - starts)[:, None])[selected].all())
    assert (out[~selected] == -1).all()

    def selected_scores(ids):
        scores = wide.gather(1, starts[:, None] + ids.clamp(min=0).long())
        return torch.where(ids >= 0, scores, -float("inf")).sort(dim=1).values

    assert torch.equal(selected_scores(out), selected_scores(wide_out))
    if slot_order == "sorted":
        last = torch.where(selected, out, torch.iinfo(torch.int32).max)
        assert torch.equal(last, last.sort(dim=1).values)


@pytest.mark.parametrize("rows,requests", [(8, None), (512, 2)])
def test_owned_page_scores(rows, requests):
    torch.manual_seed(2)
    pages, owned_pages = 64, 20
    plane, keys = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    q, q_scales, values = _mxfp4_query(rows, 32)
    weights = torch.rand(rows, 32, device="cuda")
    owned = torch.randperm(pages, device="cuda")[:owned_pages].to(torch.int32)
    table = owned[None].expand(rows, -1).contiguous()
    lengths = torch.sort(torch.randint(1, owned_pages * _PAGE, (rows,), device="cuda"))[
        0
    ].to(torch.int32)
    query_requests = None
    if requests:
        query_requests = (torch.arange(rows, device="cuda") * requests // rows).to(
            torch.int32
        )
    logits = launch_gluon_dsa_index_candidates_gfx950(
        q,
        q_scales,
        weights,
        plane,
        table,
        lengths,
        page_size=_PAGE,
        softmax_scale=_SCALE,
        query_group_size=1,
        query_requests=query_requests,
        request_count=requests,
        index_k_format="mxfp4",
    )
    slots = (
        owned.long()[:, None] * _PAGE + torch.arange(_PAGE, device="cuda")
    ).reshape(-1)
    want = _reference(values, weights, keys[slots])
    live = torch.arange(want.shape[1], device="cuda")[None] < lengths[:, None]
    _assert_scores(torch.where(live, logits, 0.0), torch.where(live, want, 0.0))


@pytest.mark.parametrize("group,requests", [(5, 7), (6, 3), (6, 24), (8, 6), (4, 40)])
def test_owned_page_verify_groups_score_alike_over_any_split(
    group, requests, monkeypatch
):
    """Verify groups split each request's live span over a GPU-sized grid,
    scoring exactly as one program per chunk of the whole list."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import index_candidates

    torch.manual_seed(5 + requests)
    pages, columns = 512, 384
    plane, keys = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    rows = requests * group
    q, q_scales, values = _mxfp4_query(rows, 32)
    weights = torch.rand(rows, 32, device="cuda")
    table = torch.stack(
        [torch.randperm(pages, device="cuda")[:columns] for _ in range(requests)]
    ).to(torch.int32)
    table = table.repeat_interleave(group, dim=0).contiguous()
    firsts = torch.randint(1, columns * _PAGE - group, (requests,), device="cuda")
    lengths = (
        (firsts[:, None] + torch.arange(group, device="cuda")[None])
        .reshape(-1)
        .to(torch.int32)
    )

    def score():
        return launch_gluon_dsa_index_candidates_gfx950(
            q,
            q_scales,
            weights,
            plane,
            table,
            lengths,
            page_size=_PAGE,
            softmax_scale=_SCALE,
            query_group_size=group,
            query_requests=None,
            request_count=None,
            index_k_format="mxfp4",
        )

    split = score()
    monkeypatch.setattr(index_candidates, "_MXFP4_GROUP_MIN_SPLITS", 1 << 20)
    whole = score()
    live = torch.arange(split.shape[1], device="cuda")[None] < lengths[:, None]
    torch.testing.assert_close(split[live], whole[live], rtol=0, atol=0, equal_nan=True)
    offsets = torch.arange(_PAGE, device="cuda")
    for row in (0, rows - 1):
        visible = int(lengths[row])
        slots = (table[row].long()[:, None] * _PAGE + offsets).reshape(-1)[:visible]
        want = _reference(values[row : row + 1], weights[row : row + 1], keys[slots])
        _assert_scores(split[row, :visible], want[0])


def test_owned_verify_widths_share_warmup_and_match_one_row():
    """The grouped register scorer must preserve each row's exact scores,
    including the last row of a partially filled two-row tile."""
    torch.manual_seed(31)
    pages, rows = 128, 8 * 6
    plane, _ = _mxfp4_plane(
        torch.randn(pages * _PAGE, _DIM, device="cuda", dtype=torch.bfloat16)
    )
    q, scales, _ = _mxfp4_query(rows, 32)
    weights = torch.randn(rows, 160, device="cuda")[:, -32:]
    # The wide table changes the split count between three and six requests.
    table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(rows, 8)
    lengths = torch.zeros(rows, device="cuda", dtype=torch.int32)

    def score(shape, warm=False):
        requests, group = shape
        n = requests * group
        return launch_gluon_dsa_index_candidates_gfx950(
            q[:n],
            scales[:n],
            weights[:n],
            plane,
            table[:n],
            lengths[:n],
            page_size=_PAGE,
            softmax_scale=_SCALE,
            query_group_size=group,
            query_requests=None,
            request_count=None,
            index_k_format="mxfp4",
            warm_variants=warm,
        )

    def check(shape):
        requests, group = shape
        n = requests * group
        offsets = torch.arange(group, device="cuda", dtype=torch.int32)
        lens = 64 * torch.arange(requests, device="cuda", dtype=torch.int32)[:, None]
        lengths[:n] = (lens + offsets[None, :] // 2).flatten()
        got = score(shape)
        expected = score((n, 1))
        live = torch.arange(got.shape[1], device="cuda")[None] < lengths[:n, None]
        torch.testing.assert_close(got[live], expected[live], rtol=0, atol=0)

    assert_warmup_covers(
        (sparse_mla.gluon_dsa_decode_topk_fp8_rows_gfx950,),
        lambda: score((1, 1), warm=True),
        check,
        ((b, t) for b in (3, 6) for t in range(2, 9)),
    )
