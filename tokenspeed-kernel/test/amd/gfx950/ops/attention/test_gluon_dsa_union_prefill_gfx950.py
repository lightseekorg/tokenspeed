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

"""gfx950's union-tile sparse MLA prefill: each program walks the union of
adjacent rows' selections with per-row membership bits.

The union build must list every live (slot, row) pair exactly once, in a
deterministic order that the blocks' place in the pool does not change; the
attention must match an FP32 reference of each row's own selection, whatever
its neighbours selected."""

from __future__ import annotations

import math

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("gfx950's union DSA prefill", allow_module_level=True)

from tokenspeed_kernel.ops.attention.dsa import dsa_prefill  # noqa: E402
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel.signature import (  # noqa: E402
    dense_tensor_format,
    format_signature,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
    attention as gfx950_dsa,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (  # noqa: E402
    union_prefill,
)

_DIM = 576
_RANK = 512
_ROPE = 64
_NOPE = 192
_PAGE = 64


def _launch(q, kv, rows, lens, *, return_lse=False, out=None):
    return union_prefill.launch_gluon_dsa_prefill_union_gfx950(
        q,
        kv,
        None,
        rows,
        lens,
        kv.shape[0],
        _NOPE,
        _RANK,
        _ROPE,
        1.0 / math.sqrt(_NOPE + _ROPE),
        _PAGE,
        q_len_per_req=1,
        logit_cap=0.0,
        k_scale=1.0,
        return_lse=return_lse,
        out=out,
    )


def _reference(q, kv, rows, lens):
    """FP32 sparse MLA of each row over its own live slots: output and
    natural-log LSE of the scaled scores (zeros and -inf without keys)."""
    scale = 1.0 / math.sqrt(_NOPE + _ROPE)
    tokens, heads = q.shape[:2]
    out = torch.zeros((tokens, heads, _RANK), device=q.device)
    lse = torch.full((tokens, heads), float("-inf"), device=q.device)
    for t in range(tokens):
        slots = rows[t, : lens[t]].long()
        slots = slots[slots >= 0]
        if slots.numel() == 0:
            continue
        keys = kv[slots].float()
        scores = (q[t].float() @ keys.T) * scale
        lse[t] = torch.logsumexp(scores, dim=-1)
        out[t] = torch.softmax(scores, dim=-1) @ keys[:, :_RANK]
    return out, lse


def _overlapping_selection(tokens, topk, num_slots, *, generator, shared=0.9):
    """Rows whose selections drift: each row keeps ``shared`` of the
    previous row's slots, in a fresh order, and adds new ones."""
    keep = int(topk * shared)
    current = torch.randperm(num_slots, device="cuda", generator=generator)[:topk]
    rows = []
    for _ in range(tokens):
        fresh = torch.randperm(num_slots, device="cuda", generator=generator)
        fresh = fresh[~torch.isin(fresh, current[:keep])][: topk - keep]
        current = torch.cat([current[:keep], fresh])
        current = current[torch.randperm(topk, device="cuda", generator=generator)]
        rows.append(current.clone())
    return torch.stack(rows).to(torch.int32)


def _case(tokens, heads, topk, *, seed, dtype=torch.float8_e4m3fn, num_slots=8192):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    kv = (torch.randn((num_slots, _DIM), device="cuda", generator=generator) * 0.5).to(
        dtype
    )
    q = (
        torch.randn((tokens, heads, _DIM), device="cuda", generator=generator) * 0.5
    ).to(dtype)
    rows = _overlapping_selection(tokens, topk, num_slots, generator=generator)
    # Full rows, a short one, an empty one, and one ending in -1 entries.
    lens = torch.tensor(
        [(topk, topk // 3 + 1, 0, topk)[t % 4] for t in range(tokens)],
        device="cuda",
        dtype=torch.int32,
    )
    for t in range(3, tokens, 4):
        rows[t, topk - 100 :] = -1
    return q, kv, rows, lens


def _union_pairs(entries, length, rows):
    pairs = []
    for entry in entries[:length].tolist():
        slot, bits = entry >> rows, entry & ((1 << rows) - 1)
        pairs += [(slot, r) for r in range(rows) if bits >> r & 1]
    return pairs


def _live_entries(sel, lens, rows, group):
    """The group's live (slot, row) pairs in row-major entry order."""
    pairs = []
    for r in range(rows):
        t = group * rows + r
        if t >= sel.shape[0]:
            continue
        live = sel[t, : lens[t]]
        pairs += [(s, r) for s in live[live >= 0].tolist()]
    return pairs


def _assert_union(sel, lens, rows, entries, union_lens, *, deduplicated):
    """Each group's union lists every live (slot, row) pair of its rows once.
    A deduplicated union lists each slot once, in first selection order: row
    0's slots as listed, then the slots row 1 adds, and so on; the other
    lists the rows' live entries in row order, one row bit each."""
    for group in range(entries.shape[0]):
        length = int(union_lens[group])
        expected = _live_entries(sel, lens, rows, group)
        assert sorted(_union_pairs(entries[group], length, rows)) == sorted(expected)
        listed = entries[group, :length].tolist()
        if deduplicated:
            order = list(dict.fromkeys(s for s, _ in expected))
            assert [e >> rows for e in listed] == order
        else:
            assert listed == [(s << rows) | (1 << r) for s, r in expected]


@pytest.mark.parametrize("rows", (1, 2, 4))
@pytest.mark.parametrize("topk", (512, 2048, 2051))
def test_union_lists_each_live_pair_once_in_first_selection_order(
    rows: int, topk: int
) -> None:
    tokens = 4 * rows + 3
    _, _, sel, lens = _case(tokens, 16, topk, seed=rows * 10 + topk)
    entries, union_lens = union_prefill.build_union_selection(sel, lens, rows=rows)
    again, again_lens = union_prefill.build_union_selection(sel, lens, rows=rows)
    assert torch.equal(union_lens, again_lens)
    for group in range(entries.shape[0]):
        length = int(union_lens[group])
        # Deterministic, whatever the timing of the hash-table build.
        assert torch.equal(entries[group, :length], again[group, :length])
    # Neighbouring rows share 90% of their slots: every group of more than
    # one row deduplicates.
    _assert_union(sel, lens, rows, entries, union_lens, deduplicated=True)


@pytest.mark.parametrize("rows", (2, 4))
def test_union_of_strided_selections(rows: int) -> None:
    """Strided slot sets, whose first hash words fall on a lattice: each
    row an arithmetic progression of its own step over a 131K-token prefix
    (the kernel benchmark's extend selections; adjacent rows share 1-2% of
    their slots, so the groups do not deduplicate), and every 64th slot with
    pairs of rows sharing their slots (deduplicated, which only the table
    can do), at places in the block that the overlap sample takes."""
    topk, prefix, tokens = 2048, 131072, 4 * rows
    t = torch.arange(tokens, dtype=torch.int64)[:, None]
    c = torch.arange(topk, dtype=torch.int64)[None, :]
    lens = torch.full((tokens,), topk, device="cuda", dtype=torch.int32)
    for sel, deduplicated in (
        ((c * 1_000_003 + t * 7_919) % (prefix + t + 1), False),
        (c * 64 + t // 2 * union_prefill._UNION_SKETCH_SAMPLING, True),
    ):
        sel = sel.to(torch.int32).cuda()
        entries, union_lens = union_prefill.build_union_selection(sel, lens, rows=rows)
        _assert_union(sel, lens, rows, entries, union_lens, deduplicated=deduplicated)


@pytest.mark.parametrize("rows", (2, 4))
@pytest.mark.parametrize("short_rows", (False, True))
def test_union_deduplicates_rows_sharing_enough_slots(
    rows: int, short_rows: bool
) -> None:
    """A group deduplicates when more than one sampled entry in
    ``_UNION_DEDUP_RATIO`` repeats a slot: rows sharing 1% of their slots
    keep their entries (a shared slot listed once per row), rows sharing a
    quarter list each slot once. Short rows and -1 holes take the compacting
    store either way."""
    topk, tokens = 2048, 3 * rows
    generator = torch.Generator(device="cuda").manual_seed(rows)
    for shared, deduplicated in ((topk // 100, False), (topk // 4, True)):
        pool = torch.randperm(1 << 22, device="cuda", generator=generator)
        common = pool[:shared]
        rows_sel = [
            torch.cat(
                [common, pool[shared + t * topk : shared + (t + 1) * topk - shared]]
            )
            for t in range(tokens)
        ]
        sel = torch.stack(
            [
                r[torch.randperm(topk, device="cuda", generator=generator)]
                for r in rows_sel
            ]
        ).to(torch.int32)
        lens = torch.full((tokens,), topk, device="cuda", dtype=torch.int32)
        if short_rows:
            lens[1::3] = topk - 300
            sel[2::3, -50:] = -1
        entries, union_lens = union_prefill.build_union_selection(sel, lens, rows=rows)
        _assert_union(sel, lens, rows, entries, union_lens, deduplicated=deduplicated)


@pytest.mark.parametrize("rows", (2, 4))
def test_union_is_the_same_list_in_any_blocks(rows: int) -> None:
    """Groups that repeat up to half of the limit between the two lists, or
    from just above it to twice as much, must list the same keys in the same
    order wherever their blocks lie. (Just below the limit, slots that share a
    bit of the overlap sketch in some blocks can still change the list.)"""
    topk, blocks, groups = 2048, 512, 32
    generator = torch.Generator(device="cuda").manual_seed(rows)
    # Keys that every row of a group must share to repeat one entry in
    # ``_UNION_DEDUP_RATIO``.
    limit = topk * rows / (union_prefill._UNION_DEDUP_RATIO * (rows - 1))
    below = torch.linspace(0, limit / 2, groups // 2, device="cuda")
    above = torch.linspace(1.05 * limit, 2 * limit, groups // 2, device="cuda")
    shared = torch.cat([below, above]).long()[:, None, None]
    # Row r's keys are positions [r * topk, (r + 1) * topk), but for the
    # shared ones, which are row 0's.
    positions = torch.arange(topk * rows, device="cuda").view(1, rows, topk)
    positions = positions.where(positions % topk >= shared, positions % topk)
    order = torch.rand((groups, rows, topk), device="cuda", generator=generator)
    positions = positions.gather(2, order.argsort(dim=2)).view(-1, topk)
    lens = torch.full((groups * rows,), topk, device="cuda", dtype=torch.int32)

    def union(block_table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        slots = block_table[positions // _PAGE] * _PAGE + positions % _PAGE
        entries, union_lens = union_prefill.build_union_selection(
            slots.int(), lens, rows=rows
        )
        listed = torch.arange(entries.shape[1], device="cuda") < union_lens[:, None]
        slots, bits = entries >> rows, entries & ((1 << rows) - 1)
        slots = slots.where(listed, 0)
        keys = block_table.argsort()[slots // _PAGE] * _PAGE + slots % _PAGE
        return ((keys << rows) | bits).where(listed, -1), union_lens

    want, want_lens = union(torch.arange(blocks, device="cuda"))
    for _ in range(8):
        table = torch.randperm(blocks, device="cuda", generator=generator)
        keys, union_lens = union(table)
        assert torch.equal(union_lens, want_lens) and torch.equal(keys, want)


def test_union_of_sampled_slots_is_the_same_list_in_any_blocks() -> None:
    """Every key lies on a slot of the overlap sample and few repeat: the false
    repeats alone pass the limit in the first blocks and not in the second."""
    rows, topk = 4, 2048
    row = torch.arange(rows, device="cuda")[:, None]
    column = torch.arange(topk, device="cuda")
    keys = union_prefill._UNION_SKETCH_SAMPLING * ((topk - 4) * row + column)
    lens = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    lists = []
    for block in (1, 64):
        sel = (keys + block * _PAGE).int()
        entries, union_lens = union_prefill.build_union_selection(sel, lens, rows=rows)
        lists.append(entries[0, : union_lens[0]] - (block * _PAGE << rows))
    assert torch.equal(*lists)


def test_union_resolves_colliding_slots() -> None:
    """Slots that all take one first table word (their Fibonacci hash)
    probe past each other."""
    rows, topk = 2, 512
    bits = union_prefill._union_table_bits(rows * topk)
    candidates = torch.arange(1 << 22, dtype=torch.int64)
    home = (candidates * 2654435769 % (1 << 32)) >> (32 - bits)
    colliding = candidates[home == home[12345]][:topk].to(torch.int32).cuda()
    assert colliding.numel() == topk
    sel = torch.stack([colliding, colliding.flip(0)])
    lens = torch.full((2,), topk, device="cuda", dtype=torch.int32)
    entries, union_lens = union_prefill.build_union_selection(sel, lens, rows=rows)
    assert int(union_lens[0]) == topk
    assert entries[0, :topk].tolist() == [(s << rows) | 3 for s in colliding.tolist()]


@pytest.mark.parametrize(
    ("tokens", "heads"),
    ((1, 16), (3, 16), (37, 16), (37, 8), (21, 12), (9, 32), (5, 64)),
)
@pytest.mark.parametrize("return_lse", (False, True))
def test_union_prefill_matches_reference(tokens, heads, return_lse) -> None:
    q, kv, sel, lens = _case(tokens, heads, 2048, seed=tokens * 100 + heads)
    result = _launch(q, kv, sel, lens, return_lse=return_lse)
    out, lse = result if return_lse else (result, None)
    ref_out, ref_lse = _reference(q, kv, sel, lens)
    assert out.dtype == torch.bfloat16 and out.shape == (tokens, heads, _RANK)
    # FP8 probabilities (3 mantissa bits) in the value product bound the
    # error; the existing prefill core sits at the same distance.
    torch.testing.assert_close(out.float(), ref_out, atol=1.5e-2, rtol=2e-2)
    empty = lens == 0
    assert torch.all(out[empty] == 0)
    if return_lse:
        torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("heads", (8, 16))
def test_short_prompt_gives_the_same_bits_in_any_blocks(heads: int) -> None:
    """A new prompt of 34 tokens, whose rows select every position up to their
    own, with its block elsewhere in the pool, as after other requests."""
    generator = torch.Generator(device="cuda").manual_seed(heads)
    tokens, topk, blocks = 34, 2048, 512
    positions = torch.arange(topk, device="cuda").expand(tokens, -1)
    lens = torch.arange(1, tokens + 1, device="cuda", dtype=torch.int32)
    keys = torch.randn((_PAGE, _DIM), device="cuda", generator=generator)
    q = torch.randn((tokens, heads, _DIM), device="cuda", generator=generator)
    keys, q = (keys * 0.5).to(torch.float8_e4m3fn), (q * 0.5).to(torch.float8_e4m3fn)

    def run(block: int) -> tuple[torch.Tensor, torch.Tensor]:
        pool = torch.zeros((blocks, _PAGE, _DIM), device="cuda").to(keys)
        pool[block] = keys
        slots = (block * _PAGE + positions).where(positions < lens[:, None], -1)
        out, lse = _launch(q, pool.view(-1, _DIM), slots.int(), lens, return_lse=True)
        return out.view(torch.int16), lse.view(torch.int32)

    want_out, want_lse = run(0)
    for block in torch.randperm(blocks, device="cuda", generator=generator)[
        :16
    ].tolist():
        out, lse = run(block)
        assert torch.equal(out, want_out) and torch.equal(lse, want_lse)


def test_union_prefill_e5m2_and_output_buffer() -> None:
    q, kv, sel, lens = _case(18, 16, 2048, seed=7, dtype=torch.float8_e5m2)
    out = torch.empty((18, 16 * _RANK), device="cuda", dtype=torch.bfloat16)
    result = _launch(q, kv, sel, lens, out=out)
    assert result is out
    ref_out, _ = _reference(q, kv, sel, lens)
    torch.testing.assert_close(
        out.view(18, 16, _RANK).float(), ref_out, atol=1.5e-2, rtol=2e-2
    )


def test_union_prefill_agrees_with_the_row_core() -> None:
    """Against the one-row-a-program core on the same inputs."""
    q, kv, sel, lens = _case(64, 16, 2048, seed=3)
    out = _launch(q, kv, sel, lens)
    row_core = gfx950_dsa.launch_gluon_dsa_prefill_gfx950(
        q,
        kv,
        None,
        sel,
        lens,
        kv.shape[0],
        _NOPE,
        _RANK,
        _ROPE,
        1.0 / math.sqrt(_NOPE + _ROPE),
        _PAGE,
    )
    torch.testing.assert_close(out.float(), row_core.float(), atol=1.5e-2, rtol=2e-2)


def test_union_prefill_does_not_recompile_across_token_counts() -> None:
    q, kv, sel, lens = _case(300, 16, 2048, seed=11)
    _launch(q[:1], kv, sel[:1], lens[:1])
    _launch(q[:16], kv, sel[:16], lens[:16])
    with assert_no_triton_compile(
        union_prefill.gluon_dsa_prefill_union_gfx950,
        union_prefill.gluon_dsa_prefill_union_build_gfx950,
    ):
        for tokens in (2, 3, 5, 17, 64, 129, 300):
            _launch(q[:tokens], kv, sel[:tokens], lens[:tokens])


def test_registry_serves_selection_order_only() -> None:
    traits = {
        "q_len": 1,
        "qk_nope_head_dim": _NOPE,
        "kv_lora_rank": _RANK,
        "qk_rope_head_dim": _ROPE,
        "page_size": _PAGE,
        "topk": 2048,
        "has_kv_cache": True,
        "has_sparse_kv_cache": False,
        "logit_cap": False,
        "return_lse": False,
        "topk_layout": "global_slots",
    }
    signature = format_signature(q=dense_tensor_format(torch.float8_e4m3fn))
    selection = select_kernel(
        "attention",
        "dsa_prefill",
        signature,
        traits={**traits, "slot_order": "selection"},
    )
    ordered = select_kernel(
        "attention", "dsa_prefill", signature, traits={**traits, "slot_order": "sorted"}
    )
    assert selection.name == "gluon_dsa_prefill_union_gfx950"
    assert ordered.name != "gluon_dsa_prefill_union_gfx950"

    q, kv, sel, lens = _case(24, 16, 2048, seed=5)
    out = dsa_prefill(
        q=q,
        kv_cache=kv,
        sparse_kv_cache=None,
        topk_slots=sel,
        topk_lens=lens,
        max_seqlen_k=kv.shape[0],
        qk_nope_head_dim=_NOPE,
        kv_lora_rank=_RANK,
        qk_rope_head_dim=_ROPE,
        softmax_scale=1.0 / math.sqrt(_NOPE + _ROPE),
        page_size=_PAGE,
        slot_order="selection",
    )
    assert torch.equal(
        out.view(torch.int16), _launch(q, kv, sel, lens).view(torch.int16)
    )
