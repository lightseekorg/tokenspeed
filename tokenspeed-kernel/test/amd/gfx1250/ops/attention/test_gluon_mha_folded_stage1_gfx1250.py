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

"""gfx1250's Gluon stage 1 of the folded MHA decode against the Triton stage
1 it replaces for the K3.1 DSpark drafter's sliding window: the merged output
and LSE bit for bit, at the window's edges."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for the gfx1250 Gluon folded decode stage 1",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.mha._triton import decode  # noqa: E402

PAGE = 128
WINDOW_LEFT = 2047
GROUP, KV_HEADS, DIM = 6, 2, 64


def _problem(seq_lens, rows, *, seed):
    """Shuffled 128-token pages (a few never used) for requests of
    ``seq_lens`` keys, the drafter's six query heads per KV head."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pages = [max(1, -(-n // PAGE)) for n in seq_lens]
    total = sum(pages) + 3
    order = torch.randperm(total, device="cuda", generator=generator)
    table = torch.zeros(len(seq_lens), max(pages), dtype=torch.int32, device="cuda")
    start = 0
    for i, count in enumerate(pages):
        table[i, :count] = order[start : start + count].to(torch.int32)
        start += count
    shape = (total, PAGE, KV_HEADS, DIM)
    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    q = torch.randn(
        (len(seq_lens) * rows, GROUP * KV_HEADS, DIM),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    lens = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    return q, k, v, table, lens


def _decode(monkeypatch, max_gluon_splits, q, k, v, table, lens, rows):
    monkeypatch.setattr(decode, "_FOLDED_GLUON_MAX_KV_SPLITS_CDNA5", max_gluon_splits)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    decode.decode_attention_fwd_folded(
        q, k, v, out, table, lens, rows, PAGE, WINDOW_LEFT, 0, DIM**-0.5, lse_out=lse
    )
    return out, lse


# A window that starts on the request's first page (100 keys), a partly
# filled last page (1037), exactly the window plus the rows (2053), one far
# past the window (20000); one request (64 single-tile splits), and the
# mixes of c32's 16 and c48's 48 requests (16 and 6 splits of several tiles
# on MI455X, where the online rescale meets the value product).
@pytest.mark.parametrize("rows", [5, 8])
@pytest.mark.parametrize(
    "seq_lens",
    [
        [100],
        [1037],
        [2053],
        [20000],
        [100, 2053, 1037, 20000] * 4,
        [100, 2053, 1037, 20000] * 12,
    ],
    ids=["short", "partial-page", "window-edge", "long", "c32-batch", "c48-batch"],
)
def test_gluon_stage1_matches_triton_bit_for_bit(monkeypatch, seq_lens, rows):
    q, k, v, table, lens = _problem(seq_lens, rows, seed=len(seq_lens) + rows)
    want_out, want_lse = _decode(monkeypatch, 0, q, k, v, table, lens, rows)
    got_out, got_lse = _decode(monkeypatch, 64, q, k, v, table, lens, rows)
    assert torch.isfinite(want_out.float()).all()
    assert torch.equal(got_out.view(torch.int16), want_out.view(torch.int16))
    assert torch.equal(got_lse.view(torch.int32), want_lse.view(torch.int32))


@pytest.mark.parametrize("requests", [48, 16, 1])
def test_few_split_draft_grids_take_the_gluon_stage1(monkeypatch, requests):
    # On MI455X c48's 48 requests split each window six ways and c32's 16
    # sixteen ways; one request splits it 64 ways, whose single-tile
    # programs the Triton stage 1 keeps.
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha import folded_stage1

    rows = 5
    tiles = decode._folded_tiles(rows * GROUP, DIM)
    row_blocks = -(-rows * GROUP // tiles["block_m"])
    splits = decode._folded_kv_splits(
        requests, KV_HEADS * row_blocks, tiles["programs_per_cu"]
    )
    routed = splits <= decode._FOLDED_GLUON_MAX_KV_SPLITS_CDNA5

    calls = []
    launch = folded_stage1.launch_gluon_mha_folded_stage1_gfx1250

    def counted(*args, **kwargs):
        calls.append(args[7])
        return launch(*args, **kwargs)

    monkeypatch.setattr(
        folded_stage1, "launch_gluon_mha_folded_stage1_gfx1250", counted
    )
    q, k, v, table, lens = _problem([20000] * requests, rows, seed=requests)
    out = torch.empty_like(q)
    decode.decode_attention_fwd_folded(
        q, k, v, out, table, lens, rows, PAGE, WINDOW_LEFT, 0, DIM**-0.5
    )
    assert calls == ([splits] if routed else [])


@pytest.mark.parametrize("rows", [5, 7])
def test_startup_warmup_prepares_the_stage1_of_every_request_count(rows):
    # Eager rounds (a prefill round's draft block) decode at their own request
    # count, up to the speculative --max-num-seqs default of 80, and the counts
    # choose different stage-1 launches. One warmup decode must compile them
    # all, over a fixed cache pool and table as the drafter's backend holds.
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha import (
        folded_merge,
        folded_stage1,
    )
    from utils import assert_warmup_covers

    most, seq_len = 80, 2053
    q_all, k, v, table, lens = _problem([seq_len] * most, rows, seed=rows)

    def run(requests, warm=False):
        q = q_all[: requests * rows].clone()
        out = torch.empty_like(q)
        with kernel_warmup(enabled=warm):
            decode.decode_attention_fwd_folded(
                q,
                k,
                v,
                out,
                table[:requests],
                lens[:requests],
                rows,
                PAGE,
                WINDOW_LEFT,
                0,
                DIM**-0.5,
            )

    assert_warmup_covers(
        (
            decode._fwd_folded_kernel_stage1,
            folded_stage1.gluon_mha_folded_stage1_gfx1250,
            folded_merge.gluon_mha_folded_merge_gfx1250,
        ),
        lambda: run(8, warm=True),
        run,
        range(1, most + 1),
    )
