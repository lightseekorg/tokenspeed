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

"""gfx950's native-FP8 DSA cores never let a pool row that no token selects
change a result: free or stale KV pages can hold any bytes.

Every core runs twice on one selection: once with the unselected pool rows
finite, once with them FP8 NaN. The outputs must match bit for bit. The
selections leave tiles partly empty (short rows, -1 holes, empty rows) and
never select pool row 0, which the cores may gather for an empty position."""

from __future__ import annotations

import math

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("gfx950's DSA attention", allow_module_level=True)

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
_TOPK = 2048
_SLOTS = 16384
# Slots any row may select: [1, _SELECTABLE). Row 0 and the rest stay
# unselected.
_SELECTABLE = 12288
# FP8 E4M3 (fn) NaN.
_NAN_BYTE = 0x7F
_ARGS = (_NOPE, _RANK, _ROPE, 1.0 / math.sqrt(_NOPE + _ROPE), 64)


def _selection(tokens: int, heads: int, seed: int):
    """Rows of adjacent-row-like selections over the selectable slots: full
    rows, short rows, empty rows and rows with -1 holes."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand((tokens, _SELECTABLE - 1), device="cuda", generator=generator)
    # A shared component keeps adjacent rows' selections overlapping.
    scores += torch.rand((1, _SELECTABLE - 1), device="cuda", generator=generator)
    rows = (scores.topk(_TOPK, dim=1).indices + 1).to(torch.int32)
    lens = torch.randint(
        1, _TOPK + 1, (tokens,), device="cuda", generator=generator, dtype=torch.int32
    )
    lens[::3] = _TOPK
    lens[2::7] = 0
    holes = torch.rand((tokens, _TOPK), device="cuda", generator=generator) < 0.01
    rows = torch.where(holes, -1, rows)
    q = (
        torch.randn((tokens, heads, _DIM), device="cuda", generator=generator) * 0.5
    ).to(torch.float8_e4m3fn)
    return q, rows.contiguous(), lens


def _pools(rows: torch.Tensor, lens: torch.Tensor, seed: int):
    """``(finite, poisoned)``: one pool of random rows, and the same with
    every row the selection does not reach set to NaN bytes."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    finite = (torch.randn((_SLOTS, _DIM), device="cuda", generator=generator) * 0.5).to(
        torch.float8_e4m3fn
    )
    cols = torch.arange(rows.shape[1], device="cuda")[None, :]
    selected = torch.zeros(_SLOTS, device="cuda", dtype=torch.bool)
    live = (cols < lens[:, None]) & (rows >= 0)
    selected[rows[live].long()] = True
    assert not selected[0]
    poisoned = finite.clone()
    poisoned.view(torch.uint8)[~selected] = _NAN_BYTE
    return finite, poisoned


def _assert_poison_free(launch, tokens: int, heads: int, seed: int) -> None:
    q, rows, lens = _selection(tokens, heads, seed)
    finite, poisoned = _pools(rows, lens, seed + 1)
    expected = launch(q, finite, rows, lens)
    out = launch(q, poisoned, rows, lens)
    assert not torch.isnan(expected.float()).any()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def _union_prefill(q, kv, rows, lens):
    return union_prefill.launch_gluon_dsa_prefill_union_gfx950(
        q,
        kv,
        None,
        rows,
        lens,
        _SLOTS,
        *_ARGS,
        q_len_per_req=1,
        logit_cap=0.0,
        k_scale=1.0,
        return_lse=False,
        out=None,
    )


def _row_prefill(q, kv, rows, lens):
    return gfx950_dsa.launch_gluon_dsa_prefill_gfx950(
        q, kv, None, rows, lens, _SLOTS, *_ARGS
    )


def _decode(q, kv, rows, lens):
    return gfx950_dsa.launch_gluon_dsa_decode_gfx950(
        q, kv, None, rows, lens, _SLOTS, *_ARGS
    )


@pytest.mark.parametrize("heads", (16, 8))
@pytest.mark.parametrize("tokens", (1, 4, 33, 8192))
def test_union_prefill_ignores_unselected_rows(tokens: int, heads: int) -> None:
    _assert_poison_free(_union_prefill, tokens, heads, seed=tokens * 10 + heads)


@pytest.mark.parametrize("heads", (16, 8))
@pytest.mark.parametrize("tokens", (1, 4, 33, 1024))
def test_row_prefill_ignores_unselected_rows(tokens: int, heads: int) -> None:
    _assert_poison_free(_row_prefill, tokens, heads, seed=tokens * 10 + heads + 1)


# Decode batches of these sizes reach every decode core.
@pytest.mark.parametrize("heads", (16, 8))
@pytest.mark.parametrize("tokens", (1, 4, 32, 33, 160))
def test_decode_ignores_unselected_rows(tokens: int, heads: int) -> None:
    _assert_poison_free(_decode, tokens, heads, seed=tokens * 10 + heads + 2)
