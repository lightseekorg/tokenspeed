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

"""DSA sparse attention over latent pools past 2**31 and 2**32 bytes: rows at
the far end of a pool read exactly as the same rows of a small pool do.

A TP8 GLM-5.3 rank holds 4.1M FP8 latent rows of 576 bytes per layer
(2.36 GB), which the 32-key core, the 64-key prefill core, the 128-key
decode core and the union prefill core address with unsigned 32-bit buffer
offsets; a pool past 2**32 bytes takes 64-bit copies there. Each pool here is
just past its bound and only its last pages are written, so the test stays
cheap."""

from __future__ import annotations

import math

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("gfx950's DSA attention", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import attention as gfx950_dsa
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import (
    union_prefill,
)

_DIM = 576
_RANK = 512
_ROPE = 64
_NOPE = 192
_TOPK = 2048
# Rows past a pool's addressing bound, then a few pages more.
_FAR_ROWS = 4096
# FP8 E4M3 (fn) NaN.
_NAN_BYTE = 0x7F


@pytest.fixture(scope="module", params=(2**31, 2**32), ids=("past-2^31", "past-2^32"))
def far_pool(request):
    """A pool just past ``request.param`` bytes whose last pages hold random
    latent rows and the rest NaN bytes, and those rows alone as a small
    pool."""
    rows = (request.param + _DIM - 1) // _DIM + _FAR_ROWS
    generator = torch.Generator(device="cuda").manual_seed(0)
    # The rows before the near ones hold FP8 NaN bytes, as a free or stale
    # page may: no core may read a row its selection does not reach.
    pool = torch.full((rows, _DIM), _NAN_BYTE, device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    near = (
        torch.randn((_FAR_ROWS, _DIM), device="cuda", generator=generator) * 0.5
    ).to(torch.float8_e4m3fn)
    pool[-_FAR_ROWS:] = near
    assert (rows - _FAR_ROWS) * _DIM >= request.param
    yield pool, near
    del pool


def _selection(tokens: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    # Full rows, a short one and an empty one; -1 past each row's length.
    lens = torch.tensor(
        [(_TOPK, 777, 0, _TOPK)[row % 4] for row in range(tokens)],
        device="cuda",
        dtype=torch.int32,
    )
    rows = torch.full((tokens, _TOPK), -1, device="cuda", dtype=torch.int32)
    for row, length in enumerate(lens.tolist()):
        rows[row, :length] = torch.randperm(
            _FAR_ROWS, device="cuda", generator=generator
        )[:length].to(torch.int32)
    q = (torch.randn((tokens, 8, _DIM), device="cuda", generator=generator) * 0.5).to(
        torch.float8_e4m3fn
    )
    return q, rows, lens


def _far(rows: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    return torch.where(rows >= 0, rows + (pool.shape[0] - _FAR_ROWS), rows)


# From 32 rows a decode takes the 128-key decode core (160 rows: one split).
@pytest.mark.parametrize("tokens", (1, 4, 32, 160))
@pytest.mark.parametrize(
    "launch",
    (
        gfx950_dsa.launch_gluon_dsa_decode_gfx950,
        gfx950_dsa.launch_gluon_dsa_prefill_gfx950,
    ),
    ids=("decode", "prefill"),
)
def test_far_rows_read_as_near_rows(far_pool, launch, tokens: int) -> None:
    pool, near = far_pool
    q, rows, lens = _selection(tokens, seed=tokens)
    args = (_NOPE, _RANK, _ROPE, 1.0 / math.sqrt(_NOPE + _ROPE), 64)
    expected = launch(q, near, None, rows, lens, _FAR_ROWS, *args)
    out = launch(q, pool, None, _far(rows, pool), lens, pool.shape[0], *args)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


# 32 rows take the decode core's two KV stages, 160 rows its one.
@pytest.mark.parametrize("tokens", (4, 32, 160))
def test_far_rows_project_as_near_rows(far_pool, tokens: int) -> None:
    pool, near = far_pool
    q, rows, lens = _selection(tokens, seed=100 + tokens)
    weight = (torch.randn((8, 256, _RANK), device="cuda", generator=None) * 0.05).to(
        torch.bfloat16
    )
    value_weight = weight.transpose(1, 2)
    args = (_NOPE, _RANK, _ROPE, 1.0 / math.sqrt(_NOPE + _ROPE), 64)
    expected = torch.empty((tokens, 8 * 256), device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(expected)
    gfx950_dsa.launch_gluon_dsa_decode_projected_value_gfx950(
        q, near, rows, lens, _FAR_ROWS, *args, value_weight, out=expected
    )
    gfx950_dsa.launch_gluon_dsa_decode_projected_value_gfx950(
        q, pool, _far(rows, pool), lens, pool.shape[0], *args, value_weight, out=out
    )
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("tokens", (1, 4, 33))
def test_far_rows_read_as_near_rows_in_the_union_prefill(far_pool, tokens: int) -> None:
    """The union core lists slots in first-selection order, which does not
    depend on their values, so far rows reproduce the near result bit for
    bit."""
    pool, near = far_pool
    q, rows, lens = _selection(tokens, seed=200 + tokens)
    args = (_NOPE, _RANK, _ROPE, 1.0 / math.sqrt(_NOPE + _ROPE), 64)
    kwargs = {
        "q_len_per_req": 1,
        "logit_cap": 0.0,
        "k_scale": 1.0,
        "return_lse": False,
        "out": None,
    }
    launch = union_prefill.launch_gluon_dsa_prefill_union_gfx950
    expected = launch(q, near, None, rows, lens, _FAR_ROWS, *args, **kwargs)
    out = launch(q, pool, None, _far(rows, pool), lens, pool.shape[0], *args, **kwargs)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
