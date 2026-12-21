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

"""GFX950/GFX1250 dense ``dsv41_dense_prefill`` gluon checks for H=16 serving widths."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
    torch_dsv41_dense_attention,
)
from tokenspeed_kernel.ops.attention import dsv41

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

from utils import assert_no_triton_compile, is_cdna4, is_cdna5  # noqa: E402


def _reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    lens: torch.Tensor,
    sink: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return torch_dsv41_dense_attention(q, kv, indices, lens, sink, scale)[0]


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()), reason="AMD dsv41_dense_prefill gluon"
)
# Heads are runtime: a partial 16-head group, a full one, and several groups.
# 64 and 128 heads above width 128 take the 64-head sparse kernel.
@pytest.mark.parametrize(
    "heads, width",
    [
        (1, 128),
        (16, 128),
        (64, 128),
        (7, 640),
        (16, 640),
        (64, 640),
        (128, 640),
    ],
)
def test_gluon_dsv41_dense_prefill_matches_reference(heads: int, width: int) -> None:
    torch.manual_seed(17)
    device = torch.device("cuda:0")
    tokens = 5
    kv_rows = width + 32
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((kv_rows, 512), dtype=torch.bfloat16, device=device)
    indices = torch.randint(
        -2, kv_rows + 8, (tokens, width), dtype=torch.int32, device=device
    )
    lens = torch.tensor([width, 1, 0, width // 2, 3], dtype=torch.int32, device=device)
    sink = torch.linspace(-4, 4, heads, dtype=torch.float32, device=device)
    scale = 512**-0.5
    expected = _reference(q, kv, indices, lens, sink, scale)
    actual = dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    torch.testing.assert_close(actual, expected, atol=8e-3, rtol=8e-3)
    triton = dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution="triton",
    )
    torch.testing.assert_close(actual, triton, atol=8e-3, rtol=8e-3)
    assert torch.count_nonzero(actual[2]).item() == 0


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill gluon")
@pytest.mark.parametrize("block_k", [64, 32])
def test_gluon_dsv41_dense_prefill_sparse_leading_holes(block_k: int) -> None:
    """Heads with a -inf sink still attend to the rows after whole tiles of holes.

    Before a token's first row such a head has no finite score yet. Token t's
    selection starts with lead[t] holes: whole loop tiles and, for the longest
    runs, the penultimate tile too.
    """
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_sparse import (
        gluon_dsv41_dense_prefill_sparse_gfx950,
    )

    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(47)
    heads, width, kv_rows = 64, 256, 1024
    lead = torch.tensor([0, 64, 192, 224], device=device)
    tokens = lead.numel()
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    kv = torch.randn(
        (kv_rows, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    indices = torch.randint(
        0,
        kv_rows,
        (tokens, width),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    indices.masked_fill_(torch.arange(width, device=device) < lead[:, None], -1)
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=generator)
    sink[::2] = -float("inf")
    scale = 512**-0.5
    actual = gluon_dsv41_dense_prefill_sparse_gfx950(
        q=q,
        kv=kv,
        indices=indices,
        lens=lens,
        attn_sink=sink,
        softmax_scale=scale,
        block_k=block_k,
    )
    expected = _reference(q, kv, indices, lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=8e-3, rtol=8e-3)


def _serving_case(
    tokens: int, start: int, ratio: int, heads: int, seed: int
) -> tuple[torch.Tensor, ...]:
    """Inputs laid out like the V4.1 prefill workspace.

    Rows are [SWA prefix | current chunk | compressed history]; each token
    selects its 128-row sliding window (``-1`` before position 0) followed,
    when ``ratio`` is nonzero, by up to 512 top-k history rows padded with -1.
    """
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(seed)
    prefix = min(start, 127)
    positions = start + torch.arange(tokens, device=device)
    window = positions[:, None] - torch.arange(127, -1, -1, device=device)
    indices = torch.where(window >= 0, window - (start - prefix), -1)
    rows = prefix + tokens
    if ratio:
        history = (start + tokens) // ratio
        scores = torch.rand(tokens, history, device=device, generator=generator)
        visible = (
            torch.arange(history, device=device)[None, :]
            < ((positions + 1) // ratio)[:, None]
        )
        values, picked = scores.masked_fill(~visible, -1.0).topk(
            min(512, history), dim=1
        )
        picked = torch.where(values >= 0, picked + rows, -1)
        picked = torch.nn.functional.pad(picked, (0, 512 - picked.shape[1]), value=-1)
        indices = torch.cat((indices, picked), dim=1)
        rows += history
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    kv = torch.randn(
        (rows, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    lens = torch.full((tokens,), indices.shape[1], dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=generator)
    return q, kv, indices.to(torch.int32).contiguous(), lens, sink


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()), reason="AMD dsv41_dense_prefill gluon"
)
@pytest.mark.parametrize("heads", [16, 64])
# Holes: a window before position 0 and top-k rows past a short history are -1.
# With 64 heads, 300 tokens take the sparse kernel's 32-row tiles.
@pytest.mark.parametrize(
    "tokens, start, ratio",
    [(70, 0, 2), (64, 4000, 2), (37, 100, 0), (128, 7872, 1), (300, 0, 1)],
)
def test_gluon_dsv41_dense_prefill_serving_layout(
    tokens: int, start: int, ratio: int, heads: int
) -> None:
    q, kv, indices, lens, sink = _serving_case(tokens, start, ratio, heads, seed=3)
    scale = 512**-0.5
    actual = dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    expected = _reference(q, kv, indices, lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()), reason="AMD dsv41_dense_prefill gluon"
)
@pytest.mark.parametrize("width", [384, 512, 768, 1024, 1152])
def test_gluon_dsv41_dense_prefill_registered_widths(width: int) -> None:
    torch.manual_seed(5)
    device = torch.device("cuda:0")
    tokens, heads, kv_rows = 6, 16, width + 40
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((kv_rows, 512), dtype=torch.bfloat16, device=device)
    indices = torch.randint(
        -1, kv_rows, (tokens, width), dtype=torch.int32, device=device
    )
    lens = torch.tensor(
        [width, width - 31, 33, 0, 1, width], dtype=torch.int32, device=device
    )
    sink = torch.full((heads,), -float("inf"), dtype=torch.float32, device=device)
    sink[::2] = 0.5
    scale = 512**-0.5
    actual = dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    expected = _reference(q, kv, indices, lens, sink, scale).nan_to_num(0.0)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill gluon")
# A 32,768-token step with every head on the rank: q is 2 GiB, then more than
# 2 GiB. 128 heads with width 640 take the sparse kernel, whose last token row
# starts 2**31 elements into q and out. The launcher picks its 32-row tile at
# this size, so the 64-row tile is called directly.
@pytest.mark.parametrize(
    "tokens, heads, width, block_k",
    [
        (32768, 64, 128, None),
        (33024, 64, 128, None),
        (32769, 128, 640, None),
        (32769, 128, 640, 64),
    ],
)
def test_gluon_dsv41_dense_prefill_large_q(
    tokens: int, heads: int, width: int, block_k: int | None
) -> None:
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(29)
    kv_rows = 4096
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    kv = torch.randn(
        (kv_rows, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    indices = torch.randint(
        0,
        kv_rows,
        (tokens, width),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    lens[1::3] = width // 2
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=generator)
    scale = 512**-0.5
    out = torch.full_like(q, float("nan"))
    if block_k is None:
        dsv41.dense_prefill(
            q,
            kv,
            indices,
            lens,
            sink,
            scale,
            out=out,
            lse=None,
            override="gluon_dsv41_dense_prefill_gfx950",
            solution=None,
        )
    else:
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_sparse import (
            gluon_dsv41_dense_prefill_sparse_gfx950,
        )

        gluon_dsv41_dense_prefill_sparse_gfx950(
            q=q,
            kv=kv,
            indices=indices,
            lens=lens,
            attn_sink=sink,
            softmax_scale=scale,
            out=out,
            block_k=block_k,
        )
    # Every element is written exactly where it belongs: rows across the whole
    # of q, including those on both sides of the 2 GiB byte and 2**31 element
    # offsets, match the reference.
    assert not out.isnan().any()
    # The first rows at 2 GiB (2**30 elements) and at 2**31 elements.
    gib2_row, elements_row = 2**30 // (heads * 512), 2**31 // (heads * 512)
    spread = {0, 1, tokens // 2, tokens - 2, tokens - 1}
    spread |= {gib2_row - 1, gib2_row, elements_row - 1, elements_row}
    rows = torch.tensor(sorted(r for r in spread if r < tokens), device=device)
    expected = _reference(q[rows], kv, indices[rows], lens[rows], sink, scale)
    torch.testing.assert_close(out[rows], expected, atol=8e-3, rtol=8e-3)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill gluon")
def test_gluon_dsv41_dense_prefill_indices_past_2gib() -> None:
    # Tokens whose rows of indices start on both sides of 2 GiB read their own
    # selection. One head keeps q at 512 MiB, and empty selections everywhere
    # but the checked rows keep the launch cheap.
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(31)
    width, kv_rows = 1024, 4096
    first_past_2gib = 2**31 // (width * 4)
    tokens = first_past_2gib + 1
    q = torch.randn(
        (tokens, 1, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    kv = torch.randn(
        (kv_rows, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    indices = torch.randint(
        0,
        kv_rows,
        (tokens, width),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    rows = torch.tensor([0, first_past_2gib - 1, first_past_2gib], device=device)
    lens = torch.zeros(tokens, dtype=torch.int32, device=device)
    lens[rows] = width
    sink = torch.zeros(1, dtype=torch.float32, device=device)
    scale = 512**-0.5
    out = dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override="gluon_dsv41_dense_prefill_gfx950",
        solution=None,
    )
    expected = _reference(q[rows], kv, indices[rows], lens[rows], sink, scale)
    torch.testing.assert_close(out[rows], expected, atol=8e-3, rtol=8e-3)


@pytest.fixture(scope="module")
def kv_past_2gib() -> torch.Tensor:
    """BF16 rows past 2 GiB, the reach of 32-bit buffer byte offsets."""
    generator = torch.Generator(device="cuda:0").manual_seed(41)
    return torch.randn(
        ((1 << 21) + 4096, 512),
        dtype=torch.bfloat16,
        device="cuda:0",
        generator=generator,
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill gluon")
# The generic kernel, and the sparse kernel's 64- and 32-row tiles.
@pytest.mark.parametrize(
    "heads, width, tokens", [(16, 128, 64), (64, 640, 64), (64, 640, 300)]
)
def test_gluon_dsv41_dense_prefill_reads_kv_past_2gib(
    kv_past_2gib: torch.Tensor, heads: int, width: int, tokens: int
) -> None:
    """One call reads rows over a workspace of more than 2^21 1 KiB rows.

    Each token selects rows spread over the whole workspace and ends with
    rows from its far end, past what 32-bit buffer offsets address. Holes,
    rows at or past the end, and slots past a shorter length are skipped.
    """
    kv = kv_past_2gib
    rows = kv.shape[0]
    device = kv.device
    generator = torch.Generator(device=device).manual_seed(43)
    indices = torch.randint(
        0, rows, (tokens, width), dtype=torch.int32, device=device, generator=generator
    )
    far = (
        torch.arange(32, device=device)[None, :] * 61
        + torch.arange(tokens, device=device)[:, None]
    )
    indices[:, -32:] = (rows - 1 - far % 4096).to(torch.int32)
    indices[:, 1:-32:9] = -1
    indices[:, 4:-32:9] = rows
    indices[:, 7:-32:9] = 2**31 - 1
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    lens[1::2] = width - 21
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=generator)
    scale = 512**-0.5
    actual = dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    expected = _reference(q, kv, indices, lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill gluon")
# The generic kernel, and the sparse kernel's 64- and 32-row tiles.
@pytest.mark.parametrize(
    "heads, width, tokens", [(16, 128, 64), (64, 640, 64), (64, 640, 300)]
)
def test_gluon_dsv41_dense_prefill_kv_slice_does_not_recompile(
    kv_past_2gib: torch.Tensor, heads: int, width: int, tokens: int
) -> None:
    """A short slice of a workspace past 2 GiB reuses the full slice's kernel.

    Serving passes each batch the leading rows of one workspace; this slice's
    row count, unlike the workspace's, is not a multiple of 16. Rows past the
    slice but still inside the workspace are out of range for that batch.
    """
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill import (
        gluon_dsv41_dense_prefill_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_sparse import (
        gluon_dsv41_dense_prefill_sparse_k32_gfx950,
        gluon_dsv41_dense_prefill_sparse_k64_gfx950,
    )

    device = kv_past_2gib.device
    generator = torch.Generator(device=device).manual_seed(53)
    short_rows = 4095
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=generator
    )
    indices = torch.randint(
        0,
        2 * short_rows,
        (tokens, width),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=generator)
    scale = 512**-0.5
    dsv41.dense_prefill(
        q,
        kv_past_2gib,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    short = kv_past_2gib[:short_rows]
    with assert_no_triton_compile(
        gluon_dsv41_dense_prefill_gfx950,
        gluon_dsv41_dense_prefill_sparse_k64_gfx950,
        gluon_dsv41_dense_prefill_sparse_k32_gfx950,
    ):
        actual = dsv41.dense_prefill(
            q,
            short,
            indices,
            lens,
            sink,
            scale,
            out=None,
            lse=None,
            override=None,
            solution=None,
        )
    expected = _reference(q, short, indices, lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 dsv41_dense_prefill gluon")
@pytest.mark.parametrize("requests", [1, 16])
def test_gluon_dsv41_dense_prefill_dspark_window(requests: int) -> None:
    """DSpark draft attention: 5 block rows select a 128-row window plus the block.

    The 64 heads include 48 zero-padded ones.
    """
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41.dense_prefill import (
        launch_gluon_dsv41_dense_prefill_gfx1250,
    )

    torch.manual_seed(9)
    device = torch.device("cuda:0")
    window, block, heads, real_heads = 128, 5, 64, 16
    width = window + block
    tokens = requests * block
    kv = torch.randn((requests * width, 512), dtype=torch.bfloat16, device=device)
    rows = torch.arange(requests * width, dtype=torch.int32, device=device)
    indices = rows.view(requests, width).repeat_interleave(block, dim=0)
    indices[0, :7] = -1
    indices = indices.contiguous()
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    q[:, :real_heads] = torch.randn(
        (tokens, real_heads, 512), dtype=torch.bfloat16, device=device
    )
    sink = torch.full((heads,), -float("inf"), dtype=torch.float32, device=device)
    sink[:real_heads] = torch.linspace(-3, 3, real_heads, device=device)
    scale = 512**-0.5
    actual = dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    expected = _reference(q, kv, indices, lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)
    direct = launch_gluon_dsv41_dense_prefill_gfx1250(q, kv, indices, lens, sink, scale)
    assert torch.equal(actual, direct)


def _dspark_window_case(requests: int, heads: int, seed: int):
    """DSpark draft rows: 5 block rows select a 128-row window plus the block.

    History columns are -1 where the slot is invalid; the block's own rows are
    always visible. Heads past 16 are the zero/-inf padding rope_pad_query adds.
    """
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(seed)
    window, block, real_heads = 128, 5, 16
    width = window + block
    tokens = requests * block
    kv = torch.randn(
        (requests * width, 512),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    rows = torch.arange(requests * width, dtype=torch.int32, device=device)
    indices = rows.view(requests, width).repeat_interleave(block, dim=0)
    # Short histories: request r has its first (r * 37) % 129 window slots invalid.
    invalid = (torch.arange(requests, device=device) * 37) % (window + 1)
    hidden = torch.arange(width, device=device)[None, :] < invalid[:, None]
    indices = indices.masked_fill(hidden.repeat_interleave(block, dim=0), -1)
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    q[:, :real_heads] = torch.randn(
        (tokens, real_heads, 512),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    sink = torch.full((heads,), -float("inf"), dtype=torch.float32, device=device)
    sink[:real_heads] = torch.linspace(-3, 3, real_heads, device=device)
    return q, kv, indices.contiguous(), lens, sink


def _dense_prefill(q, kv, indices, lens, sink, scale, solution=None):
    return dsv41.dense_prefill(
        q,
        kv,
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=solution,
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill gluon")
@pytest.mark.parametrize("requests", [1, 8, 32, 64])
def test_gluon_dsv41_dense_prefill_dspark_window_gfx950(requests: int) -> None:
    """Width 133 reaches the gfx950 Gluon kernel; 16 real heads need no padding."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill import (
        launch_gluon_dsv41_dense_prefill_gfx950,
    )

    scale = 512**-0.5
    q, kv, indices, lens, sink = _dspark_window_case(requests, 16, seed=9)
    actual = _dense_prefill(q, kv, indices, lens, sink, scale)
    direct = launch_gluon_dsv41_dense_prefill_gfx950(q, kv, indices, lens, sink, scale)
    assert torch.equal(actual, direct)
    expected = _reference(q, kv, indices, lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)
    triton = _dense_prefill(q, kv, indices, lens, sink, scale, solution="triton")
    torch.testing.assert_close(actual, triton, atol=4e-3, rtol=1e-2)

    # The 64-head padded layout the draft used before stays on the generic
    # kernel (the compact H64 helper needs a 64-multiple width) and its real
    # heads match the unpadded launch exactly.
    padded = torch.zeros((q.shape[0], 64, 512), dtype=q.dtype, device=q.device)
    padded[:, :16] = q
    padded_sink = torch.full((64,), -float("inf"), dtype=sink.dtype, device=q.device)
    padded_sink[:16] = sink
    wide = _dense_prefill(padded, kv, indices, lens, padded_sink, scale)
    assert torch.equal(wide[:, :16], actual)
    # Padded heads (q=0, sink=-inf) average the valid rows; they are not zero.
    torch.testing.assert_close(
        wide,
        _dense_prefill(padded, kv, indices, lens, padded_sink, scale, "triton"),
        atol=4e-3,
        rtol=1e-2,
    )

    # A ragged active length inside the last 32-row tile still masks the tail.
    short = lens.clone()
    short[::2] = 130
    actual = _dense_prefill(q, kv, indices, short, sink, scale)
    expected = _reference(q, kv, indices, short, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)


@pytest.mark.skipif(
    not (is_cdna4() or is_cdna5()), reason="AMD dsv41_dense_prefill gluon"
)
def test_gluon_dsv41_dense_prefill_does_not_recompile() -> None:
    if is_cdna4():
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill import (
            gluon_dsv41_dense_prefill_gfx950 as kernel,
        )
    else:
        from tokenspeed_kernel_amd.ops.gfx1250.attention.dsv41.dense_prefill import (
            gluon_dsv41_dense_prefill_gfx1250 as kernel,
        )

    scale = 512**-0.5
    # Token counts, kv rows, and lengths vary per batch; none may specialize.
    dsv41.dense_prefill(
        *_serving_case(17, 33, 2, 16, seed=0),
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    with assert_no_triton_compile(kernel):
        for tokens, start in ((1, 0), (16, 64), (32, 160), (129, 7000), (641, 3)):
            q, kv, indices, lens, sink = _serving_case(tokens, start, 2, 16, seed=1)
            lens[::3] = 17
            dsv41.dense_prefill(
                q,
                kv,
                indices,
                lens,
                sink,
                scale,
                out=None,
                lse=None,
                override=None,
                solution=None,
            )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill gluon")
def test_gluon_dsv41_dense_prefill_sparse_does_not_recompile() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_sparse import (
        gluon_dsv41_dense_prefill_sparse_k32_gfx950,
        gluon_dsv41_dense_prefill_sparse_k64_gfx950,
    )

    scale = 512**-0.5
    # 64 heads at width 640 take the sparse kernel: 64-row tiles up to 256
    # tokens, 32-row tiles above. Token counts, kv rows, and lengths vary per
    # batch; none may specialize.
    for tokens in (17, 300):
        _dense_prefill(*_serving_case(tokens, 33, 2, 64, seed=0), scale)
    with assert_no_triton_compile(
        gluon_dsv41_dense_prefill_sparse_k64_gfx950,
        gluon_dsv41_dense_prefill_sparse_k32_gfx950,
    ):
        for tokens, start in ((1, 0), (16, 64), (32, 160), (129, 7000), (641, 3)):
            q, kv, indices, lens, sink = _serving_case(tokens, start, 2, 64, seed=1)
            lens[::3] = 17
            _dense_prefill(q, kv, indices, lens, sink, scale)
