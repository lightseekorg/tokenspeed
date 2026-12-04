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
@pytest.mark.parametrize(
    "heads, width",
    [
        (1, 128),
        (16, 128),
        (64, 128),
        (7, 640),
        (16, 640),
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
@pytest.mark.parametrize(
    "tokens, start, ratio",
    [(70, 0, 2), (64, 4000, 2), (37, 100, 0), (128, 7872, 1)],
)
def test_gluon_dsv41_dense_prefill_serving_layout(
    tokens: int, start: int, ratio: int
) -> None:
    q, kv, indices, lens, sink = _serving_case(tokens, start, ratio, 16, seed=3)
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


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 dsv41_dense_prefill row bound")
@pytest.mark.parametrize("heads", [16, 64])
def test_gluon_dsv41_dense_prefill_kv_row_bound(heads: int) -> None:
    """Both gfx950 kernels (generic H=16, compact H=64) read the last row a
    bounded kv may hold, and reject one row more.

    Batched V4.1 prefill packs requests into one kv up to this bound. The
    compact H=64/128 kernel assumes compact indices: every position below
    ``lens`` is a valid row and it does not skip -1 pads. So each call keeps
    its -1 pads at or past ``lens``, the contract both kernels accept.
    """
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        DSV41_DENSE_PREFILL_MAX_KV_ROWS,
    )

    bound = dsv41.dense_prefill_max_kv_rows()
    assert bound == DSV41_DENSE_PREFILL_MAX_KV_ROWS
    torch.manual_seed(23)
    device = torch.device("cuda:0")
    tokens, width = 3, 640
    first = bound - width
    kv = torch.zeros((bound + 1, 512), dtype=torch.bfloat16, device=device)
    kv[first:bound] = torch.randn((width, 512), dtype=torch.bfloat16, device=device)
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    sink = torch.linspace(-2, 2, heads, dtype=torch.float32, device=device)
    scale = 512**-0.5
    # Only the last row the bound allows; the -1 pads lie past lens.
    indices = torch.full((tokens, width), -1, dtype=torch.int32, device=device)
    indices[:, 0] = bound - 1
    lens = torch.ones((tokens,), dtype=torch.int32, device=device)
    actual = dsv41.dense_prefill(
        q,
        kv[:bound],
        indices,
        lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    expected = _reference(q, kv[bound - 1 :], indices.clamp_max(0), lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)
    # The full width of the top rows, ending at the last row the bound allows.
    rows = torch.arange(first, bound, dtype=torch.int32, device=device)
    full = rows.expand(tokens, width).contiguous()
    full_lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    actual = dsv41.dense_prefill(
        q,
        kv[:bound],
        full,
        full_lens,
        sink,
        scale,
        out=None,
        lse=None,
        override=None,
        solution=None,
    )
    expected = _reference(q, kv[first:bound], full - first, full_lens, sink, scale)
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)
    with pytest.raises(ValueError, match="32-bit buffer offsets"):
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
