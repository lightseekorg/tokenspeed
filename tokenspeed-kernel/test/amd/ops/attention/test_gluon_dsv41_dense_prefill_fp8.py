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

"""gfx950 FP8-dot prefill attention over an E4M3 workspace.

Tolerances. The kernel quantizes q to E4M3 with one scale per (token, head)
and P to E4M3 before the PV MFMA; K and V are the workspace's E4M3 codes. So
against the torch reference fed the same quantized q and the E4M3 workspace
values, the error is P's rounding: each weight carries a relative error of at
most 2**-4 (three mantissa bits, round to nearest even), so an output element
is off by at most 2**-4 of the same attention over |V| (``attn_abs`` below),
plus the BF16 store (2**-8 relative) and FP32 accumulation order (an absolute
4e-3). Against the exact BF16-q reference over the same values, q's rounding
adds a score error (also 2**-4 relative per element, about 3.6 % rms): on these
random inputs the worst cosine similarity per token and head measured 0.9974
(gfx950, first run), so the check is at least 0.995, about twice that
deviation.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsv41 import (
    torch_dsv41_dense_attention,
)
from tokenspeed_kernel.ops.attention import dsv41

pytest.importorskip("tokenspeed_triton")
pytest.importorskip("tokenspeed_kernel_amd", reason="AMD kernel package is optional")

from tokenspeed_kernel.benchmark.generators.dsv41 import (  # noqa: E402
    prefill_batch_layout,
)
from utils import assert_no_triton_compile, is_cdna4  # noqa: E402

E4M3_MAX = 448.0
needs_gfx950 = pytest.mark.skipif(
    not is_cdna4() or not torch.cuda.is_available(), reason="gfx950 FP8 prefill gluon"
)


def _quantize_q(q: torch.Tensor) -> torch.Tensor:
    """q as the kernel's prologue rounds it: E4M3 with amax / 448 per head."""
    q32 = q.float()
    scale = q32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / E4M3_MAX
    codes = (q32 / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return codes.float() * scale


def _attend(q32, kv8, indices, lens, sink, scale):
    """Vectorized torch_dsv41_dense_attention over E4M3 rows, FP32: (out,
    attention over |V|). Only the selected rows are widened."""
    codes = kv8.reshape(-1, 512).view(torch.uint8)
    rows = codes.shape[0]
    width = indices.shape[1]
    idx = indices.long()
    valid = (idx >= 0) & (idx < rows)
    valid &= torch.arange(width, device=idx.device)[None, :] < lens[:, None]
    keys = codes[idx.clamp(0, rows - 1)].view(torch.float8_e4m3fn).float()
    logits = torch.einsum("thd,twd->thw", q32, keys) * scale
    logits = logits.masked_fill(~valid[:, None, :], float("-inf"))
    sinks = sink.float()[None, :, None].expand(q32.shape[0], -1, 1)
    p = torch.cat((logits, sinks), dim=-1).softmax(dim=-1)[..., :-1]
    return torch.einsum("thw,twd->thd", p, keys), torch.einsum(
        "thw,twd->thd", p, keys.abs()
    )


def _check(actual, q, kv8, indices, lens, sink, scale):
    ref_q, attn_abs = _attend(_quantize_q(q), kv8, indices, lens, sink, scale)
    err = (actual.float() - ref_q).abs()
    bound = 2.0**-4 * attn_abs + 2.0**-8 * ref_q.abs() + 4e-3
    worst = (err / bound).max().item()
    assert worst <= 1.0, f"P rounding bound exceeded: max err / bound = {worst:.3f}"
    exact, _ = _attend(q.float(), kv8, indices, lens, sink, scale)
    live = exact.abs().amax(dim=-1) > 0
    cos = torch.nn.functional.cosine_similarity(actual.float(), exact, dim=-1)
    assert cos[live].min().item() >= 0.995, cos[live].min().item()
    # rows without a key come out exactly zero, as the BF16 kernel's
    assert torch.count_nonzero(actual[~live]).item() == 0
    return worst, cos[live].min().item()


def _fp8_rows(shape, generator, device):
    return torch.randn(shape, device=device, generator=generator).to(
        torch.float8_e4m3fn
    )


@needs_gfx950
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("width", [128, 133, 640])
def test_fp8_prefill_matches_reference_with_holes(heads: int, width: int) -> None:
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(41)
    tokens, kv_rows = 9, width + 96
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = _fp8_rows((kv_rows, 512), g, device)
    # -2 and rows past the workspace are holes, as -1 is
    indices = torch.randint(
        -2, kv_rows + 8, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    lens = torch.tensor(
        [width, 1, 0, width // 2, 3, width, 64, 65, width - 1],
        dtype=torch.int32,
        device=device,
    )
    sink = torch.linspace(-4, 4, heads, dtype=torch.float32, device=device)
    scale = 512**-0.5
    actual = dsv41.dense_prefill(
        q, kv8, indices, lens, sink, scale, out=None, lse=None, override=None,
        solution=None,
    )  # fmt: skip
    _check(actual, q, kv8, indices, lens, sink, scale)
    assert torch.count_nonzero(actual[2]).item() == 0
    # the owner reference agrees with the vectorized one on the E4M3 values
    owner, _ = torch_dsv41_dense_attention(
        _quantize_q(q), kv8.float(), indices, lens, sink, scale
    )
    mine, _ = _attend(_quantize_q(q), kv8, indices, lens, sink, scale)
    torch.testing.assert_close(owner, mine, atol=1e-5, rtol=1e-5)


@needs_gfx950
@pytest.mark.parametrize(
    "requests, ratio",
    [
        ("0:70", 2),
        ("4000:64,100:37", 2),
        ("7872:128,0:300", 1),
        ("200:96,9000:160", 0),
    ],
)
def test_fp8_prefill_serving_layout_through_selected_attention(
    requests: str, ratio: int
) -> None:
    """The backend's workspace order and holes, through the selected-attention
    launcher's prefill branch (the call the backend makes), against the
    reference and against the BF16 kernel on the same E4M3 values."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(7)
    pairs = [tuple(int(x) for x in r.split(":")) for r in requests.split(",")]
    layout = prefill_batch_layout(pairs, 128, 512, ratio, device)
    indices = layout["indices"]
    tokens, width = indices.shape
    q = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv8 = _fp8_rows((layout["workspace_rows"], 512), g, device)
    sink = torch.randn(64, dtype=torch.float32, device=device, generator=g)
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    scale = 512**-0.5
    actual = dsv41.selected_attention(
        q, None, None, None, None, None, None, sink, scale, None, tokens, None,
        kv8[:, None, :], indices, lse=None,
    )  # fmt: skip
    _check(actual, q, kv8, indices, lens, sink, scale)
    bf16 = dsv41.selected_attention(
        q, None, None, None, None, None, None, sink, scale, None, tokens, None,
        kv8.to(torch.bfloat16)[:, None, :], indices, lse=None,
    )  # fmt: skip
    cos = torch.nn.functional.cosine_similarity(actual.float(), bf16.float(), dim=-1)
    assert cos.min().item() >= 0.995, cos.min().item()


_OVERRIDES = {
    "none": {},
    "triton-attention": {"dsv41_selected_attention": "triton_dsv41_selected_attention"},
    "bf16-prefill": {"dsv41_dense_prefill": "gluon_dsv41_dense_prefill_gfx950"},
    "fp8-prefill": {"dsv41_dense_prefill": "gluon_dsv41_dense_prefill_fp8_gfx950"},
    "triton-attention+fp8-prefill": {
        "dsv41_selected_attention": "triton_dsv41_selected_attention",
        "dsv41_dense_prefill": "gluon_dsv41_dense_prefill_fp8_gfx950",
    },
    "triton-attention+bf16-prefill": {
        "dsv41_selected_attention": "triton_dsv41_selected_attention",
        "dsv41_dense_prefill": "gluon_dsv41_dense_prefill_gfx950",
    },
}


@needs_gfx950
@pytest.mark.parametrize("case", list(_OVERRIDES))
def test_fp8_prefill_workspace_probe_matches_the_kernels_that_run(case: str) -> None:
    """Under each mix of kernel overrides, the workspace dtype the probe picks
    runs through the selected-attention call the backend makes."""
    from contextlib import ExitStack

    from tokenspeed_kernel.selection import kernel_override

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(11)
    layout = prefill_batch_layout([(4000, 64), (100, 37)], 128, 512, 2, device)
    indices = layout["indices"]
    tokens, width = indices.shape
    q = torch.randn((tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g)
    kv8 = _fp8_rows((layout["workspace_rows"], 512), g, device)
    sink = torch.randn(64, dtype=torch.float32, device=device, generator=g)
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    scale = 512**-0.5
    with ExitStack() as stack:
        for mode, kernel in _OVERRIDES[case].items():
            stack.enter_context(kernel_override("attention", mode, kernel))
        e4m3 = dsv41.supports_e4m3_prefill_workspace(64)
        kv = kv8 if e4m3 else kv8.to(torch.bfloat16)
        actual = dsv41.selected_attention(
            q, None, None, None, None, None, None, sink, scale, None, tokens, None,
            kv[:, None, :], indices, lse=None,
        )  # fmt: skip
    exact, _ = _attend(q.float(), kv8, indices, lens, sink, scale)
    live = exact.abs().amax(dim=-1) > 0
    cos = torch.nn.functional.cosine_similarity(actual.float(), exact, dim=-1)
    assert cos[live].min().item() >= 0.995, cos[live].min().item()


@needs_gfx950
def test_fp8_prefill_large_q_rows() -> None:
    """A 32,769-token step at 128 heads: q's last rows lie past 2**31
    elements, so its row offsets must be 64-bit."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(29)
    tokens, heads, width, kv_rows = 32769, 128, 640, 4096
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = _fp8_rows((kv_rows, 512), g, device)
    indices = torch.randint(
        0, kv_rows, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    out = torch.full_like(q, float("nan"))
    dsv41.dense_prefill(
        q, kv8, indices, lens, sink, 512**-0.5, out=out, lse=None, override=None,
        solution=None,
    )  # fmt: skip
    assert not out.isnan().any()
    pick = torch.tensor([0, 1, tokens // 2, tokens - 2, tokens - 1], device=device)
    _check(out[pick], q[pick], kv8, indices[pick], lens[pick], sink, 512**-0.5)


@needs_gfx950
def test_fp8_prefill_runtime_counts_do_not_specialize() -> None:
    """Query count, workspace rows and selected width are runtime arguments."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(43)
    sink = torch.zeros(64, dtype=torch.float32, device=device)

    def call(tokens: int, width: int, kv_rows: int) -> None:
        q = torch.randn(
            (tokens, 64, 512), dtype=torch.bfloat16, device=device, generator=g
        )
        kv8 = _fp8_rows((kv_rows, 512), g, device)
        indices = torch.randint(
            0, kv_rows, (tokens, width), dtype=torch.int32, device=device, generator=g
        )
        lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
        dense_prefill_fp8.launch_gluon_dsv41_dense_prefill_fp8_gfx950(
            q, kv8, indices, lens, sink, 512**-0.5
        )

    call(1, 128, 256)
    with assert_no_triton_compile(
        dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950
    ):
        for tokens, width, kv_rows in ((3, 133, 300), (17, 640, 1000), (64, 512, 4096)):
            call(tokens, width, kv_rows)


@needs_gfx950
def test_fp8_prefill_keyless_rows_are_zero_under_a_masked_sink() -> None:
    """Padded heads carry a -inf sink. A row without a key under one comes out
    zero, not NaN, and a row with keys ignores it."""
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(47)
    tokens, heads, width, kv_rows = 4, 128, 128, 256
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    kv8 = _fp8_rows((kv_rows, 512), g, device)
    indices = torch.randint(
        0, kv_rows, (tokens, width), dtype=torch.int32, device=device, generator=g
    )
    indices[1] = -1
    lens = torch.tensor([width, width, 0, 5], dtype=torch.int32, device=device)
    sink = torch.zeros(heads, dtype=torch.float32, device=device)
    sink[64:] = float("-inf")
    actual = dsv41.dense_prefill(
        q, kv8, indices, lens, sink, 512**-0.5, out=None, lse=None, override=None,
        solution=None,
    )  # fmt: skip
    assert not actual.isnan().any()
    assert torch.count_nonzero(actual[1:3]).item() == 0
    keyed = torch.tensor([0, 3], device=device)
    _check(actual[keyed], q[keyed], kv8, indices[keyed], lens[keyed], sink, 512**-0.5)


@needs_gfx950
def test_fp8_prefill_rejects_a_short_or_mistyped_sink() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_fp8_gfx950 as launch,
    )

    device = torch.device("cuda:0")
    q = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    kv8 = torch.zeros((8, 512), dtype=torch.float8_e4m3fn, device=device)
    indices = torch.zeros((2, 128), dtype=torch.int32, device=device)
    lens = torch.full((2,), 128, dtype=torch.int32, device=device)
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="one value per query head"):
        launch(q, kv8, indices, lens, sink[:63], 1.0)
    with pytest.raises(TypeError, match="FP32 or BF16"):
        launch(q, kv8, indices, lens, sink.half(), 1.0)
    with pytest.raises(ValueError, match="same device"):
        launch(q, kv8, indices, lens, sink.cpu(), 1.0)


@needs_gfx950
@pytest.mark.parametrize("scale", [0.0, -0.5, float("inf"), float("nan")])
def test_fp8_prefill_rejects_a_nonpositive_scale(scale: float) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_fp8_gfx950 as launch,
    )

    device = torch.device("cuda:0")
    q = torch.zeros((2, 64, 512), dtype=torch.bfloat16, device=device)
    kv8 = torch.zeros((8, 512), dtype=torch.float8_e4m3fn, device=device)
    indices = torch.zeros((2, 128), dtype=torch.int32, device=device)
    lens = torch.full((2,), 128, dtype=torch.int32, device=device)
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="softmax_scale must be positive"):
        launch(q, kv8, indices, lens, sink, scale)


@needs_gfx950
def test_fp8_prefill_rejects_an_out_that_aliases_q() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import (
        launch_gluon_dsv41_dense_prefill_fp8_gfx950 as launch,
    )

    device = torch.device("cuda:0")
    # out one token ahead of q in one buffer: a program could overwrite the
    # next token's query before that token's program reads it.
    buf = torch.zeros((3, 64, 512), dtype=torch.bfloat16, device=device)
    q, out = buf[:-1], buf[1:]
    kv8 = torch.zeros((8, 512), dtype=torch.float8_e4m3fn, device=device)
    indices = torch.zeros((2, 128), dtype=torch.int32, device=device)
    lens = torch.full((2,), 128, dtype=torch.int32, device=device)
    sink = torch.zeros(64, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="out must not alias q"):
        launch(q, kv8, indices, lens, sink, 512**-0.5, out=out)


# E4M3 rows past 2 GiB, the reach of 32-bit buffer byte offsets.
_PAST_2GIB_ROWS = (1 << 22) + 4096


@pytest.fixture(scope="module")
def kv8_past_2gib() -> torch.Tensor:
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(41)
    kv8 = torch.empty((_PAST_2GIB_ROWS, 512), dtype=torch.float8_e4m3fn, device=device)
    chunk = 1 << 18
    for start in range(0, _PAST_2GIB_ROWS, chunk):
        part = kv8[start : start + chunk]
        part.copy_(torch.randn(part.shape, device=device, generator=g))
    return kv8


@needs_gfx950
@pytest.mark.parametrize("heads, width, tokens", [(64, 640, 64), (128, 133, 33)])
def test_fp8_prefill_reads_kv_past_2gib(
    kv8_past_2gib: torch.Tensor, heads: int, width: int, tokens: int
) -> None:
    """One call reads rows over a workspace of more than 2**22 512-byte rows.

    Each token selects rows spread over the whole workspace and ends with
    rows from its far end, past what 32-bit buffer offsets address. Holes,
    rows at or past the end, and slots past a shorter length are skipped.
    """
    kv8 = kv8_past_2gib
    rows = kv8.shape[0]
    device = kv8.device
    g = torch.Generator(device=device).manual_seed(43)
    indices = torch.randint(
        0, rows, (tokens, width), dtype=torch.int32, device=device, generator=g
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
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    actual = dsv41.dense_prefill(
        q, kv8, indices, lens, sink, 512**-0.5, out=None, lse=None, override=None,
        solution=None,
    )  # fmt: skip
    _check(actual, q, kv8, indices, lens, sink, 512**-0.5)


@needs_gfx950
def test_fp8_prefill_kv_slice_does_not_recompile(kv8_past_2gib: torch.Tensor) -> None:
    """A short slice of a workspace past 2 GiB reuses the full workspace's
    kernel: serving passes each batch the leading rows of one workspace. Rows
    past the slice but still inside the workspace are out of range for it."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import dense_prefill_fp8

    device = kv8_past_2gib.device
    g = torch.Generator(device=device).manual_seed(53)
    tokens, heads, width, short_rows = 64, 64, 640, 4095
    q = torch.randn(
        (tokens, heads, 512), dtype=torch.bfloat16, device=device, generator=g
    )
    indices = torch.randint(
        0, 2 * short_rows, (tokens, width), dtype=torch.int32, device=device,
        generator=g,
    )  # fmt: skip
    lens = torch.full((tokens,), width, dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device, generator=g)
    dsv41.dense_prefill(
        q, kv8_past_2gib, indices, lens, sink, 512**-0.5, out=None, lse=None,
        override=None, solution=None,
    )  # fmt: skip
    short = kv8_past_2gib[:short_rows]
    with assert_no_triton_compile(
        dense_prefill_fp8.gluon_dsv41_dense_prefill_fp8_gfx950
    ):
        actual = dsv41.dense_prefill(
            q, short, indices, lens, sink, 512**-0.5, out=None, lse=None,
            override=None, solution=None,
        )  # fmt: skip
    _check(actual, q, short, indices, lens, sink, 512**-0.5)
