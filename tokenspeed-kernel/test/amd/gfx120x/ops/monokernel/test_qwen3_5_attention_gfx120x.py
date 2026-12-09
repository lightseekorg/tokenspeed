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
"""The Qwen3.5 full-attention layer monokernel against the regular decode path."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_rdna4

if not is_rdna4():
    pytest.skip("AMD RDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.activation.triton import silu_and_mul  # noqa: E402
from tokenspeed_kernel.ops.attention.mha.triton import (  # noqa: E402
    triton_mha_decode_with_kvcache,
)
from tokenspeed_kernel.ops.layernorm import gemma_rmsnorm  # noqa: E402
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx120x.gemm import (  # noqa: E402
    launch_gluon_mm_mxfp4_decode_gfx120x,
)
from tokenspeed_kernel_amd.ops.gfx120x.monokernel.qwen3_5 import layer  # noqa: E402

H, I, EPS, PAGE, ROT = 5120, 17408, 1e-6, 16, 64


def _mxfp4(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda"),
        torch.randint(118, 124, (n, k // 32), dtype=torch.uint8, device="cuda"),
    )


def _linear(x: torch.Tensor, w: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    a, s = mxfp4_quantize(x)
    return launch_gluon_mm_mxfp4_decode_gfx120x(x, w[0], w[1])


def _norm_rope(x, w, cos, sin):
    """The prologue's FP32 Gemma norm and NeoX RoPE, rounded once."""
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w.float())
    x1, x2, rest = x[..., :32], x[..., 32:ROT], x[..., ROT:]
    rotated = (x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest)
    return torch.cat(rotated, -1).to(torch.bfloat16)


def _check_attention_layer(lengths: list[int], page_base: int = 0) -> None:
    """One launch against the regular path's ops, on cache pages from
    ``page_base`` on."""
    torch.manual_seed(sum(lengths))
    rows = len(lengths)
    w_in, w_post = (
        (torch.randn(H, device="cuda") * 0.1).to(torch.bfloat16) for _ in range(2)
    )
    qkv_proj, o_proj, gate_up, down = (
        _mxfp4(14336, H),
        _mxfp4(H, 6144),
        _mxfp4(2 * I, H),
        _mxfp4(H, I),
    )
    q_w, k_w = (
        (torch.randn(256, device="cuda") * 0.1).to(torch.bfloat16) for _ in "qk"
    )
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, device="cuda") / ROT))
    freqs = torch.arange(8192, device="cuda")[:, None] * inv_freq[None, :]
    cos_sin = torch.cat((freqs.cos(), freqs.sin()), -1)
    # Each request owns its pages of one shared pool, in shuffled order.
    counts = [-(-n // PAGE) for n in lengths]
    order = (torch.randperm(sum(counts) + 3, device="cuda") + 1 + page_base).to(
        torch.int32
    )
    page_table = torch.zeros((rows, max(counts) + 2), dtype=torch.int32, device="cuda")
    starts = [sum(counts[:r]) for r in range(rows)]
    for r, c in enumerate(counts):
        page_table[r, :c] = order[starts[r] : starts[r] + c]
    shape = (page_base + sum(counts) + 5, PAGE, 4, 256)
    k_cache, v_cache = (
        torch.empty(shape, dtype=torch.bfloat16, device="cuda") for _ in "kv"
    )
    for cache in (k_cache, v_cache):
        cache[page_base:] = torch.randn((sum(counts) + 5, *shape[1:]), device="cuda")
    positions = torch.tensor([n - 1 for n in lengths], device="cuda")
    slots = torch.tensor(
        [
            int(page_table[r, (n - 1) // PAGE]) * PAGE + (n - 1) % PAGE
            for r, n in enumerate(lengths)
        ],
        device="cuda",
    )
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    x = (torch.randn((rows, H), device="cuda") * 2).to(torch.bfloat16)
    residual = (torch.randn((rows, H), device="cuda") * 4).to(torch.bfloat16)

    out, residual_out = torch.empty_like(x), torch.empty_like(x)
    buffer = torch.zeros(layer.WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
    weights = {
        "gemvs": tuple(
            (w[0].view(torch.int32), w[1]) for w in (qkv_proj, o_proj, gate_up, down)
        ),
        "norms": (w_in, w_post),
        "q_norm": q_w,
        "k_norm": k_w,
        "cos_sin": cos_sin,
    }
    layer.launch_gluon_qwen3_5_attention_layer_gfx120x(
        weights,
        x,
        residual,
        out,
        residual_out,
        scratch=torch.zeros(layer.scratch_pairs(), dtype=torch.int64, device="cuda"),
        step=torch.ones(2, dtype=torch.int32, device="cuda"),
        layer=3,
        buffer=buffer,
        next_proj=qkv_proj[0].view(torch.int32),
        positions=positions,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        seq_lens=seq_lens,
        cache_loc=slots,
        eps=EPS,
    )

    h, res = gemma_rmsnorm(x.clone(), w_in, EPS, residual.clone())
    qkv = _linear(h, qkv_proj)
    q_gate = qkv[:, :12288].view(rows, 24, 2, 256)
    cos, sin = cos_sin[positions, :32][:, None], cos_sin[positions, 32:][:, None]
    q = _norm_rope(q_gate[:, :, 0], q_w, cos, sin)
    k = _norm_rope(qkv[:, 12288:13312].view(rows, 4, 256), k_w, cos, sin)
    # The launch's cache, then the regular path's: the same but the token.
    k_got, v_got = k_cache[page_base:].clone(), v_cache[page_base:].clone()
    k_cache.view(-1, 4, 256)[slots] = k
    v_cache.view(-1, 4, 256)[slots] = qkv[:, 13312:].view(rows, 4, 256)
    o = triton_mha_decode_with_kvcache(
        q,
        k_cache,
        v_cache,
        page_table,
        seq_lens,
        max_seqlen_k=max(lengths),
        softmax_scale=256**-0.5,
    ).view(rows, 6144)
    y = (o.float() * torch.sigmoid(q_gate[:, :, 1].reshape(rows, -1).float())).to(
        torch.bfloat16
    )
    attn_out = _linear(y, o_proj)
    # From the monokernel's attention output on, the paths compute alike.
    attn_row = layer.workspace(buffer)["attn_row"][:rows]
    h, res = gemma_rmsnorm(attn_row.clone(), w_post, EPS, res)
    mlp = silu_and_mul(
        _linear(h, gate_up), torch.empty((rows, I), dtype=torch.bfloat16, device="cuda")
    )
    expected = _linear(mlp, down)

    # The norm sums in another order: the key agrees to one rounding.
    torch.testing.assert_close(k_got, k_cache[page_base:], rtol=8e-3, atol=1e-5)
    torch.testing.assert_close(v_got, v_cache[page_base:], rtol=0, atol=0)
    # Splits merge in another order, so MXFP4 groups may round differently.
    for got, want in zip(attn_row, attn_out):
        torch.testing.assert_close(
            got, want, rtol=2e-2, atol=6e-2 * want.abs().max().item()
        )
    torch.testing.assert_close(residual_out, res, rtol=0, atol=0)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("lengths", [[1], [37], [1000], [4100], [37, 1000], [4100, 5]])
def test_attention_layer_matches_regular_path(lengths: list[int]) -> None:
    _check_attention_layer(lengths)


@pytest.mark.parametrize("lengths", [[1000], [4100, 37]])
def test_attention_layer_reaches_pages_past_2_31_cache_elements(lengths) -> None:
    """Pages and slots at the far end of a large cache: every page of the
    launch starts past 2^31 elements, so a page or slot offset computed in
    int32 reads and writes the wrong place. Only the far end is filled."""
    _check_attention_layer(lengths, page_base=(1 << 31) // (PAGE * 4 * 256) + 1)


def test_attention_layer_lengths_do_not_recompile() -> None:
    _check_attention_layer([37])
    with assert_no_triton_compile(layer.gluon_qwen3_5_attention_layer_gfx120x):
        for length in (1000, 4100):
            _check_attention_layer([length])
