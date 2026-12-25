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

"""GLM DSA's absorbing prologue (decode rounds and prefill chunks) against
the absorption and prologue it replaces, on GLM-5.3's attention-TP8
geometry."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("the absorbing decode prologue needs a GPU", allow_module_level=True)

from tokenspeed_kernel.ops.attention.prologue.types import (  # noqa: E402
    LatentKVCache,
)
from tokenspeed_kernel.platform import current_platform  # noqa: E402

if not current_platform().is_cdna4:
    pytest.skip("the absorbing decode prologue is gfx950's", allow_module_level=True)

from tokenspeed.runtime.layers.attention.backends.base import (  # noqa: E402
    SparseTopKShare,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention  # noqa: E402
from tokenspeed.runtime.layers.rotary_embedding import get_rope  # noqa: E402
from tokenspeed.runtime.models import glm5  # noqa: E402

_HEADS = 8
_NOPE = 192
_ROPE = 64
_RANK = 512
_SLOTS = 4096


def _attention(
    *, absorption_kernel_plan, rotary: bool = True
) -> glm5.GlmMoeDsaAttention:
    """GLM-5.3's attention at TP8 with only what the prologue reads; GLM-5.3
    itself is NoPE (``rotary=False``)."""
    attention = object.__new__(glm5.GlmMoeDsaAttention)
    torch.nn.Module.__init__(attention)
    # GLM keeps its RoPE (no skip_rope), or has none as a NoPE layer: the
    # layer and its core share one.
    attention.rotary_emb = (
        get_rope(
            _ROPE, rotary_dim=_ROPE, max_position=4096, base=10000, is_neox_style=False
        ).cuda()
        if rotary
        else None
    )
    attention.attn_mqa = PagedAttention(
        _HEADS,
        _RANK + _ROPE,
        (_NOPE + _ROPE) ** -0.5,
        num_kv_heads=1,
        layer_id=0,
        v_head_dim=_RANK,
        rotary_emb=attention.rotary_emb,
        qk_norm=None,
    )
    attention.num_local_heads = _HEADS
    attention.qk_nope_head_dim = _NOPE
    attention.qk_rope_head_dim = _ROPE
    attention.qk_head_dim = _NOPE + _ROPE
    attention.kv_lora_rank = _RANK
    attention.has_head_tp = False
    attention.absorption_kernel_plan = absorption_kernel_plan
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn((_HEADS, _RANK, _NOPE), device="cuda", generator=generator)
    # The K-major absorbed layout GLM-5.3 keeps on gfx950.
    attention.w_kc = (weight * 0.05).to(torch.bfloat16).transpose(1, 2)
    return attention


def _ctx(kv_cache: torch.Tensor) -> SimpleNamespace:
    """A decode round of this rank's own rows over an unplaced cache."""
    return SimpleNamespace(
        attn_backend=SimpleNamespace(
            cache_placement=lambda layer: None, sparse_topk=SparseTopKShare()
        ),
        token_to_kv_pool=SimpleNamespace(
            kv_write_target=lambda layer_id, slots, owned: LatentKVCache(
                kv_cache, False, slots, owned
            )
        ),
        query_shard=None,
    )


def _rows(tokens: int):
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    q = torch.randn(
        (tokens, _HEADS * (_NOPE + _ROPE)), device="cuda", generator=generator
    ).to(torch.bfloat16)
    latent = torch.randn(
        (tokens, _RANK + _ROPE), device="cuda", generator=generator
    ).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (tokens,), device="cuda", generator=generator)
    slots = torch.randperm(_SLOTS, device="cuda", generator=generator)[:tokens]
    return q, latent, positions, slots


# 2050 rows: a prefill chunk, absorbed by the per-head GEMM (which also
# writes a NoPE chunk's RoPE channels and latent rows).
@pytest.mark.parametrize("rotary", (True, False))
@pytest.mark.parametrize("tokens", (1, 4, 32, 2050))
@pytest.mark.parametrize("dtype", (torch.float8_e4m3fn, torch.bfloat16))
def test_absorbing_prologue_matches_absorption_then_prologue(
    tokens: int, dtype: torch.dtype, rotary: bool
) -> None:
    attention = _attention(absorption_kernel_plan=None, rotary=rotary)
    q, latent, positions, slots = _rows(tokens)
    fused_cache = torch.zeros((_SLOTS, 1, _RANK + _ROPE), device="cuda", dtype=dtype)
    separate_cache = torch.zeros_like(fused_cache)

    query = attention._absorbing_prologue(
        q, latent, positions, _ctx(fused_cache), slots
    )
    expected = attention.forward_absorb_qkv_proj(
        q, latent, positions, _ctx(separate_cache), slots
    )

    assert query is not None and query.dtype == expected.dtype == dtype
    # The latent rows and the rotated query part are the prologue's bytes.
    assert torch.equal(fused_cache.view(torch.uint8), separate_cache.view(torch.uint8))
    assert torch.equal(
        query[..., _RANK:].view(torch.uint8), expected[..., _RANK:].view(torch.uint8)
    )
    # The absorbed part is within a BF16 step of the separate GEMM's.
    torch.testing.assert_close(
        query[..., :_RANK].float(),
        expected[..., :_RANK].float(),
        rtol=2**-7 if dtype == torch.bfloat16 else 2**-3,
        atol=2**-10,
    )


def test_bitwise_numerics_keep_the_separate_launches() -> None:
    attention = _attention(absorption_kernel_plan=object())
    q, latent, positions, slots = _rows(4)
    cache = torch.zeros(
        (_SLOTS, 1, _RANK + _ROPE), device="cuda", dtype=torch.float8_e4m3fn
    )
    assert (
        attention._absorbing_prologue(q, latent, positions, _ctx(cache), slots) is None
    )
    # Nothing was written.
    assert not cache.view(torch.uint8).any()


def test_glm_projects_decode_values_with_its_absorbed_w_vc() -> None:
    attention = _attention(absorption_kernel_plan=None)
    attention.w_vc = torch.zeros((_HEADS, 256, _RANK), dtype=torch.bfloat16).transpose(
        1, 2
    )
    assert attention.owned_decode_value_weight() is attention.w_vc


@pytest.mark.parametrize(
    "value_dim, cache_dtype, merged",
    [
        (256, torch.bfloat16, True),
        (128, torch.bfloat16, False),
        (256, torch.float8_e4m3fn, False),
    ],
)
def test_only_values_the_tail_does_not_take_merge_first(
    value_dim, cache_dtype, merged
) -> None:
    """GLM projects with its absorbed ``w_vc`` too, but the KVP value tail takes
    128-wide values only: 256-wide ones need the partials merge. Over an FP8
    cache the attention core writes the records, so there is none."""
    from tokenspeed.runtime.layers.attention.dcp.comm import partials_merge_shape

    attention = _attention(absorption_kernel_plan=None)
    attention.w_vc = torch.zeros((_HEADS, _RANK, value_dim), dtype=torch.bfloat16)
    expected = (_HEADS, _RANK) if merged else None
    assert partials_merge_shape([attention, attention], cache_dtype) == expected


def test_prefill_value_projection_writes_o_proj_fp8_rows() -> None:
    """A prefill chunk's value projection with ``output_fp8`` writes o_proj's
    E4M3 rows: the BF16 projection quantized per 128 columns (the form
    o_proj's own quantization of a prefill chunk takes), and leaves the BF16
    output alone."""
    from tokenspeed_kernel.ops.attention.mla import mla_project_value
    from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into

    from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows

    attention = _attention(absorption_kernel_plan=None)
    generator = torch.Generator(device="cuda").manual_seed(1)
    value = torch.randn((_HEADS, 256, _RANK), device="cuda", generator=generator)
    # The K-major absorbed layout GLM-5.3 keeps on gfx950.
    attention.w_vc = (value * 0.05).to(torch.bfloat16).transpose(1, 2)
    rows = 1000
    attended = torch.randn(
        (rows, _HEADS * _RANK), device="cuda", generator=generator
    ).to(torch.bfloat16)
    output = torch.full((rows, _HEADS * 256), 7.0, device="cuda", dtype=torch.bfloat16)
    output_fp8 = GroupFp8Rows.empty(rows, _HEADS * 256, output.device)
    cache = torch.zeros(
        (_SLOTS, 1, _RANK + _ROPE), device="cuda", dtype=torch.float8_e4m3fn
    )

    returned = attention.project_attended_heads(
        attended, _ctx(cache), output, gate=None, output_fp8=output_fp8
    )

    assert returned is output and bool((output == 7).all())
    expected = GroupFp8Rows.empty(rows, _HEADS * 256, output.device)
    fp8_group_quantize_into(
        mla_project_value(
            attended.view(rows, _HEADS, _RANK), attention.w_vc, gate=None
        ),
        expected.codes,
        expected.scales,
    )
    # One K-order BF16 step at most between the fused GEMM and the library's.
    torch.testing.assert_close(output_fp8.scales, expected.scales, rtol=2**-7, atol=0)
    torch.testing.assert_close(
        output_fp8.codes.float(), expected.codes.float(), rtol=2**-3, atol=2**-9
    )
