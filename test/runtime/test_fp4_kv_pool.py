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

"""FP4 KV pool: quantize -> store -> byte parity and roundtrip error.

Covers the packed payloads and the K/V scale layouts, the size accounting, the
prologue write path (plain and with norm + RoPE, whose head width must stay
logical over the packed cache), and the rejection of scale planes outside
the layout.
"""

from __future__ import annotations

from test.runtime.cache_pool_test_utils import make_arena, plan_fields

import pytest
import torch

from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPoolFP4
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    FLAT_KV_PLANE,
    CacheFieldSpec,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"
)

HEADS = 2
HEAD_DIM = 256
SF_DIM = HEAD_DIM // 16
LAYERS = 2
PAGE = 256


def _make_pool(
    *,
    inline_scales: bool,
    scale_shape: tuple[int, ...] = (PAGE, HEADS, SF_DIM),
    enable_memory_saver: bool = False,
) -> MHATokenToKVPoolFP4:
    head_bytes = HEAD_DIM // 2 + (SF_DIM if inline_scales else 0)
    payload_shape = (PAGE, HEADS, head_bytes)
    field_shapes = (("k", payload_shape), ("v", payload_shape))
    if not inline_scales:
        field_shapes += (("k_scale", scale_shape), ("v_scale_interleaved", scale_shape))
    fields = tuple(
        CacheFieldSpec(
            f"layer.{layer_id}.{name}",
            FLAT_KV_PLANE if inline_scales else f"unit.{layer_id}.{name}",
            shape,
            "uint8",
            exact_page_stride=not inline_scales,
            page_stride_alignment_bytes=(
                PAGE * HEADS * head_bytes if inline_scales else 1
            ),
        )
        for layer_id in range(LAYERS)
        for name, shape in field_shapes
    )
    plan = plan_fields(
        {"full_attention": fields},
        prefix_granularity=PAGE,
        num_lcm_blocks=4,
        cache_blocks_per_lcm_block={"full_attention": 1},
        alignment=1,
        max_padding_fraction=1.0,
    )
    return MHATokenToKVPoolFP4(
        make_arena(plan, enable_memory_saver=enable_memory_saver),
        dtype=torch.float4_e2m1fn_x2,
        head_num=HEADS,
        head_dim=HEAD_DIM,
        layer_num=LAYERS,
        rank=0,
    )


def test_store_and_roundtrip():
    from tokenspeed_kernel.numerics.torch.kvcache import (
        torch_dequantize_fp4_kv,
        torch_interleave_fp4_value_scales,
        torch_quantize_fp4_kv,
    )

    torch.manual_seed(0)
    pool = _make_pool(inline_scales=False)
    layer = PagedAttention(
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
        num_kv_heads=HEADS,
        layer_id=1,
        rotary_emb=None,
        qk_norm=None,
    )

    T = 96
    k = torch.randn(T, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k) * 0.5
    k_payload, k_sf = torch_quantize_fp4_kv(k)
    v_payload, v_sf = torch_quantize_fp4_kv(v)
    loc = torch.randperm(pool.arena.size - 1, device="cuda")[:T].to(torch.int64) + 1

    pool.set_kv_buffer(layer, loc, k, v)

    # Payloads and scales land at loc, byte for byte.
    assert torch.equal(pool.k_buffer[1][loc], k_payload)
    assert torch.equal(pool.v_buffer[1][loc], v_payload)
    k_scale, v_scale = pool.get_kv_scale_buffer(1)
    assert torch.equal(k_scale[loc], k_sf)
    expected_v_scales = torch.zeros_like(v_scale)
    expected_v_scales[loc] = v_sf
    assert torch.equal(v_scale, torch_interleave_fp4_value_scales(expected_v_scales))
    # The reader's views are the uint8 rows themselves.
    assert pool.get_key_buffer(1).dtype == torch.uint8
    assert pool.get_key_buffer(1).shape[-1] == HEAD_DIM // 2

    # Roundtrip: dequantized K matches the original within E2M1 block error.
    k_rt = torch_dequantize_fp4_kv(pool.k_buffer[1][loc], k_scale[loc])
    rel = (k_rt.float() - k.float()).abs().max() / k.float().abs().max()
    assert rel < 0.16, f"roundtrip rel err {rel:.4f}"


@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_size_accounting_includes_scales(inline_scales):
    pool = _make_pool(inline_scales=inline_scales)
    k_size, v_size = pool.get_kv_size_bytes()
    slots = pool.arena.size + pool.arena.prefix_granularity
    expect_data = slots * HEADS * (HEAD_DIM // 2) * LAYERS
    expect_sf = slots * HEADS * SF_DIM * LAYERS
    assert k_size == expect_data + expect_sf
    assert v_size == expect_data + expect_sf


def test_the_prologue_writes_through_the_pool_write_target():
    from tokenspeed_kernel.numerics.torch.kvcache import torch_quantize_fp4_kv
    from tokenspeed_kernel.ops.attention.prologue import gqa_prologue
    from tokenspeed_kernel.ops.kvcache.triton import quantize_store_kv_fp4

    torch.manual_seed(1)
    tokens = 37
    q, k, v = (
        torch.randn(tokens, n * HEADS * HEAD_DIM, device="cuda").bfloat16()
        for n in (2, 1, 1)
    )
    prologue_pool = _make_pool(inline_scales=False)
    reference_pool = _make_pool(inline_scales=False)
    loc = torch.randperm(reference_pool.arena.size - 1, device="cuda")[:tokens] + 1
    quantize_store_kv_fp4(
        k.view(tokens, HEADS, HEAD_DIM),
        v.view(tokens, HEADS, HEAD_DIM),
        reference_pool.k_buffer[1],
        reference_pool.v_buffer[1],
        reference_pool.k_scale_buffer[1],
        reference_pool.v_scale_buffer[1],
        loc,
    )
    gqa_prologue(
        q,
        k,
        v,
        norm=None,
        rotary=None,
        cache=prologue_pool.kv_write_target(1, loc, None),
        query_dtype=q.dtype,
        return_kv=False,
        solution=None,
        override=None,
    )
    for name in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        assert torch.equal(
            getattr(prologue_pool, name)[1], getattr(reference_pool, name)[1]
        )
    # The written rows equal the independent reference too.
    k_payload, k_sf = torch_quantize_fp4_kv(k.view(tokens, HEADS, HEAD_DIM))
    assert torch.equal(prologue_pool.k_buffer[1][loc], k_payload)
    assert torch.equal(prologue_pool.k_scale_buffer[1][loc], k_sf)


@pytest.mark.parametrize("inline_scales", [False, True], ids=["separate", "inline"])
def test_prologue_norm_and_rope_keep_the_logical_head_dim(inline_scales):
    """The composite rounds between steps; the FP4 store quantizes the rotated
    rows of the full logical head, not the packed byte width."""
    from tokenspeed_kernel.ops.attention.prologue import (
        HeadNorm,
        RopeStyle,
        Rotary,
        gqa_prologue,
    )
    from tokenspeed_kernel.ops.embedding import apply_rope
    from tokenspeed_kernel.ops.kvcache.triton import quantize_store_kv_fp4
    from tokenspeed_kernel.ops.layernorm import qk_rmsnorm

    torch.manual_seed(2)
    tokens = 19
    q = torch.randn(tokens, 2 * HEADS * HEAD_DIM, device="cuda").bfloat16()
    k = torch.randn(tokens, HEADS * HEAD_DIM, device="cuda").bfloat16()
    v = torch.randn_like(k)
    positions = torch.arange(tokens, device="cuda")
    cos_sin = torch.randn(64, HEAD_DIM, device="cuda", dtype=torch.float32)
    weight = torch.randn(HEAD_DIM, device="cuda").bfloat16()
    norm = HeadNorm(
        q_weight=weight,
        k_weight=weight,
        weight_offset=1.0,
        eps=1e-6,
        round_before_rope=False,
        batch_invariant=False,
    )
    rotary = Rotary(
        cos_sin_cache=cos_sin, positions=positions, style=RopeStyle.NEOX, mrope=None
    )

    pool = _make_pool(inline_scales=inline_scales)
    reference_pool = _make_pool(inline_scales=inline_scales)
    stride = pool.atom_pages_per_block(
        "full_attention", PAGE, write_slot_dtype=torch.int64
    )
    loc = torch.randperm(PAGE, device="cuda")[:tokens] + stride * PAGE
    gqa_prologue(
        q,
        k,
        v,
        norm=norm,
        rotary=rotary,
        cache=pool.kv_write_target(1, loc, None),
        query_dtype=q.dtype,
        return_kv=False,
        solution=None,
        override=None,
    )
    # The composite's step chain: norm, rope, then the quantize-store.
    qn, kn = qk_rmsnorm(q.flatten(1), k, weight, weight, 1e-6, weight_offset=1.0)
    _, kr = apply_rope(positions, qn, kn, HEAD_DIM, cos_sin, is_neox=True)
    quantize_store_kv_fp4(
        kr.view(tokens, HEADS, HEAD_DIM),
        v.view(tokens, HEADS, HEAD_DIM),
        reference_pool.k_buffer[1],
        reference_pool.v_buffer[1],
        *reference_pool.get_kv_scale_buffer(1),
        loc,
    )
    assert torch.equal(pool.k_buffer[1], reference_pool.k_buffer[1])
    assert torch.equal(pool.v_buffer[1], reference_pool.v_buffer[1])
    if not inline_scales:
        for scales, expected in zip(
            pool.get_kv_scale_buffer(1),
            reference_pool.get_kv_scale_buffer(1),
            strict=True,
        ):
            assert torch.equal(scales, expected)


def test_fp4_cell_size_includes_scales():
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    spec = MHAConfig(
        backend_name="qsa",
        num_attention_heads=16,
        num_kv_heads=HEADS,
        head_dim=HEAD_DIM,
        attn_tp_size=1,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.float4_e2m1fn_x2,
        kv_cache_quant_method="none",
        context_len=4096,
        max_bs=8,
        max_resident_requests=8,
        components=(spec,),
    )
    # K/V payloads: heads * dim bytes; scales: heads * dim / 8 bytes.
    assert config.cache_cell_size() == HEADS * HEAD_DIM + HEADS * HEAD_DIM // 8


def test_rejects_scale_planes_with_invalid_shape():
    with pytest.raises(ValueError, match="inline or dense separate scale planes"):
        _make_pool(inline_scales=False, scale_shape=(PAGE, HEADS * SF_DIM))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
