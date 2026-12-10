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

"""``--kv-cache-dtype mxfp4`` on Kimi-K3.1: what the config admits, the
400-byte latent rows the cache recipe sizes, and the pool's MXFP4 writes and
reads."""

from __future__ import annotations

import dataclasses
import os
import sys

import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))

from test.runtime.cache_pool_test_utils import make_arena
from test.runtime.conftest import kimi_layout, kimi_recipe

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.configs.kimi_k3_config import KimiLinearConfig
from tokenspeed.runtime.configs.model_config import AttentionArch
from tokenspeed.runtime.layers.attention.configs.base import resolve_dtype
from tokenspeed.runtime.layers.attention.configs.dsa import dsa_kernel_page_size
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_kda import (
    HybridKDADSATokenToKVPool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
    _mla_layer_fields,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
)
from tokenspeed.runtime.layers.attention.registry import _validate_mxfp4_kv_backend

# 256 E2M1 code bytes + 16 UE8M0 exponents + 64 BF16 RoPE values.
_ROW_BYTES = 400


def _mxfp4_recipe(**kwargs):
    return kimi_recipe(
        dsa_index_k_format="fp8_scaled",
        kv_cache_dtype=torch.uint8,
        kv_cache_mxfp4=True,
        **kwargs,
    )


def test_the_dtype_string_names_no_torch_dtype():
    with pytest.raises(ValueError, match="DSA MLA"):
        resolve_dtype("mxfp4")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"kv_cache_dtype": torch.bfloat16}, "uint8"),
        ({"kv_cache_quant_method": "per_token_head"}, "carries its own scales"),
        ({"kvp_size": 2}, "kv-parallel-size"),
    ],
)
def test_attn_config_refuses_what_the_mxfp4_rows_cannot_serve(change, message):
    config = _mxfp4_recipe().attn_config
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(config, **change)


def test_the_kimi_cache_reads_a_uint8_latent_only_as_mxfp4():
    # The config admits uint8 without MXFP4 (DeepSeek V4.1's packed rows);
    # the Kimi MLA pool would read such rows as MXFP4, so its recipe refuses.
    with pytest.raises(ValueError, match="MXFP4 latent format and only that"):
        kimi_layout(
            kimi_recipe(
                dsa_index_k_format="fp8_scaled",
                kv_cache_dtype=torch.uint8,
                kv_cache_mxfp4=False,
            )
        )


def test_attn_config_refuses_mxfp4_without_the_dsa_leaf():
    config = _mxfp4_recipe().attn_config
    dsa, *others = config.components
    plain_mla = MLAConfig(
        **{
            field.name: getattr(dsa, field.name)
            for field in dataclasses.fields(MLAConfig)
        }
    )
    with pytest.raises(ValueError, match="DSA sparse MLA"):
        dataclasses.replace(config, components=(plain_mla, *others))
    with pytest.raises(ValueError, match="DSA sparse MLA"):
        dataclasses.replace(
            config,
            components=(dataclasses.replace(dsa, backend_name="mla"), *others),
        )


@pytest.mark.parametrize("leaf", [None, "dsa"])
def test_the_registry_admits_the_dsa_leaf_behind_the_hybrid_backend(leaf):
    _validate_mxfp4_kv_backend(leaf, AttentionArch.DSA)


@pytest.mark.parametrize("leaf, arch", [("mla", "DSA"), (None, "MLA")])
def test_the_registry_refuses_other_full_attention_leaves(leaf, arch):
    with pytest.raises(ValueError, match="full-attention layers resolve to"):
        _validate_mxfp4_kv_backend(leaf, AttentionArch[arch])


def test_the_kimi_cache_sizes_400_byte_latent_rows():
    recipe = _mxfp4_recipe()
    fp8_recipe = kimi_recipe(dsa_index_k_format="fp8_scaled")
    _, layout = kimi_layout(recipe)
    _, fp8_layout = kimi_layout(fp8_recipe)
    latents = [
        field
        for field in layout.bind(1).fields
        if field.field_id.endswith(".latent_kv")
    ]
    fp8_latents = [
        field
        for field in fp8_layout.bind(1).fields
        if field.field_id.endswith(".latent_kv")
    ]
    assert len(latents) == len(fp8_latents) == 24
    for field, fp8_field in zip(latents, fp8_latents, strict=True):
        assert field.dtype == "uint8"
        assert field.shape == (recipe.prefix_granularity, 1, _ROW_BYTES)
        assert fp8_field.shape == (recipe.prefix_granularity, 1, 576)

    # An LCM block packs more full-attention blocks once the latent page
    # shrinks by 176 of 576 bytes a token, so each cached token costs less.
    def bytes_per_full_attention_token(layout):
        blocks = dict(layout.group_packing)[FULL_ATTENTION]
        return layout.lcm_block_bytes / (blocks * layout.prefix_granularity)

    assert bytes_per_full_attention_token(layout) < 0.8 * (
        bytes_per_full_attention_token(fp8_layout)
    )


def test_the_ordinary_mla_recipe_refuses_mxfp4_rows():
    config = _mxfp4_recipe().attn_config
    with pytest.raises(ValueError, match="Kimi-K3.1 cache recipe only"):
        _mla_layer_fields(config, 64, 0, 0)


_requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)


def _mxfp4_pool():
    """A Kimi-K3.1 hybrid pool over MXFP4 latent rows, and its DSA layer id."""
    text_config = KimiLinearConfig()
    recipe = _mxfp4_recipe()
    _, layout = kimi_layout(recipe)
    arena = make_arena(layout.bind(2))
    pool = HybridKDADSATokenToKVPool(
        arena=arena,
        model_dtype=torch.bfloat16,
        dtype=torch.uint8,
        quant_method=None,
        kv_lora_rank=text_config.kv_lora_rank,
        qk_rope_head_dim=text_config.qk_rope_head_dim,
        layer_num=text_config.num_hidden_layers,
        rank=0,
        layer_types=recipe.layer_types,
        index_head_dim=128,
        index_k_format="fp8_scaled",
        index_k_page_size=dsa_kernel_page_size(recipe.attn_config),
    )
    return text_config, pool, recipe.target_group_ids.index(FULL_ATTENTION)


@_requires_gpu
def test_the_pool_writes_mxfp4_rows_and_reads_them_back_decoded():
    from tokenspeed_kernel.ops.attention.prologue import KVCacheFormat
    from tokenspeed_kernel.ops.kvcache.mla_mxfp4 import (
        dequant_gather_mla_latent_mxfp4,
        quantize_store_mla_latent_mxfp4,
    )

    text_config, pool, layer_id = _mxfp4_pool()
    rank, rope = text_config.kv_lora_rank, text_config.qk_rope_head_dim
    layer = type("Layer", (), {"layer_id": layer_id})()
    tokens = 50
    g = torch.Generator(device="cuda").manual_seed(0)
    latent = torch.randn(
        tokens, rank + rope, device="cuda", generator=g, dtype=torch.bfloat16
    )
    capacity = pool.get_key_buffer(layer_id)[..., 0].numel()
    loc = torch.randperm(capacity, device="cuda", generator=g)[:tokens]

    pool.set_mla_kv_buffer(
        layer, loc, latent[:, :rank], latent[:, rank:], write_mask=None
    )
    nope, pe = pool.get_mla_kv_buffer(layer, loc)

    standalone = torch.zeros(tokens, 1, _ROW_BYTES, dtype=torch.uint8, device="cuda")
    rows = torch.arange(tokens, device="cuda")
    quantize_store_mla_latent_mxfp4(
        latent[:, :rank],
        latent[:, rank:],
        standalone,
        rows,
        write_mask=None,
        sanitize=pool.latent_write_sanitizes,
    )
    expected = torch.empty(tokens, rank + rope, dtype=torch.bfloat16, device="cuda")
    dequant_gather_mla_latent_mxfp4(standalone, rows, expected, kv_lora_rank=rank)
    assert nope.dtype is torch.bfloat16 and nope.shape == (tokens, 1, rank)
    assert torch.equal(nope[:, 0], expected[:, :rank])
    assert torch.equal(pe[:, 0], latent[:, rank:])
    target = pool.kv_write_target(layer_id, loc, None)
    assert target.format is KVCacheFormat.MXFP4


@_requires_gpu
@pytest.mark.parametrize("mode", ["decode", "extend"])
def test_a_decode_prologue_hands_the_dsa_decode_its_packed_query(mode):
    """Over MXFP4 rows a decode's prologue returns the packed MXFP8 query the
    DSA decode reads, stored by the same launch as the rows; an extend keeps
    the BF16 query its prefill reads."""
    from types import SimpleNamespace

    from tokenspeed_kernel.ops.kvcache.mla_mxfp4 import (
        mla_mxfp8_query_bytes,
        quantize_store_mla_latent_mxfp4,
    )

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    text_config, pool, layer_id = _mxfp4_pool()
    rank, rope = text_config.kv_lora_rank, text_config.qk_rope_head_dim
    heads, tokens = 12, 5
    layer = PagedAttention(
        heads,
        rank + rope,
        1.0,
        num_kv_heads=1,
        layer_id=layer_id,
        v_head_dim=rank,
        rotary_emb=None,
        qk_norm=None,
    )
    backend = SimpleNamespace(
        cache_placement=lambda layer: None,
        sparse_topk=SparseTopKShare(),
        reads_mxfp8_decode_query=lambda layer: DSABackend.reads_mxfp8_decode_query(
            SimpleNamespace(kv_cache_mxfp4=True), layer
        ),
    )
    forward_mode = ForwardMode.DECODE if mode == "decode" else ForwardMode.EXTEND
    ctx = SimpleNamespace(
        token_to_kv_pool=pool, attn_backend=backend, forward_mode=forward_mode
    )
    g = torch.Generator(device="cuda").manual_seed(0)
    query = torch.randn(
        tokens, heads, rank + rope, device="cuda", generator=g, dtype=torch.bfloat16
    )
    latent = torch.randn(
        tokens, rank + rope, device="cuda", generator=g, dtype=torch.bfloat16
    )
    capacity = pool.get_key_buffer(layer_id)[..., 0].numel()
    loc = torch.randperm(capacity, device="cuda", generator=g)[:tokens]

    out = layer.latent_prologue(
        query.clone(),
        query[..., rank:].clone(),
        latent,
        torch.arange(tokens, device="cuda"),
        ctx,
        slots=loc,
        expanded=None,
        key_rows=None,
    )

    if mode == "extend":
        assert out.query.dtype is torch.bfloat16
        return
    expected = torch.empty(
        tokens,
        heads,
        mla_mxfp8_query_bytes(rank, rope),
        device="cuda",
        dtype=torch.uint8,
    )
    quantize_store_mla_latent_mxfp4(
        latent[:, :rank],
        latent[:, rank:],
        torch.zeros(tokens, 1, _ROW_BYTES, dtype=torch.uint8, device="cuda"),
        torch.arange(tokens, device="cuda"),
        write_mask=None,
        sanitize=pool.latent_write_sanitizes,
        query=query.clone(),
        q_pe=query[..., rank:].clone(),
        query_mxfp8=expected,
    )
    assert torch.equal(out.query, expected)


@pytest.mark.parametrize(
    "tokens, heads, kvp, admitted",
    [
        (1, 12, 1, True),
        (64, 12, 1, True),
        (128, 12, 1, True),
        (256, 12, 1, True),  # two key splits
        (600, 12, 1, False),  # one key split: the decode returns the latent
        (4, 16, 1, False),  # not the projected reduction's Kimi TP8 shape
        (4, 12, 2, False),
    ],
)
def test_the_mxfp4_decode_projects_values_where_its_merge_can(
    tokens, heads, kvp, admitted
):
    from types import SimpleNamespace

    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    backend = SimpleNamespace(
        kv_cache_mxfp4=True,
        kvp_group=list(range(kvp)),
        num_local_heads=heads,
        kv_lora_rank=512,
    )
    projects = DSABackend.projects_decode_values(
        backend,
        None,
        tokens=tokens,
        topk=2048,
        q_len_per_req=1,
        value_head_dim=128,
        gated=True,
    )
    assert projects is (admitted and current_platform().is_cdna4)


def test_the_mxfp4_decode_projects_unmerged_where_its_merge_cannot(monkeypatch):
    """A value projection the projected merge does not admit (here 16 heads)
    goes through the plain MXFP4 decode and a projection of its latent."""
    from types import SimpleNamespace

    from tokenspeed.runtime.layers.attention.backends.paged import dsa
    from tokenspeed.runtime.layers.attention.dcp.comm import ValueProjection

    tokens, heads, rank, value_dim, topk = 2, 16, 512, 128, 2048
    calls = []

    def merged(*args, **kwargs):
        raise AssertionError("the projected merge does not serve 16 heads")

    def attention(q_view, layer, kv_cache, topk_slots, topk_lens):
        calls.append("attention")
        return torch.zeros(tokens, heads, rank)

    def project(latent, projection):
        calls.append("project")
        return projection.out

    monkeypatch.setattr(dsa, "mxfp4_sparse_mla_decode_projected_value", merged)
    monkeypatch.setattr(dsa, "project_values", project)
    backend = SimpleNamespace(
        kv_cache_mxfp4=True,
        kvp_group=[0],
        num_local_heads=heads,
        kv_lora_rank=rank,
        kernel_page_size=dsa.DSA_SPARSE_PAGE_SIZE,
        data_type=torch.uint8,
        index_topk=topk,
        max_context_len=4096,
        forward_decode_metadata=SimpleNamespace(
            seq_lens_k=torch.full((tokens,), 100, dtype=torch.int32),
            num_extends=0,
            max_seq_len_k=100,
        ),
        _query_heads=lambda q, layer: heads,
        _decode_query_view=lambda q, layer, heads: q,
        _mxfp4_attention=attention,
    )
    backend.projects_decode_values = lambda layer, **kw: (
        dsa.DSABackend.projects_decode_values(backend, layer, **kw)
    )
    projection = ValueProjection(
        weight=torch.zeros(heads, rank, value_dim),
        gate=None,
        out=torch.empty(tokens, heads * value_dim),
        group_weight=None,
    )
    out = dsa.DSABackend.forward_sparse_decode(
        backend,
        q=torch.zeros(tokens, heads, 656, dtype=torch.uint8),
        layer=SimpleNamespace(logit_cap=0, scaling=1.0, v_head_dim=rank, layer_id=0),
        token_to_kv_pool=SimpleNamespace(get_key_buffer=lambda layer_id: None),
        bs=tokens,
        topk_indices=torch.zeros(tokens, topk, dtype=torch.int32),
        topk_lens=None,
        value_projection=projection,
    )
    assert out is projection.out
    assert calls == ["attention", "project"]
