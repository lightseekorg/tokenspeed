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

"""Plan and store Qwen4-Exp FP4 KV for target and draft in both cache layouts."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.cache_pool_test_utils import make_qwen4_exp_recipe

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.attention.backends.paged.group_tables import (
    GroupTableSpec,
    GroupTableStacks,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.kv_cache.factory import (
    create_cache_arena,
    create_cache_pool,
)
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    qsa_compressed_field,
    qsa_raw_key_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import FLAT_KV_PLANE
from tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen4_exp import (
    Qwen4ExpRecipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention

HEAD_DIM = 64


def _fp4_recipe(
    *,
    speculative: bool,
    flat_kv: bool = False,
    draft_dtype: torch.dtype = torch.float4_e2m1fn_x2,
    layer_types: tuple[str, ...] = (FULL_ATTENTION, FULL_ATTENTION),
) -> Qwen4ExpRecipe:
    text_config = SimpleNamespace(
        ple_layer_ids=(1, 2),
        short_conv_layer_ids=(0, 1),
        ngram_context_len=2,
        short_conv_state_shape=(4, 3),
        indexer_n_heads=1,
        indexer_head_dim=8,
        indexer_compress_ratio=4,
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(text_config=text_config),
        hf_text_config=text_config,
        num_attention_layers=len(layer_types),
    )
    spec = MHAConfig(
        backend_name="qsa",
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=HEAD_DIM,
        attn_tp_size=1,
        cache_layer_types=layer_types,
        sliding_window_tokens=None,
    )
    components = (spec,)
    linear_layers = tuple(
        i for i, kind in enumerate(layer_types) if kind == LINEAR_ATTENTION
    )
    if linear_layers:
        components += (
            LinearAttnConfig(
                num_k_heads=1,
                num_v_heads=2,
                head_k_dim=4,
                head_v_dim=4,
                conv_kernel_size=4,
                layer_ids=linear_layers,
                tp_size=1,
                num_householder=1,
                decay_lower_bound=None,
            ),
        )
    config = AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.float4_e2m1fn_x2,
        kv_cache_quant_method="none",
        kernel_page_size=64,
        context_len=1024,
        max_bs=2,
        max_resident_requests=2,
        pd_disaggregation_enabled=False,
        speculative_num_steps=2 if speculative else 0,
        speculative_num_draft_tokens=3 if speculative else 1,
        is_draft=False,
        draft_block_decode=False,
        components=components,
    )
    draft_config = (
        replace(
            config,
            is_draft=True,
            kv_cache_dtype=draft_dtype,
            components=(replace(spec, cache_layer_types=(FULL_ATTENTION,)),),
        )
        if speculative
        else None
    )
    return make_qwen4_exp_recipe(
        flat_kv=flat_kv,
        server_args=SimpleNamespace(
            kv_offload_config=None,
            block_size=64,
            max_total_tokens=None,
            speculative_num_draft_tokens=3 if speculative else 1,
            speculative_eagle_topk=1,
            speculative_draft_tree=False,
            enable_replay_ssm=True,
            mamba_ssm_dtype="float32",
            enable_qsa_prefill_bf16_scratch=False,
            decode_monokernel=False,
            mapping=Mapping(rank=0, world_size=1),
        ),
        model_config=model_config,
        attn_config=config,
        draft_model_config=(
            SimpleNamespace(num_attention_layers=1, hf_text_config=text_config)
            if speculative
            else None
        ),
        draft_attn_config=draft_config,
        cache_budget_bytes=16 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )


@pytest.mark.parametrize(
    "draft_dtype",
    [None, torch.float4_e2m1fn_x2, torch.bfloat16],
    ids=["no-draft", "fp4-draft", "bf16-draft"],
)
@pytest.mark.parametrize("flat_kv", [False, True], ids=["planes", "flatkv"])
def test_fp4_recipe_plans_payload_and_scale_fields(
    draft_dtype: torch.dtype | None,
    flat_kv: bool,
) -> None:
    recipe = _fp4_recipe(
        speculative=draft_dtype is not None,
        flat_kv=flat_kv,
        draft_dtype=draft_dtype or torch.float4_e2m1fn_x2,
    )
    setup = recipe.setup()
    plan = setup.spec.memory_plan
    fields = {field.field_id: field for field in plan.fields}
    granularity = plan.prefix_granularity
    fp4_layers = [0, 1] + ([2] if draft_dtype is torch.float4_e2m1fn_x2 else [])
    head_bytes = HEAD_DIM // 2 + (HEAD_DIM // 16 if flat_kv else 0)
    for layer_id in fp4_layers:
        k, v = fields[f"layer.{layer_id}.k"], fields[f"layer.{layer_id}.v"]
        for field in (k, v):
            assert field.dtype == "uint8"
            assert field.shape == (granularity, 1, head_bytes)
            assert field.page_stride_bytes % field.payload_bytes == 0
        assert k.page_stride_bytes == v.page_stride_bytes
        for scale_name in ("k_scale", "v_scale_interleaved"):
            scale_id = f"layer.{layer_id}.{scale_name}"
            if flat_kv:
                assert scale_id not in fields
            else:
                field = fields[scale_id]
                assert field.dtype == "uint8"
                assert field.shape == (granularity, 1, HEAD_DIM // 16)
                assert field.page_stride_bytes == field.payload_bytes
    if flat_kv:
        assert {field.plane_id for field in plan.fields} == {FLAT_KV_PLANE}
    if draft_dtype is torch.bfloat16:
        for side in ("k", "v"):
            assert fields[f"layer.2.{side}"].shape == (granularity, 1, HEAD_DIM)
            assert fields[f"layer.2.{side}"].dtype == "bfloat16"
            assert f"layer.2.{side}_scale" not in fields
    # The QSA indexer caches stay BF16, independent of the FP4 main KV.
    for layer_id in range(setup.num_target_layers + setup.num_draft_layers):
        assert fields[qsa_compressed_field(layer_id)].dtype == "bfloat16"
        assert fields[qsa_raw_key_field(layer_id)].dtype == "bfloat16"


def test_fp4_recipe_rejects_missing_qsa() -> None:
    recipe = _fp4_recipe(speculative=False)
    recipe.model_config.hf_text_config.indexer_n_heads = None
    with pytest.raises(ValueError, match="--kv-cache-dtype nvfp4 requires .*QSA"):
        Qwen4ExpRecipe(
            server_args=recipe.server_args,
            model_config=recipe.model_config,
            attn_config=recipe.attn_config,
            draft_model_config=None,
            draft_attn_config=None,
            cache_budget_bytes=recipe.cache_budget_bytes,
            probe_batch_rows=None,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
        )


def test_fp4_recipe_rejects_decode_monokernel() -> None:
    recipe = _fp4_recipe(speculative=False)
    with pytest.raises(ValueError, match="decode-monokernel"):
        Qwen4ExpRecipe(
            server_args=SimpleNamespace(
                **{**vars(recipe.server_args), "decode_monokernel": True}
            ),
            model_config=recipe.model_config,
            attn_config=recipe.attn_config,
            draft_model_config=None,
            draft_attn_config=None,
            cache_budget_bytes=recipe.cache_budget_bytes,
            probe_batch_rows=None,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
        )


def test_fp4_recipe_rejects_non_qsa_draft() -> None:
    recipe = _fp4_recipe(speculative=True)
    with pytest.raises(ValueError, match="FP4 KV draft requires its own QSA"):
        Qwen4ExpRecipe(
            server_args=recipe.server_args,
            model_config=recipe.model_config,
            attn_config=recipe.attn_config,
            draft_model_config=SimpleNamespace(
                num_attention_layers=1,
                hf_text_config=SimpleNamespace(indexer_n_heads=None),
            ),
            draft_attn_config=recipe.draft_attn_config,
            cache_budget_bytes=recipe.cache_budget_bytes,
            probe_batch_rows=None,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
        )


def test_fp4_hybrid_pool_size_counts_attention_payloads_and_scales() -> None:
    recipe = _fp4_recipe(
        speculative=False, layer_types=(LINEAR_ATTENTION, FULL_ATTENTION)
    )
    setup = recipe.setup()
    arena = create_cache_arena(
        setup.spec,
        device="cpu",
        enable_memory_saver=False,
        use_unified_host_storage=False,
    )
    pool = create_cache_pool(
        setup.spec,
        recipe.attn_config,
        arena,
        num_layers=setup.num_target_layers,
        rank=0,
    )
    plan = setup.spec.memory_plan
    slots = plan.group(FULL_ATTENTION).page_count * plan.prefix_granularity
    expected_bytes = slots * (HEAD_DIM // 2 + HEAD_DIM // 16)
    assert pool.get_kv_size_bytes() == (expected_bytes, expected_bytes)


@pytest.mark.parametrize(
    "family, mxfp8, message",
    [
        ("mha", False, "Qwen4-Exp QSA"),
        ("qwen4_exp", True, "FP4 KV cache cannot use MXFP8 scales"),
    ],
)
def test_cache_factory_rejects_incompatible_fp4_formats(
    family: str, mxfp8: bool, message: str
) -> None:
    recipe = _fp4_recipe(speculative=False)
    setup = recipe.setup()
    arena = create_cache_arena(
        setup.spec,
        device="cpu",
        enable_memory_saver=False,
        use_unified_host_storage=False,
    )
    with pytest.raises(ValueError, match=message):
        create_cache_pool(
            replace(setup.spec, family=family),
            replace(recipe.attn_config, kv_cache_mxfp8=mxfp8),
            arena,
            num_layers=setup.num_target_layers,
            rank=0,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the FP4 store kernel needs a GPU"
)
@pytest.mark.parametrize("flat_kv", [False, True], ids=["planes", "flatkv"])
def test_fp4_recipe_pool_stores_target_and_draft_bytes(flat_kv: bool) -> None:
    from tokenspeed_kernel.numerics.torch.kvcache import (
        torch_interleave_fp4_value_scales,
        torch_quantize_fp4_kv,
    )
    from tokenspeed_kernel.ops.attention.prologue import gqa_prologue

    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_mha import (
        HybridMHATokenToKVPoolFP4,
    )

    recipe = _fp4_recipe(speculative=True, flat_kv=flat_kv)
    setup = recipe.setup()
    arena = create_cache_arena(
        setup.spec,
        device="cuda",
        enable_memory_saver=False,
        use_unified_host_storage=False,
    )
    target_spec = setup.spec.layer_view(
        first_layer=0, num_layers=setup.num_target_layers
    )
    pool = create_cache_pool(
        target_spec,
        replace(recipe.attn_config, device="cuda"),
        arena,
        num_layers=setup.num_target_layers,
        rank=0,
    )
    assert isinstance(pool, HybridMHATokenToKVPoolFP4)
    draft_spec = setup.spec.layer_view(
        first_layer=setup.num_target_layers, num_layers=1
    )
    draft_pool = create_cache_pool(
        draft_spec,
        replace(recipe.draft_attn_config, device="cuda"),
        arena,
        num_layers=1,
        rank=0,
        field_layer_offset=setup.num_target_layers,
    )
    assert isinstance(draft_pool, HybridMHATokenToKVPoolFP4)

    torch.manual_seed(4)
    tokens = 4
    k = torch.randn(tokens, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    k_payload, k_sf = torch_quantize_fp4_kv(k)
    v_payload, v_sf = torch_quantize_fp4_kv(v)
    grain = arena.plan.prefix_granularity
    page_size = recipe.attn_config.kernel_page_size
    block_ids = (1, 3)
    raw_table = torch.tensor([block_ids], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([grain + 2], dtype=torch.int32, device="cuda")
    for cache, layer_id, field_layer_id in ((pool, 1, 1), (draft_pool, 0, 2)):
        multiplier = cache.atom_pages_per_block(
            FULL_ATTENTION, page_size, write_slot_dtype=torch.int32
        )
        tables = GroupTableStacks(
            [
                GroupTableSpec(
                    FULL_ATTENTION, grain, page_size, 2 * grain // page_size, multiplier
                )
            ],
            max_bs=1,
            max_tokens_per_req=tokens,
            max_extend_tokens=0,
            device="cuda",
        )
        tables.fill(1, 1, {FULL_ATTENTION: raw_table})
        tables.compute_decode_locations(1, lengths, tokens)
        loc = tables.decode_locations(FULL_ATTENTION, 1, tokens)
        layer = PagedAttention(
            2, HEAD_DIM, HEAD_DIM**-0.5, 1, layer_id, rotary_emb=None, qk_norm=None
        )
        if cache is draft_pool:
            cache.set_kv_buffer(layer, loc, k, v)
        else:
            q = torch.zeros((tokens, 2 * HEAD_DIM), dtype=k.dtype, device=k.device)
            gqa_prologue(
                q,
                k.flatten(1),
                v.flatten(1),
                norm=None,
                rotary=None,
                cache=cache.kv_write_target(layer.layer_id, loc, None),
                query_dtype=q.dtype,
                return_kv=False,
                solution=None,
                override=None,
            )
        k_scale, v_scale = cache.get_kv_scale_buffer(layer_id)
        expected_k, expected_v = k_payload, v_payload
        if flat_kv:
            assert k_scale is None and v_scale is None
            expected_k = torch.cat((k_payload, k_sf), dim=-1)
            expected_v = torch.cat((v_payload, v_sf), dim=-1)
        else:
            assert torch.equal(k_scale[loc], k_sf)
            expected_v_scales = torch.zeros_like(v_scale)
            expected_v_scales[loc] = v_sf
            assert torch.equal(
                v_scale, torch_interleave_fp4_value_scales(expected_v_scales)
            )

        for name, expected in (("k", expected_k), ("v", expected_v)):
            field_id = f"layer.{field_layer_id}.{name}"
            width = expected.shape[-1]
            for block, first_row, rows in zip(
                block_ids, (grain - 2, 0), expected.split(2)
            ):
                start = (
                    arena.plan.field_page_byte_offset(field_id, block)
                    + first_row * width
                )
                assert torch.equal(
                    arena.buffer[start : start + 2 * width], rows.flatten()
                )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
