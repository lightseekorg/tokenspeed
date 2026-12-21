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

"""The DSA index-key plane has one layout per ``index_k_format``.

The config names the format, the ordinary recipe plans exactly that plane,
and the pool writes keys in the plane's own dtype without converting.
"""

from __future__ import annotations

import json
from dataclasses import replace
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.dsa_index_k_test_utils import index_k_pool

import pytest
import torch

from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.dsa import (
    INDEX_K_FORMATS,
    DSAConfig,
    dsa_index_k_row_bytes,
    index_k_plane_dtype,
    index_k_row_bytes,
)
from tokenspeed.runtime.layers.attention.kv_cache.dsa import DSATokenToKVPool
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
    _config_layer_fields,
)
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=5, suite="runtime-1gpu")

HEAD_DIM = 128
PREFIX = 64


def _dsa_spec(index_k_format: str) -> DSAConfig:
    return DSAConfig(
        backend_name="dsa",
        num_attention_heads=8,
        num_kv_heads=8,
        attn_tp_size=1,
        head_dim=192,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        scaling=1.0,
        kv_cache_dim=576,
        index_topk=4,
        index_head_dim=HEAD_DIM,
        index_n_heads=4,
        index_k_format=index_k_format,
        indexer_logits_dtype=torch.float32,
    )


def _attn_config(spec: DSAConfig) -> AttnConfig:
    return AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        context_len=256,
        max_bs=1,
        max_resident_requests=1,
        kernel_page_size=PREFIX,
        kv_cache_quant_method="",
        pd_disaggregation_enabled=False,
        components=(spec,),
    )


def test_formats_map_to_one_plane_dtype_and_row_width_each():
    assert INDEX_K_FORMATS == ("fp8_scaled", "bf16", "mxfp4")
    assert index_k_plane_dtype("fp8_scaled") is torch.uint8
    assert index_k_plane_dtype("bf16") is torch.bfloat16
    assert index_k_row_bytes(HEAD_DIM, "fp8_scaled") == dsa_index_k_row_bytes(HEAD_DIM)
    assert index_k_row_bytes(HEAD_DIM, "bf16") == HEAD_DIM * 2
    with pytest.raises(ValueError, match="index_k_format"):
        index_k_plane_dtype("fp16")
    with pytest.raises(ValueError, match="index_k_format"):
        _dsa_spec("fp16")


@pytest.mark.parametrize(
    "index_k_format, dtype_name, width",
    [
        ("fp8_scaled", "uint8", dsa_index_k_row_bytes(HEAD_DIM)),
        ("bf16", "bfloat16", HEAD_DIM),
        ("mxfp4", "uint8", HEAD_DIM // 2 + HEAD_DIM // 32),
    ],
)
def test_recipe_plans_the_declared_plane(index_k_format, dtype_name, width):
    spec = _dsa_spec(index_k_format)
    config = _attn_config(spec)
    for layer_id in range(4):
        _, field = _config_layer_fields(
            config,
            prefix_granularity=PREFIX,
            layer_id=layer_id,
            local_layer_id=layer_id,
            occurrence=layer_id,
        )
        assert field.field_id == f"layer.{layer_id}.index_k"
        assert field.shape == (PREFIX, width)
        assert field.dtype == dtype_name


def test_the_configure_attention_hook_names_the_plane():
    from types import SimpleNamespace

    from tokenspeed.runtime.configs.model_config import (
        configure_dsa_attention,
        configure_kimi_k31_attention,
    )

    text_config = SimpleNamespace(
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        index_topk=4,
        index_head_dim=HEAD_DIM,
        index_n_heads=4,
    )
    model_config = SimpleNamespace(
        hf_text_config=text_config, hf_config=text_config, index_k_format=None
    )
    configure_dsa_attention(model_config, ServerArgs(model="x"))
    # The in-tree hook keeps the FP8-with-scale plane; a plugin hook that
    # scores the checkpoint's bf16 keys overrides it after.
    assert model_config.index_k_format == "fp8_scaled"
    configure_kimi_k31_attention(
        model_config, ServerArgs(model="x", dsa_index_k_format="mxfp4")
    )
    assert model_config.index_k_format == "mxfp4"
    with pytest.raises(ValueError, match="mxfp4"):
        configure_kimi_k31_attention(
            model_config,
            ServerArgs(model="x", dsa_index_k_format="mxfp4", numerics="rl-bitwise"),
        )
    # A hook that named no plane is a construction error, not a fallback.
    with pytest.raises(ValueError, match="index_k_format"):
        _dsa_spec(None)


_LLAMA_CONFIG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "dtype": "bfloat16",
    "vocab_size": 32000,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 512,
}


def _model_config(path, config: dict, *, is_draft_worker=False, **flags):
    from tokenspeed.runtime.configs.model_config import ModelConfig

    (path / "config.json").write_text(json.dumps(config))
    return ModelConfig(
        str(path),
        trust_remote_code=False,
        model_override_args="{}",
        dtype="bfloat16",
        is_draft_worker=is_draft_worker,
        server_args=ServerArgs(model=str(path), **flags),
    )


def test_only_kimi_k31_takes_an_index_k_format(tmp_path):
    from test.runtime.test_kimi_k31 import _K31_CONFIG_JSON

    _model_config(tmp_path, _K31_CONFIG_JSON, dsa_index_k_format="mxfp4")
    _model_config(tmp_path, _LLAMA_CONFIG)
    with pytest.raises(ValueError, match="only to Kimi-K3.1, not LlamaForCausalLM"):
        _model_config(tmp_path, _LLAMA_CONFIG, dsa_index_k_format="fp8_scaled")
    # A draft shares its target's launch flags.
    _model_config(
        tmp_path, _LLAMA_CONFIG, is_draft_worker=True, dsa_index_k_format="mxfp4"
    )


def test_bf16_plane_costs_its_own_rows():
    fp8 = _dsa_spec("fp8_scaled")
    bf16 = _dsa_spec("bf16")
    config = _attn_config(fp8)
    assert bf16.cache_cell_size(config) - fp8.cache_cell_size(config) == (
        HEAD_DIM * 2 - dsa_index_k_row_bytes(HEAD_DIM)
    )


@pytest.mark.parametrize("index_k_format", INDEX_K_FORMATS)
def test_the_history_gather_workspace_plan_follows_the_plane_format(index_k_format):
    """The query-context-parallel gather workspace the recipe reserves holds
    one history of latent rows plus index-K rows in the plane's own width."""
    from tokenspeed.runtime.layers.attention.configs.dsa import (
        dsa_history_gather_workspace_bytes,
    )

    spec = _dsa_spec(index_k_format)
    config = _attn_config(spec)
    rows = 256  # context_len, already whole kernel pages of PREFIX
    assert dsa_history_gather_workspace_bytes(
        config, max_model_len=config.context_len
    ) == rows * (spec.kv_cache_dim * 2 + index_k_row_bytes(HEAD_DIM, index_k_format))


def _qcp_attn_config(spec: DSAConfig) -> AttnConfig:
    """A query-context-parallel config (the device string and bf16 cache the
    QCP checks require; nothing is allocated)."""
    return AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        context_len=256,
        max_bs=1,
        max_resident_requests=1,
        kernel_page_size=PREFIX,
        kv_cache_quant_method="none",
        pd_disaggregation_enabled=False,
        kvp_size=2,
        kvp_group=(0, 1),
        qcp_size=2,
        qcp_group=(0, 1),
        components=(spec,),
    )


@pytest.mark.parametrize("index_k_format", ["fp8_scaled", "bf16"])
@pytest.mark.parametrize("width, row_bytes", [(576, 608), (512, 528), (640, 672)])
def test_packed_qcp_history_budget_includes_scales_and_padding(
    index_k_format, width, row_bytes
):
    from tokenspeed.runtime.layers.attention.configs.dsa import (
        dsa_history_gather_workspace_bytes,
    )

    spec = replace(
        _dsa_spec(index_k_format), kv_cache_dim=width, kv_lora_rank=width - 64
    )
    config = replace(
        _qcp_attn_config(spec), kv_cache_dtype=torch.uint8, kv_cache_mxfp8=True
    )
    cell_bytes = row_bytes + index_k_row_bytes(HEAD_DIM, index_k_format)
    assert spec.cache_cell_size(config) == cell_bytes
    assert (
        dsa_history_gather_workspace_bytes(config, max_model_len=257)
        == 320 * cell_bytes
    )
    fields = _config_layer_fields(
        config, prefix_granularity=PREFIX, layer_id=0, local_layer_id=0, occurrence=0
    )
    assert fields[0].shape == (PREFIX, 1, row_bytes)
    assert fields[0].dtype == "uint8"
    assert sum(field.payload_bytes for field in fields) == PREFIX * cell_bytes


@pytest.mark.parametrize(
    "dtype, packed, method",
    [
        (torch.uint8, False, "none"),
        (torch.bfloat16, True, "none"),
        (torch.float8_e4m3fn, False, "none"),
        (torch.uint8, True, "per_tensor"),
    ],
)
def test_qcp_rejects_unsupported_latent_cache_formats(dtype, packed, method):
    with pytest.raises(ValueError, match="bf16 or packed MXFP8"):
        replace(
            _qcp_attn_config(_dsa_spec("bf16")),
            kv_cache_dtype=dtype,
            kv_cache_mxfp8=packed,
            kv_cache_quant_method=method,
        )


def _recipe(target: AttnConfig, draft: AttnConfig | None):
    from types import SimpleNamespace

    from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
        OrdinaryRecipe,
    )

    return OrdinaryRecipe(
        family="dsa" if target.component(DSAConfig) is not None else "mha",
        server_args=ServerArgs(model="x"),
        model_config=SimpleNamespace(num_attention_layers=2),
        attn_config=target,
        draft_model_config=None if draft is None else SimpleNamespace(),
        draft_attn_config=draft,
        cache_budget_bytes=1 << 30,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )


@pytest.mark.parametrize(
    "target_layout,draft_layout,grain",
    [
        ("native", None, 64),
        ("packed", None, 64),
        ("packed", "packed", 64),
        ("mha_scaled", None, 128),
        ("packed", "mha_scaled", 128),
        ("mha_scaled", "packed", 128),
    ],
)
def test_prefix_granularity_matches_the_scale_layout(
    target_layout, draft_layout, grain
):
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    def config(layout):
        spec = _dsa_spec("bf16")
        if layout == "mha_scaled":
            spec = MHAConfig(
                backend_name="fa2",
                num_attention_heads=8,
                num_kv_heads=8,
                head_dim=128,
                attn_tp_size=1,
            )
        native = _attn_config(spec)
        if layout == "native":
            return native
        return replace(
            native,
            kv_cache_mxfp8=True,
            kv_cache_dtype=torch.uint8 if layout == "packed" else torch.float8_e4m3fn,
        )

    target = config(target_layout)
    draft = None if draft_layout is None else config(draft_layout)
    assert _recipe(target, draft).prefix_granularity == grain


@pytest.mark.parametrize("family", ["mla", "dsa"])
@pytest.mark.parametrize("packed", [False, True])
def test_builtin_latent_pool_requires_packed_aware_factory(family, packed):
    from tokenspeed.runtime.layers.attention.kv_cache.factory import (
        create_cache_arena,
        create_cache_pool,
    )

    config = _attn_config(_dsa_spec("bf16"))
    if packed:
        config = replace(config, kv_cache_dtype=torch.uint8, kv_cache_mxfp8=True)
    recipe = _recipe(config, None)
    recipe.cache_budget_bytes = 1 << 20
    setup = recipe.setup()
    spec = replace(setup.spec, family=family)
    arena = create_cache_arena(spec, device="cpu", enable_memory_saver=False)
    if packed:
        with pytest.raises(ValueError, match="packed MXFP8-aware pool"):
            create_cache_pool(spec, config, arena, num_layers=2, rank=0)
    else:
        pool = create_cache_pool(spec, config, arena, num_layers=2, rank=0)
        rows = pool.get_key_buffer(0)
        assert rows.dtype == torch.bfloat16
        assert rows.shape[-1] == 576


def test_the_recipe_refuses_a_draft_of_another_index_k_format():
    """One history gather workspace serves the target and the draft under
    query context parallelism, so the recipe that plans it refuses a draft
    storing index keys in another format, naming both, before any leaf is
    built; a draft of the same format shares the target's plan."""
    from tokenspeed.runtime.layers.attention.configs.dsa import (
        dsa_history_gather_workspace_bytes,
    )

    target = _qcp_attn_config(_dsa_spec("bf16"))
    same = _recipe(target, _qcp_attn_config(_dsa_spec("bf16")))
    assert same.workspace_bytes() == dsa_history_gather_workspace_bytes(
        target, max_model_len=target.context_len
    )
    with pytest.raises(ValueError, match="'bf16', the draft's 'fp8_scaled'"):
        _recipe(target, _qcp_attn_config(_dsa_spec("fp8_scaled"))).workspace_bytes()
    # Without query context parallelism there is no workspace to share.
    assert _recipe(_attn_config(_dsa_spec("bf16")), None).workspace_bytes() == 0


def _pool(plane: torch.Tensor) -> DSATokenToKVPool:
    return index_k_pool(plane, head_dim=HEAD_DIM, page_size=PREFIX)


def test_bf16_plane_takes_the_keys_unquantized():
    plane = torch.zeros((8, HEAD_DIM), dtype=torch.bfloat16)
    keys = torch.randn(3, HEAD_DIM).to(torch.bfloat16)
    loc = torch.tensor([5, 1, 6])

    _pool(plane).set_index_k_buffer(0, loc, keys, write_mask=None)

    assert torch.equal(plane[loc], keys)
    assert torch.equal(
        plane[[0, 2, 3, 4, 7]], torch.zeros(5, HEAD_DIM, dtype=plane.dtype)
    )


def test_bf16_plane_write_mask_keeps_foreign_rows():
    plane = torch.full((8, HEAD_DIM), 7.0, dtype=torch.bfloat16)
    keys = torch.randn(3, HEAD_DIM).to(torch.bfloat16)
    loc = torch.tensor([5, 1, 6])

    _pool(plane).set_index_k_buffer(
        0, loc, keys, write_mask=torch.tensor([True, False, True])
    )

    assert torch.equal(plane[5], keys[0]) and torch.equal(plane[6], keys[2])
    assert torch.equal(plane[1], torch.full((HEAD_DIM,), 7.0, dtype=plane.dtype))


def test_unknown_plane_dtype_has_no_write_path():
    plane = torch.zeros((8, HEAD_DIM), dtype=torch.float16)
    with pytest.raises(TypeError, match="no write path"):
        _pool(plane).set_index_k_buffer(
            0, torch.tensor([0]), torch.zeros(1, HEAD_DIM), write_mask=None
        )


def test_prefill_throwaway_rejects_other_targets_but_not_drafts(tmp_path):
    with pytest.raises(ValueError, match="Kimi-K3.1-Pro"):
        _model_config(tmp_path, _LLAMA_CONFIG, enable_prefill_throwaway=True)
    _model_config(
        tmp_path, _LLAMA_CONFIG, is_draft_worker=True, enable_prefill_throwaway=True
    )


@pytest.mark.parametrize(
    "change", [{"hidden_size": 4096}, {"index_topk": 1024}, {"index_num_heads": 16}]
)
def test_prefill_throwaway_rejects_other_kimi_variants(tmp_path, change):
    from copy import deepcopy
    from test.runtime.test_kimi_k31 import _K31_CONFIG_JSON

    config = deepcopy(_K31_CONFIG_JSON)
    text = config["text_config"]
    (text if "hidden_size" in change else text["dsa_config"]).update(change)
    with pytest.raises(ValueError, match="Kimi-K3.1-Pro"):
        _model_config(tmp_path, config, enable_prefill_throwaway=True)


@pytest.mark.parametrize(
    "vendor,major,minor", [("amd", 9, 5), ("nvidia", 9, 0), ("nvidia", 10, 7)]
)
def test_prefill_throwaway_rejects_unsupported_platform(
    tmp_path, monkeypatch, vendor, major, minor
):
    from test.runtime.test_kimi_k31 import _K31_CONFIG_JSON

    from tokenspeed_kernel.platform import ArchVersion, current_platform

    platform = replace(
        current_platform(), vendor=vendor, arch_version=ArchVersion(major, minor)
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.configs.model_config.current_platform", lambda: platform
    )
    with pytest.raises(ValueError, match="SM100 or SM103"):
        _model_config(tmp_path, _K31_CONFIG_JSON, enable_prefill_throwaway=True)


@pytest.mark.parametrize(
    "flags,reason",
    [
        ({"dsa_index_k_format": "mxfp4"}, "bfloat16"),
        ({"dsa_index_k_format": "bf16"}, "fp8_scaled or mxfp4"),
        ({"indexer_logits_dtype": "bfloat16"}, "float32"),
        ({"numerics": "rl-bitwise"}, "bitwise"),
        ({"dsa_slot_order": "sorted"}, "selection"),
        ({"disaggregation_mode": "decode"}, "decode-only"),
    ],
)
def test_prefill_throwaway_refuses_incompatible_launches(
    tmp_path, monkeypatch, flags, reason
):
    from test.runtime.test_kimi_k31 import _K31_CONFIG_JSON

    from tokenspeed_kernel.platform import ArchVersion, current_platform

    platform = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(10, 0)
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.configs.model_config.current_platform", lambda: platform
    )
    with pytest.raises(ValueError, match=reason):
        _model_config(
            tmp_path, _K31_CONFIG_JSON, enable_prefill_throwaway=True, **flags
        )


def test_prefill_throwaway_dwdp16_target(tmp_path, monkeypatch):
    from test.runtime.test_kimi_k31 import _K31_CONFIG_JSON

    from tokenspeed_kernel.platform import ArchVersion, current_platform

    platform = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(10, 3)
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.configs.model_config.current_platform", lambda: platform
    )
    config = _model_config(
        tmp_path,
        _K31_CONFIG_JSON,
        enable_prefill_throwaway=True,
        world_size=16,
        nnodes=4,
        nprocs_per_node=4,
        attn_tp_size=1,
        data_parallel_size=16,
        moe_tp_size=1,
        ep_size=1,
        moe_weight_sharing_size=16,
        dense_weight_sharing_size=16,
        disaggregation_mode="prefill",
        enforce_eager=True,
        disable_prefill_graph=True,
        disable_autotune=True,
        disable_overlap_schedule=True,
        max_prefill_tokens=32768,
        chunked_prefill_size=32768,
        prefill_chunk_yield_tokens=8192,
        attention_backend="dsa",
        dsa_index_k_format="mxfp4",
        indexer_logits_dtype="bfloat16",
    )
    assert config.index_k_format == "mxfp4"


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({}, None),
        ({"enable_prefill_throwaway": True}, None),
        ({"disaggregation_mode": "prefill"}, "prefill-only"),
        (
            {"kv_parallel_size": 2, "world_size": 2, "decode_context_parallel_size": 2},
            "KVP1",
        ),
        (
            {"speculative_num_draft_tokens": 5, "speculative_num_steps": 4},
            "six verify tokens",
        ),
        ({"dsa_index_k_format": "fp8_scaled"}, "mxfp4"),
        ({"indexer_logits_dtype": "float32"}, "bfloat16"),
        ({"dsa_slot_order": "sorted"}, "selection"),
        ({"numerics": "rl-bitwise"}, "bitwise"),
    ],
)
def test_kimi_decode_throwaway_config(tmp_path, monkeypatch, changes, reason):
    from test.runtime.test_kimi_k31 import _K31_CONFIG_JSON

    from tokenspeed_kernel.platform import ArchVersion, current_platform

    platform = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(10, 3)
    )
    monkeypatch.setattr(
        "tokenspeed.runtime.configs.model_config.current_platform", lambda: platform
    )
    flags = dict(
        enable_decode_throwaway=True,
        dsa_index_k_format="mxfp4",
        indexer_logits_dtype="bfloat16",
        speculative_algorithm="DSPARK",
        speculative_num_steps=5,
        speculative_num_draft_tokens=6,
        speculative_eagle_topk=1,
    )
    flags.update(changes)
    if reason is None:
        _model_config(tmp_path, _K31_CONFIG_JSON, **flags)
    else:
        with pytest.raises(ValueError, match=reason):
            _model_config(tmp_path, _K31_CONFIG_JSON, **flags)
