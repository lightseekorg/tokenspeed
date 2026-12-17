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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeConfig,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.configs.qwen3_5_config import Qwen3_5Config
from tokenspeed.runtime.configs.qwen3_asr_config import Qwen3ASRConfig
from tokenspeed.runtime.configs.qwen3_config import Qwen3Config
from tokenspeed.runtime.configs.qwen3_moe_config import Qwen3MoeConfig
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import FLAT_KV_PLANE
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
    prepare_cache_setup,
)
from tokenspeed.runtime.layers.attention.registry import (
    _create_attn_config,
    create_attn_components,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.utils.server_args import ServerArgs


@pytest.fixture(params=[True, False], ids=["default-flat", "plane-based"])
def flat_kv(request, monkeypatch):
    if request.param:
        monkeypatch.delenv("TOKENSPEED_QWEN_FLAT_KV", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", "0")
    return request.param


def build_qwen_cache(
    model_dir,
    config,
    *,
    device,
    kv_dtype,
    speculative_algorithm,
    enable_memory_saver,
    draft_config=None,
    disaggregation_mode="null",
):
    """Save test configs to disk and build their runtime attention components.

    Save an explicit ``draft_config`` in a subdirectory when supplied. Build
    a draft only when the server arguments resolve a draft model path.
    """
    config.save_pretrained(model_dir)
    draft_model_path = None
    if draft_config is not None:
        draft_dir = model_dir / "draft"
        draft_config.save_pretrained(draft_dir)
        draft_model_path = str(draft_dir)
    args = ServerArgs(
        model=str(model_dir),
        device=device,
        dtype="bfloat16",
        kv_cache_dtype=kv_dtype,
        attention_backend="mha",
        world_size=1,
        max_num_seqs=2,
        max_model_len=512,
        chunked_prefill_size=128,
        disable_kvstore=True,
        disaggregation_mode=disaggregation_mode,
        speculative_algorithm=speculative_algorithm,
        speculative_draft_model_path=draft_model_path,
        enable_memory_saver=enable_memory_saver,
        weight_memory_policy="cpu_backup" if enable_memory_saver else None,
    )
    args.mapping.rank = 0
    model = ModelConfig(args.model, server_args=args, model_override_args="{}")
    draft = None
    if args.speculative_draft_model_path is not None:
        draft = ModelConfig(
            args.speculative_draft_model_path,
            server_args=args,
            model_override_args="{}",
            is_draft_worker=True,
        )
    return create_attn_components(
        args,
        model,
        gpu_id=0,
        rank=0,
        gpu_memory=0,
        enable_memory_saver=enable_memory_saver,
        draft_model_config=draft,
        profiled_cache_bytes=16 << 20,
        graph_reserve_bytes=0,
        post_profile_bytes=0,
        probe_batch_rows=None,
        reuse_target_backend=None,
        reuse_draft_backend=None,
    )


def qwen_gdn_config(*, full_attention_interval: int):
    return Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=dict(
            hidden_size=512,
            num_hidden_layers=8,
            full_attention_interval=full_attention_interval,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=128,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            mtp_num_hidden_layers=1,
        ),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA KV store")
@pytest.mark.parametrize(
    "config_cls,architecture,kv_dtype",
    [
        (Qwen3Config, "Qwen3ForCausalLM", "bfloat16"),
        (Qwen3MoeConfig, "Qwen3MoeForCausalLM", "mxfp8"),
    ],
)
def test_qwen_mha_window_and_full_history_use_selected_layout(
    tmp_path, config_cls, architecture, kv_dtype, flat_kv
):
    config = config_cls(
        architectures=[architecture],
        hidden_size=512,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        use_sliding_window=True,
        sliding_window=128,
        layer_types=["full_attention", "full_attention", "sliding_attention"],
    )
    built = build_qwen_cache(
        tmp_path,
        config,
        device="cuda",
        kv_dtype=kv_dtype,
        speculative_algorithm=None,
        enable_memory_saver=False,
    )
    pool, router = built.token_to_kv_pool, built.attn_backend
    plan = pool.arena.plan
    k_planes = {plan.field(f"layer.{layer_id}.k").plane_id for layer_id in range(3)}
    if flat_kv:
        assert k_planes == {FLAT_KV_PLANE}
    else:
        assert FLAT_KV_PLANE not in k_planes
        assert len(k_planes) > 1
    router.init_cuda_graph_state(1)
    blocks = dict(zip(router.group_ids, (1, 2), strict=True))
    lengths = torch.tensor([1], dtype=torch.int32, device="cuda")
    router.refresh_decode_metadata(
        1,
        1,
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        lengths,
        forward_mode=ForwardMode.DECODE,
        block_tables={
            group_id: torch.tensor([[block]], dtype=torch.int32, device="cuda")
            for group_id, block in blocks.items()
        },
    )
    k = torch.full((1, 1, 128), 2, dtype=torch.bfloat16, device="cuda")
    v = -k
    for layer_id, group_id in pool.history_group_by_layer().items():
        field_id = f"layer.{layer_id}.k"
        locations = router.decode_write_locations.by_group[group_id]
        k_buffer = pool.get_key_buffer(layer_id)
        assert k_buffer[locations.item()].data_ptr() == (
            pool.arena.buffer.data_ptr()
            + plan.field_page_byte_offset(field_id, blocks[group_id])
        )
        layer = PagedAttention(
            4, 128, 128**-0.5, 1, layer_id=layer_id, rotary_emb=None, qk_norm=None
        )
        pool.set_kv_buffer(layer, locations, k * (layer_id + 1), v * (layer_id + 1))

    for layer_id, group_id in pool.history_group_by_layer().items():
        locations = router.decode_write_locations.by_group[group_id]
        expected_k, expected_v = k * (layer_id + 1), v * (layer_id + 1)
        if kv_dtype == "mxfp8":
            group = router.group_view(group_id, 1)
            scratch = torch.empty(
                (group.kernel_page_size, 1, 128), dtype=torch.bfloat16, device="cuda"
            )
            k_pages, v_pages, page_table = pool.dequant_kv_view(
                layer_id,
                group.page_table[:, :1],
                lengths,
                1,
                -1,
                group.kernel_page_size,
                scratch=(scratch, torch.empty_like(scratch)),
            )
            actual_k = k_pages[page_table.item(), :1]
            actual_v = v_pages[page_table.item(), :1]
        else:
            k_buffer, v_buffer = pool.get_kv_buffer(layer_id)
            actual_k, actual_v = k_buffer[locations], v_buffer[locations]
        torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(actual_v, expected_v, rtol=0, atol=0)


@pytest.mark.parametrize(
    "config_cls,architecture,expected_flat_kv",
    [
        (Qwen3Config, "Qwen3ForCausalLM", True),
        (LlamaConfig, "LlamaForCausalLM", False),
    ],
)
def test_mha_target_selects_layout_for_external_draft(
    tmp_path, monkeypatch, config_cls, architecture, expected_flat_kv
):
    monkeypatch.setenv("TOKENSPEED_QWEN_FLAT_KV", "1")
    geometry = {
        "hidden_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
    }
    built = build_qwen_cache(
        tmp_path,
        config_cls(architectures=[architecture], num_hidden_layers=2, **geometry),
        device="cpu",
        kv_dtype="bfloat16",
        speculative_algorithm="EAGLE3",
        enable_memory_saver=False,
        draft_config=LlamaConfig(
            architectures=["LlamaForCausalLMEagle3"], num_hidden_layers=1, **geometry
        ),
    )
    target, draft = built.token_to_kv_pool, built.draft_token_to_kv_pool
    arena = target.arena
    assert draft.arena is arena
    draft_field = f"layer.{target.layer_num}.k"
    target_plane = arena.plan.field("layer.0.k").plane_id
    draft_plane = arena.plan.field(draft_field).plane_id
    assert (target_plane == FLAT_KV_PLANE) == expected_flat_kv
    assert (draft_plane == target_plane) == expected_flat_kv
    assert draft.get_key_buffer(0).data_ptr() == arena.field_address(draft_field)


@pytest.mark.parametrize("full_attention_interval", [1, 4], ids=["full", "gdn"])
def test_qwen_mtp_keeps_distinct_fields_in_selected_layout(
    tmp_path, full_attention_interval, flat_kv
):
    built = build_qwen_cache(
        tmp_path,
        qwen_gdn_config(full_attention_interval=full_attention_interval),
        device="cpu",
        kv_dtype="fp8_e4m3",
        speculative_algorithm="MTP",
        enable_memory_saver=False,
    )
    target, draft = built.token_to_kv_pool, built.draft_token_to_kv_pool
    arena = target.arena
    assert draft.arena is arena
    planes = {plane.plane_id for plane in arena.plan.planes}
    assert (FLAT_KV_PLANE in planes) == flat_kv
    target_layer_id = full_attention_interval - 1
    group_id = target.history_group_by_layer()[target_layer_id]
    assert draft.history_group_by_layer()[0] == group_id
    views = ((target, target_layer_id, target_layer_id), (draft, 0, target.layer_num))
    for pool, local_layer, layer_id in views:
        slots = (
            pool.atom_pages_per_block(group_id, 64, write_slot_dtype=torch.int64) * 64
        )
        row = pool.get_key_buffer(local_layer)[slots].view(torch.uint8)
        assert row.data_ptr() == arena.field_address(f"layer.{layer_id}.k") + (
            arena.plan.field(f"layer.{layer_id}.k").page_stride_bytes
        )
        row.fill_(layer_id + 1)
    for pool, local_layer, layer_id in views:
        slots = (
            pool.atom_pages_per_block(group_id, 64, write_slot_dtype=torch.int64) * 64
        )
        assert torch.all(
            pool.get_key_buffer(local_layer)[slots].view(torch.uint8) == layer_id + 1
        )


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
def test_qwen_dummy_budget_matches_gdn_allocation_by_role(
    tmp_path, monkeypatch, flat_kv, role
):
    # A CPU arena has no RDMA registration or device pool.
    monkeypatch.setattr(
        "tokenspeed.runtime.layers.attention.registry.cache_arena_pool",
        lambda **kwargs: None,
    )
    built = build_qwen_cache(
        tmp_path,
        qwen_gdn_config(full_attention_interval=4),
        device="cpu",
        kv_dtype="bfloat16",
        speculative_algorithm="DUMMY",
        enable_memory_saver=False,
        disaggregation_mode=role,
    )
    assert built.draft_token_to_kv_pool is None
    allocated = built.attn_backend.preallocate_verify_workspace(
        2, built.attn_backend.spec_num_tokens
    )
    assert built.cache_storage["geometry"]["fixed_workspace_bytes"] == allocated
    assert (allocated > 0) is (role != "prefill")


def test_qwen_gdn_flat_kv_keeps_pd_checkpoint_groups_across_tp(tmp_path, monkeypatch):
    monkeypatch.delenv("TOKENSPEED_QWEN_FLAT_KV", raising=False)
    target_path = tmp_path / "target"
    target = qwen_gdn_config(full_attention_interval=4)
    target.text_config.num_key_value_heads = 2
    target.text_config.linear_num_key_heads = 2
    target.save_pretrained(target_path)
    draft_path = tmp_path / "draft"
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
    ).save_pretrained(draft_path)

    specs = []
    for role, tp_size in (("prefill", 1), ("decode", 2)):
        args = ServerArgs(
            model=str(target_path),
            device="cpu",
            dtype="bfloat16",
            world_size=tp_size,
            max_num_seqs=2,
            max_model_len=512,
            disable_kvstore=True,
            disaggregation_mode=role,
            speculative_algorithm="EAGLE3",
            speculative_draft_model_path=str(draft_path),
        )
        args.mapping.rank = 0
        model = ModelConfig(args.model, server_args=args, model_override_args="{}")
        draft = ModelConfig(
            args.speculative_draft_model_path,
            server_args=args,
            model_override_args="{}",
            is_draft_worker=True,
        )
        setup = prepare_cache_setup(
            family="qwen_gdn",
            server_args=args,
            model_config=model,
            attn_config=_create_attn_config(args, model),
            draft_model_config=draft,
            draft_attn_config=_create_attn_config(args, draft, is_draft=True),
            cache_budget_bytes=32 << 20,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
            probe_batch_rows=None,
        )
        specs.append(setup.spec)

    prefill, decode = specs
    assert prefill.memory_plan.field("layer.3.k").shape[1] == 2
    assert decode.memory_plan.field("layer.3.k").shape[1] == 1
    assert prefill.cache_group_specs == decode.cache_group_specs
    assert {field.field_id: field.group_id for field in prefill.memory_plan.fields} == {
        field.field_id: field.group_id for field in decode.memory_plan.fields
    }


@pytest.mark.parametrize(
    "config_cls,architecture",
    [
        (Qwen3ASRConfig, "Qwen3ASRForConditionalGeneration"),
        (Qwen3OmniMoeConfig, "Qwen3OmniMoeForConditionalGeneration"),
    ],
)
def test_qwen_multimodal_language_kv_uses_selected_layout(
    tmp_path, config_cls, architecture, flat_kv
):
    config = config_cls(
        architectures=[architecture],
        thinker_config={
            "text_config": dict(
                hidden_size=512,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=1,
                head_dim=128,
            )
        },
    )
    built = build_qwen_cache(
        tmp_path,
        config,
        device="cpu",
        kv_dtype="bfloat16",
        speculative_algorithm=None,
        enable_memory_saver=False,
    )
    pool = built.token_to_kv_pool
    arena = pool.arena
    planes = {plane.plane_id for plane in arena.plan.planes}
    assert (FLAT_KV_PLANE in planes) == flat_kv
    assert pool.get_key_buffer(1).data_ptr() == arena.field_address("layer.1.k")
    assert pool.get_key_buffer(1).is_contiguous()
