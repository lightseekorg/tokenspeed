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

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, replace
from test.runtime.rank_workers_test_utils import file_rendezvous
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform
from transformers import PretrainedConfig

from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
from tokenspeed.runtime.layers.linear import ColumnParallelLinear, RowParallelLinear

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu", exclusive_group="process-groups")

from tokenspeed_kernel.ops.residual import residual_gate_coefficients

from tokenspeed.runtime.configs.model_config import is_audio_model, is_multimodal_model
from tokenspeed.runtime.configs.muse_spark_config import (
    FULL_ATTENTION,
    SLIDING_ATTENTION,
    MuseSparkConfig,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import OrdinaryRecipe
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    DRAFT_SLIDING_ATTENTION,
    hybrid_slab_group_size,
    layer_group_ids,
)
from tokenspeed.runtime.layers.moe.down_columns import MoEDownColumns
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.quantization.utils import should_exclude_quant_module
from tokenspeed.runtime.models import muse_spark as module
from tokenspeed.runtime.models.base.weight_update import weight_update_session
from tokenspeed.runtime.models.monokernel import MonokernelState
from tokenspeed.runtime.models.muse_spark import (
    RESIDUAL_GATE_EPS,
    MuseSparkAttention,
    MuseSparkDecoderLayer,
    MuseSparkForConditionalGeneration,
    MuseSparkMoE,
    QKVOGateParallelLinear,
    _widen_modelopt_exclusions,
    exclude_fully_excluded_fused_modules,
    resolve_parameter_name,
    resolve_per_expert_tensor,
    restore_rotary_pairs,
    shard_expert_projection,
)
from tokenspeed.runtime.models.muse_spark_vision import (
    FULL_ATTENTION as VISION_FULL_ATTENTION,
)
from tokenspeed.runtime.models.muse_spark_vision import (
    WINDOW_ATTENTION,
    MuseSparkVisionTower,
    apply_complex_rope,
    downsample_pixel_shuffle,
    pixel_shuffle_permutation,
    sparse_permutation,
)
from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)


@pytest.fixture
def bf16_default_dtype():
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield
    torch.set_default_dtype(previous_dtype)


def _layer_types(num_hidden_layers: int) -> list[str]:
    """Three sliding layers per full one, counted back from the last layer."""
    return [
        (
            FULL_ATTENTION
            if (num_hidden_layers - layer_id - 1) % 4 == 0
            else SLIDING_ATTENTION
        )
        for layer_id in range(num_hidden_layers)
    ]


def _text_config(num_hidden_layers: int) -> dict:
    layer_types = _layer_types(num_hidden_layers)
    return {
        "vocab_size": 256,
        "hidden_size": 256,
        "head_dim": 32,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_hidden_layers": num_hidden_layers,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "final_logit_softcapping": 20.0,
        "qk_scale_factor": 5.4730064863875,
        "output_multiplier": 0.125,
        "residual_gate_temperature": 0.3,
        "sliding_window": 128,
        "layer_types": layer_types,
        "layer_rope_theta": [
            0.0 if layer_type == FULL_ATTENTION else 500000.0
            for layer_type in layer_types
        ],
        "mlp_layer_types": ["sparse"] * num_hidden_layers,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "moe_hidden_size": 128,
        "moe_intermediate_size": 64,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 0,
        "routed_scaling_factor": 1.0,
    }


def _vision_config(num_hidden_layers: int, hidden_size: int) -> dict:
    layer_types = [WINDOW_ATTENTION] * num_hidden_layers
    for layer_id in range(3, num_hidden_layers, 4):
        layer_types[layer_id] = VISION_FULL_ATTENTION
    layer_types[-1] = VISION_FULL_ATTENTION
    return {
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "layer_types": layer_types,
        "layer_norm_eps": 1e-5,
        "merge_size": 2,
        "patch_size": 2,
        "patch_temporal": 2,
        "pos_emb_height": 2,
        "pos_emb_width": 2,
        "max_position_embeddings": 4,
        "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"},
        "hidden_act": "gelu",
    }


def _audio_config(hidden_size: int) -> dict:
    return {
        "conv_kernel_size": 7,
        "depths": [1, 1, 1, 1],
        "hidden_act": "gelu",
        "hidden_sizes": [8, 16, 32, 64],
        "mlp_ratio": 4.0,
        "num_hidden_layers": 4,
        "out_hidden_size": hidden_size,
        "patch_sizes": [16, 6, 5, 4],
        "rms_norm_eps": 1e-6,
    }


def _config(num_hidden_layers: int) -> MuseSparkConfig:
    vision_hidden_size = 32
    return MuseSparkConfig(
        text_config=_text_config(num_hidden_layers),
        vision_config=_vision_config(1, vision_hidden_size),
        audio_config=_audio_config(256),
        image_token_id=200,
        video_token_id=201,
        audio_token_id=202,
        out_hidden_size=vision_hidden_size * 4,
        projector_hidden_size=64,
        projector_hidden_act="gelu",
    )


def _tiny_config() -> MuseSparkConfig:
    return _config(1)


def _single_rank_mapping() -> Mapping:
    return Mapping(
        rank=0,
        world_size=1,
        attn_tp_size=1,
        attn_kvp_size=1,
        attn_qcp_size=1,
        attn_dp_size=1,
        dense_tp_size=1,
        dense_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        moe_dp_size=1,
        vision_tp_size=1,
        vision_dp_size=1,
        linear_attn_tp_size=1,
        pp_size=1,
        pp_layer_partition=None,
        nprocs_per_node=1,
        nnodes=1,
        base_gpu_id=0,
        gpu_id_step=1,
    )


def _tiny_model() -> MuseSparkForConditionalGeneration:
    with torch.device("cuda"):
        return MuseSparkForConditionalGeneration(
            config=_tiny_config(),
            mapping=_single_rank_mapping(),
            quant_config=None,
            is_multimodal_active=True,
            mm_attention_backend="triton_attn",
        )


def _forward_context(mode: str, rows: int) -> "ForwardContext":
    """A one-request ForwardContext of ``rows`` rows in ``mode`` (DECODE or
    EXTEND); the attention backend and KV pool are left to the test."""
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    decode = mode == "DECODE"
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=rows if decode else 1,
        num_extends=0 if decode else 1,
        input_num_tokens=rows,
        forward_mode=ForwardMode[mode],
        output_layout=ForwardOutputLayout(
            0 if decode else 1, 0 if decode else 1, rows if decode else 0, 1
        ),
    )


def _kernel_test_utils():
    """``tokenspeed-kernel/test/utils.py``, which this test tree cannot import
    by name."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    return helpers


def _stub(cls: type) -> torch.nn.Module:
    instance = cls.__new__(cls)
    torch.nn.Module.__init__(instance)
    return instance


def _rmsnorm(values: torch.Tensor, eps: float) -> torch.Tensor:
    return values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)


def test_muse_spark_architecture_is_multimodal() -> None:
    assert is_multimodal_model(["MuseSparkForConditionalGeneration"])


def test_muse_spark_architecture_is_an_audio_model() -> None:
    assert is_audio_model(["MuseSparkForConditionalGeneration"])


def test_muse_spark_config_groups_the_attention_pattern_into_caches() -> None:
    config = _config(62)
    s, f = SLIDING_ATTENTION, FULL_ATTENTION
    assert config.layer_types[:6] == [s, f, s, s, s, f]
    assert config.sliding_window[:6] == (128, None, 128, 128, 128, None)
    uses_rope = [config.uses_rope(i) for i in range(6)]
    assert uses_rope == [layer_type == s for layer_type in config.layer_types[:6]]
    windows = config.sliding_window
    group_ids = layer_group_ids(
        layer_types=config.cache_layer_types, sliding_window_tokens=windows
    )
    assert group_ids[:6] == [f"{s}_0", f, f"{s}_1", f"{s}_2", f"{s}_0", f]
    counts = {g: group_ids.count(g) for g in set(group_ids)}
    assert counts == {f: 16, f"{s}_0": 16, f"{s}_1": 15, f"{s}_2": 15}
    slab = hybrid_slab_group_size(
        config.cache_layer_types, sliding_window_tokens=windows
    )
    assert slab == 16
    assert config.architectures == ["MuseSparkForConditionalGeneration"]
    assert config.model_type == "muse_spark"
    assert (config.num_local_experts, config.num_experts_per_tok) == (4, 2)
    assert config.moe_intermediate_size == 64
    assert config.final_logit_softcapping == 20.0
    assert config.output_multiplier == 0.125


@dataclass
class _ModelMetadata:
    # No checkpoint: the layer count, and the draft's window labels.
    num_attention_layers: int
    hf_config: PretrainedConfig | None = None


@dataclass
class _LaunchMetadata:
    # The server arguments the recipe reads: no limit, no offload.
    disaggregation_mode: str
    enable_prefix_caching: bool
    max_total_tokens: int | None = None
    kv_offload_config: None = None
    chunked_prefill_size: int = 64


def _mha_attn_config(
    *, kv_heads, head_dim, kv_dtype, layer_types, windows, draft
) -> AttnConfig:
    return AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_dtype,
        kv_cache_quant_method="none",
        kernel_page_size=64,
        context_len=4096,
        max_bs=1,
        max_resident_requests=1,
        is_draft=draft,
        draft_block_decode=draft,
        components=(
            MHAConfig(
                backend_name="triton",
                num_attention_heads=8 * kv_heads,
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                attn_tp_size=1,
                cache_layer_types=layer_types,
                sliding_window_tokens=windows,
            ),
        ),
    )


def _dflash_draft_attn_config(num_layers: int) -> AttnConfig:
    """A Muse Spark DFlash block draft's attention: two 128-wide BF16 KV
    heads per layer, labelled full-history (resolve_cache_layer_types)."""
    return _mha_attn_config(
        kv_heads=2,
        head_dim=128,
        kv_dtype=torch.bfloat16,
        layer_types=(FULL_ATTENTION,) * num_layers,
        windows=None,
        draft=True,
    )


def _muse_recipe(*, draft_layer_types: list[str]) -> OrdinaryRecipe:
    """The ordinary MHA recipe over the Muse Spark attention pattern at TP4:
    four 64-wide FP8 KV heads per rank, and a five-layer DFlash block draft
    with two 128-wide BF16 KV heads."""
    config = _config(62)
    draft_layers = len(draft_layer_types)
    return OrdinaryRecipe(
        family="mha",
        server_args=_LaunchMetadata(
            disaggregation_mode="null", enable_prefix_caching=True
        ),
        model_config=_ModelMetadata(62),
        attn_config=_mha_attn_config(
            kv_heads=4,
            head_dim=64,
            kv_dtype=torch.float8_e4m3fn,
            layer_types=tuple(config.cache_layer_types),
            windows=config.sliding_window,
            draft=False,
        ),
        draft_model_config=_ModelMetadata(
            draft_layers,
            PretrainedConfig(layer_types=draft_layer_types, sliding_window=2048),
        ),
        draft_attn_config=_dflash_draft_attn_config(draft_layers),
        cache_budget_bytes=1 << 30,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )


def _agree_on_capacity(limit: int, error: str | None) -> int:
    """A single rank's capacity agreement: no error, the limit as is."""
    assert error is None, error
    return limit


def _block_bytes(recipe: OrdinaryRecipe) -> dict[str, int]:
    """Bytes each cache group's 64-token block holds."""
    assert recipe.prefix_granularity == 64
    return {
        spec.group_id: sum(field.payload_bytes for field in fields)
        for spec, fields in recipe.groups()
    }


def test_a_sliding_dflash_draft_keeps_its_window_in_a_group_of_its_own() -> None:
    """A block draft whose every layer slides keeps its K/V pages in a
    window group of its own, so the target's full-attention block carries
    only target layers."""
    recipe = _muse_recipe(draft_layer_types=[SLIDING_ATTENTION] * 5)
    assert recipe.group_ids[62:] == (DRAFT_SLIDING_ATTENTION,) * 5
    window = next(
        spec for spec, _ in recipe.groups() if spec.group_id == DRAFT_SLIDING_ATTENTION
    )
    assert window.attn_kind == "sliding_window"
    # hf sliding_window 2048: the window and the row reading it.
    assert window.sliding_window_tokens == 2048
    block_bytes = _block_bytes(recipe)
    # 16 full layers x K and V x 4 heads x 64 x fp8 per token.
    assert block_bytes[FULL_ATTENTION] == 524_288
    # 5 draft layers x K and V x 2 heads x 128 x bf16 per token.
    assert block_bytes[DRAFT_SLIDING_ATTENTION] == 327_680
    # The target's sliding groups keep their own ids and window.
    assert set(block_bytes) == {
        FULL_ATTENTION,
        DRAFT_SLIDING_ATTENTION,
        f"{SLIDING_ATTENTION}_0",
        f"{SLIDING_ATTENTION}_1",
        f"{SLIDING_ATTENTION}_2",
    }


def test_a_sliding_dflash_draft_packs_into_planes_of_its_own() -> None:
    """The draft's 32 KiB pages cannot share a plane with the target's
    16 KiB pages: each group gets one page stride per plane, and the kernels
    walk pages by the payload size."""
    recipe = _muse_recipe(draft_layer_types=[SLIDING_ATTENTION] * 5)
    setup = recipe.setup_for_layers(
        resident_cache_window=(0, len(recipe.layer_types)),
        synchronize_capacity=_agree_on_capacity,
    )
    plan = setup.spec.memory_plan
    draft_planes = {
        field.plane_id
        for field in plan.fields
        if field.group_id == DRAFT_SLIDING_ATTENTION
    }
    target_planes = {
        field.plane_id
        for field in plan.fields
        if field.group_id != DRAFT_SLIDING_ATTENTION
    }
    assert len(draft_planes) == 10
    assert not draft_planes & target_planes
    for field in plan.fields:
        assert field.page_stride_bytes == (
            32_768 if field.group_id == DRAFT_SLIDING_ATTENTION else 16_384
        )


def test_kvp_leaves_a_sliding_draft_window_group_unsharded() -> None:
    """Under KVP an MLA target's groups are page-sharded, but the draft's
    window group stays whole: PD cannot transfer the draft's K/V head rows
    out of a page-sharded group."""
    target = AttnConfig(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        kernel_page_size=64,
        context_len=4096,
        max_bs=1,
        max_resident_requests=1,
        kvp_size=2,
        kvp_rank=0,
        kvp_group=(0, 1),
        components=(
            MLAConfig(
                backend_name="mla",
                num_attention_heads=1,
                num_kv_heads=1,
                head_dim=8,
                attn_tp_size=1,
                kv_lora_rank=4,
                qk_nope_head_dim=2,
                qk_rope_head_dim=2,
                v_head_dim=4,
                scaling=1.0,
                kv_cache_dim=6,
            ),
        ),
    )
    recipe = OrdinaryRecipe(
        family="mla",
        server_args=_LaunchMetadata(
            disaggregation_mode="null", enable_prefix_caching=True
        ),
        model_config=_ModelMetadata(2),
        attn_config=target,
        draft_model_config=_ModelMetadata(
            5,
            PretrainedConfig(layer_types=[SLIDING_ATTENTION] * 5, sliding_window=2048),
        ),
        draft_attn_config=_dflash_draft_attn_config(5),
        cache_budget_bytes=1 << 30,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )
    shard_counts = {spec.group_id: spec.shard_count for spec, _ in recipe.groups()}
    assert shard_counts == {FULL_ATTENTION: 2, DRAFT_SLIDING_ATTENTION: 1}


def test_a_dflash_draft_with_a_full_layer_stays_in_the_full_attention_group() -> None:
    recipe = _muse_recipe(draft_layer_types=[SLIDING_ATTENTION] * 4 + [FULL_ATTENTION])
    assert recipe.group_ids[62:] == (FULL_ATTENTION,) * 5
    block_bytes = _block_bytes(recipe)
    assert DRAFT_SLIDING_ATTENTION not in block_bytes
    assert block_bytes[FULL_ATTENTION] == 524_288 + 327_680


def test_config_rejects_a_rope_schedule_the_windows_contradict() -> None:
    text = _text_config(8)
    text["layer_rope_theta"][3] = 500000.0
    with pytest.raises(ValueError, match="RoPE base"):
        MuseSparkConfig(
            text_config=text,
            vision_config=_vision_config(1, 32),
            audio_config=_audio_config(256),
            image_token_id=200,
            video_token_id=201,
            audio_token_id=202,
            out_hidden_size=128,
            projector_hidden_size=64,
            projector_hidden_act="gelu",
        )


class _AddLayer(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value
        self.input_layernorm = f"norm{value}"
        self.comm_manager = SimpleNamespace(
            gather_residual=lambda rows, ctx: rows,
            needs_pre_attn_all_gather=lambda: False,
            gather_final_residual=lambda rows, ctx: rows,
            needs_final_all_gather=lambda: False,
        )

    def forward(
        self,
        positions,
        hidden_states,
        ctx,
        attention_input,
        attention_input_fp8,
        next_input_layernorm,
        owned_global_rows,
    ):
        self.received_attention_input = attention_input
        self.received_attention_input_fp8 = attention_input_fp8
        self.received_next_norm = next_input_layernorm
        # Emit markers the model must hand to the next layer untouched.
        return (
            hidden_states + self.value,
            hidden_states * self.value,
            (hidden_states - self.value, hidden_states[:, 0]),
        )


def test_forward_threads_attention_input_rows_between_layers() -> None:
    model = _stub(MuseSparkForConditionalGeneration.model_cls)
    model.layers = torch.nn.ModuleList(_AddLayer(float(i + 1)) for i in range(3))
    model.monokernel_state = None
    hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    model._embed_hidden = lambda input_ids, input_embeds: input_embeds
    model.embed_tokens = SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16))
    model.norm = lambda value, out_dtype: -value.to(out_dtype)
    model.layers_to_capture = []
    ctx = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
    out, aux = model.forward(torch.tensor([0, 1]), torch.tensor([0, 1]), ctx, hidden)
    assert aux is None
    torch.testing.assert_close(out, -(hidden + 1.0 + 2.0 + 3.0).to(torch.bfloat16))
    # The first layer normalizes for itself; later ones reuse the previous boundary's rows.
    assert model.layers[0].received_attention_input is None
    torch.testing.assert_close(model.layers[1].received_attention_input, hidden * 1.0)
    torch.testing.assert_close(
        model.layers[2].received_attention_input, (hidden + 1.0) * 2.0
    )
    # So do the FP8 copies of those rows.
    assert model.layers[0].received_attention_input_fp8 is None
    rows, scales = model.layers[2].received_attention_input_fp8
    torch.testing.assert_close(rows, hidden + 1.0 - 2.0)
    torch.testing.assert_close(scales, (hidden + 1.0)[:, 0])
    # Each boundary gets the next layer's input norm; the last layer gets none.
    assert [layer.received_next_norm for layer in model.layers] == [
        "norm2.0",
        "norm3.0",
        None,
    ]


class _CaptureSink:
    def __init__(self) -> None:
        self.captures: list[tuple[int, torch.Tensor]] = []

    def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
        self.captures.append((capture_idx, hidden))


def _tapping_model(taps: list[int], with_sink: bool = True):
    """Three constant-adding layers and a draft capturing the layers in ``taps``."""
    model = _stub(MuseSparkForConditionalGeneration.model_cls)
    model.config = SimpleNamespace(decode_monokernel=False)
    model.layers = torch.nn.ModuleList(_AddLayer(float(i + 1)) for i in range(3))
    model.monokernel_state = None
    model._embed_hidden = lambda input_ids, input_embeds: input_embeds
    model.embed_tokens = SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16))
    model.norm = lambda value, out_dtype: -value.to(out_dtype)
    causal_lm = _stub(MuseSparkForConditionalGeneration)
    causal_lm.model = model
    causal_lm.set_dflash_layers_to_capture(taps)
    sink = _CaptureSink()
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        target_capture_sink=sink if with_sink else None,
    )
    return model, sink, ctx


@pytest.mark.parametrize("with_sink", [False, True])
def test_forward_taps_the_residual_stream_after_each_draft_target_layer(
    with_sink,
) -> None:
    # A draft names layer outputs; the last layer's output is the final stream.
    model, sink, ctx = _tapping_model([2, 0], with_sink)
    hidden = (torch.arange(6, dtype=torch.float32).reshape(2, 3) + 1 / 3) * 100

    out, aux = model.forward(torch.tensor([0, 1]), torch.tensor([0, 1]), ctx, hidden)

    after_layer_0 = hidden + 1.0
    final_stream = hidden + 1.0 + 2.0 + 3.0
    if not with_sink:
        # The collected taps are rounded to the model dtype.
        after_layer_0 = after_layer_0.to(torch.bfloat16)
        final_stream = final_stream.to(torch.bfloat16)
    assert len(aux) == 2
    torch.testing.assert_close(aux[0], after_layer_0, rtol=0, atol=0)
    # The final capture is the stream before the output norm.
    torch.testing.assert_close(aux[1], final_stream, rtol=0, atol=0)
    torch.testing.assert_close(out, -final_stream.to(torch.bfloat16))
    if not with_sink:
        assert sink.captures == []
        return
    # The sink receives each FP32 capture in draft order as soon as it is
    # produced, and rounds what it keeps itself.
    assert [index for index, _ in sink.captures] == [0, 1]
    assert sink.captures[0][1] is aux[0] and sink.captures[1][1] is aux[1]


class _StepState(MonokernelState):
    """A monokernel state that records the model's calls; its launches
    store the taps when ``stores_taps``."""

    def __init__(self, stores_taps: bool, taps: torch.Tensor | None) -> None:
        super().__init__(torch.zeros(0, dtype=torch.int64))
        self.stores_taps = stores_taps
        self.taps = taps
        self.calls: list[str] = []

    def start_step(self) -> None:
        super().start_step()
        self.calls.append("start")

    def finish_step(self) -> torch.Tensor | None:
        self.calls.append("finish")
        return super().finish_step()

    def claim_taps(self, rows, ctx) -> bool:
        self.calls.append("claim_taps")
        return self.stores_taps

    def tap_rows(self, rows: int) -> torch.Tensor:
        return self.taps[:rows]


def test_a_monokernel_step_brackets_the_layers_and_keeps_the_regular_capture() -> None:
    # With a capture sink, the launches do not store the taps: the model
    # captures the rows the layer before the tap returned, as without
    # monokernels, between start_step and finish_step.
    model, sink, ctx = _tapping_model([0])  # taps the stream entering layer 1
    state = _StepState(stores_taps=False, taps=None)
    model.monokernel_state = state
    hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    model.forward(torch.tensor([0, 1]), torch.tensor([0, 1]), ctx, hidden)

    assert state.calls == ["start", "claim_taps", "finish"]
    # A sink gets full rows unrounded (it rounds as it copies).
    torch.testing.assert_close(sink.captures[0][1], hidden + 1.0, rtol=0, atol=0)


def test_taps_the_launches_store_replace_the_models_captures() -> None:
    model, sink, ctx = _tapping_model([0], with_sink=False)
    stored = torch.full((2, 3), 7.0, dtype=torch.bfloat16)
    model.monokernel_state = _StepState(stores_taps=True, taps=stored)
    hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    _, aux = model.forward(torch.tensor([0, 1]), torch.tensor([0, 1]), ctx, hidden)

    assert len(aux) == 1 and aux[0] is not None
    torch.testing.assert_close(aux[0], stored, rtol=0, atol=0)


def test_idle_forward_taps_nothing() -> None:
    model, sink, _ = _tapping_model([0, 2])
    idle = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: True),
        target_capture_sink=sink,
    )
    rows = torch.empty(0, 3)

    _, aux = model.forward(torch.empty(0), torch.empty(0), idle, rows)

    # Like the base model: an idle forward passes the draft no partial captures.
    assert aux is None
    assert sink.captures == []


class _IdentityNorm:
    weight = torch.empty(0, dtype=torch.bfloat16)

    def __call__(self, values: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return values.to(out_dtype)


class _TwoRankGather:
    """Rank 0 of two; the peer's owned rows are this rank's plus 100."""

    def all_gather_owned_rows(
        self,
        rows: torch.Tensor,
        global_rows: int,
        producer_writes_through: bool,
        *,
        exit_wait: bool,
    ) -> torch.Tensor:
        return torch.cat((rows, rows + 100))[:global_rows]

    def all_gather_owned_stream_bf16(
        self, stream: torch.Tensor, global_rows: int
    ) -> torch.Tensor:
        assert stream.dtype == torch.float32
        return self.all_gather_owned_rows(
            stream.bfloat16(), global_rows, False, exit_wait=True
        )


def test_owned_row_taps_gather_full_rows() -> None:
    model, sink, ctx = _tapping_model([0])
    model.layers[0].input_layernorm = _IdentityNorm()
    model.mapping = SimpleNamespace(attn=SimpleNamespace(tp_size=2, tp_rank=0))
    model._can_use_owned_rows = lambda rows, ctx: True
    model.iris_state = _TwoRankGather()
    hidden = torch.arange(12, dtype=torch.float32).reshape(4, 3)

    _, aux = model.forward(torch.arange(4), torch.arange(4), ctx, hidden)

    # Rank 0 owns rows 0-1; the capture holds every row, not just the owned ones.
    owned = (hidden[:2] + 1.0).to(torch.bfloat16)
    torch.testing.assert_close(aux[0], torch.cat((owned, owned + 100)), rtol=0, atol=0)
    assert sink.captures[0][1] is aux[0]


@requires_gpu
def test_muse_mxfp4_honors_quark_expert_exclusions(
    bf16_default_dtype,
) -> None:
    quant_config = Mxfp4Config(
        ignored_layers=["model.layers.0.mlp.experts"],
        is_checkpoint_mxfp4_serialized=True,
        is_w4a8_fp8=False,
        use_dynamic_mxfp4_activations=True,
        quant_method="quark",
    )
    with torch.device("cuda"):
        kept = MuseSparkMoE(
            config=_tiny_config(),
            mapping=_single_rank_mapping(),
            quant_config=quant_config,
            layer_id=0,
            prefix="model.layers.0.mlp",
            alt_stream=None,
        )
        quantized = MuseSparkMoE(
            config=_tiny_config(),
            mapping=_single_rank_mapping(),
            quant_config=quant_config,
            layer_id=1,
            prefix="model.layers.1.mlp",
            alt_stream=None,
        )

    assert kept.quantized_experts is False
    assert kept.expert_quant_kind == "unquant"
    assert kept.experts.w13_weight.dtype == torch.bfloat16
    assert kept.experts.supports_deferred_finalize is True
    assert quantized.quantized_experts is True
    assert quantized.expert_quant_kind == "mxfp4"
    assert quantized.experts.w13_weight.dtype == torch.uint8
    assert quantized.experts.plan["solution"] == "triton"
    assert quantized.experts.supports_deferred_finalize is True
    assert quantized.experts.deferred_output_is_token_order is False


@requires_gpu
def test_muse_spark_moe_matches_torch_reference(bf16_default_dtype) -> None:
    with torch.device("cuda"):
        module_ = MuseSparkMoE(
            config=_tiny_config(),
            mapping=_single_rank_mapping(),
            quant_config=None,
            layer_id=0,
            prefix="mlp",
            alt_stream=None,
        )
    torch.manual_seed(21)
    for parameter in module_.parameters():
        parameter.data.normal_(mean=0.0, std=0.02)
    # The planned expert kernel may repack its weights; keep the loaded layout.
    w13 = module_.experts.w13_weight.detach().clone()
    w2 = module_.experts.w2_weight.detach().clone()
    module_.experts.process_weights_after_loading(module_.experts)
    module_.gate.process_weights_after_loading(module_.gate)
    hidden = torch.randn(5, 256, dtype=torch.bfloat16, device="cuda")
    router_input = hidden.float()
    output, sentinel = module_(
        hidden,
        router_input,
        hidden.shape[0],
        hidden.shape[0],
        None,
        project=True,
        payload="bf16",
        exit_wait=True,
        decode=True,
    )
    assert sentinel is None

    logits = router_input @ module_.gate.weight
    logits *= module_.gate.multiplier
    scores = logits.sigmoid()
    ids = torch.topk(
        scores + module_.gate.e_score_correction_bias, 2, dim=-1, sorted=False
    ).indices
    route_weights = scores.gather(1, ids)
    route_weights /= route_weights.sum(dim=-1, keepdim=True)
    compressed = (hidden.float() @ module_.pre_expert_proj.weight.float().T).to(
        torch.bfloat16
    )
    # The Triton suite pins the norm; a one-ulp difference would dominate here.
    compressed = module_.pre_expert_norm(compressed, compressed.dtype)
    routes = torch.zeros(5, 2, 128, dtype=torch.bfloat16, device="cuda")
    for token in range(5):
        for slot in range(2):
            expert = int(ids[token, slot].item())
            gate_up = compressed[token].float() @ w13[expert].float().T
            gate, up = gate_up.chunk(2)
            activated = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            routes[token, slot] = (activated.float() @ w2[expert].float().T).to(
                torch.bfloat16
            )
    scaled_routes = routes.float() * (module_.post_expert_norm.weight + 1.0).float()
    normalized_routes = _rmsnorm(scaled_routes, module_.post_expert_norm.eps)
    combined = (normalized_routes * route_weights[..., None]).sum(dim=1)
    reference = (
        combined.to(torch.bfloat16).float() @ module_.post_expert_proj.weight.float().T
    ).to(torch.bfloat16)
    torch.testing.assert_close(output, reference, atol=5e-2, rtol=5e-2)


def test_tensor_parallel_expert_shards_reconstruct_full_routes() -> None:
    generator = torch.Generator().manual_seed(173)
    hidden, intermediate, experts, ranks = 32, 64, 3, 8
    x = torch.randn(5, hidden, dtype=torch.float64, generator=generator)
    w13 = torch.randn(
        experts, 2 * intermediate, hidden, dtype=torch.float64, generator=generator
    )
    w2 = torch.randn(
        experts, hidden, intermediate, dtype=torch.float64, generator=generator
    )
    gate, up = torch.einsum("mh,eih->mei", x, w13).chunk(2, dim=-1)
    expected = torch.einsum("mei,ehi->meh", torch.nn.functional.silu(gate) * up, w2)
    actual = torch.zeros_like(expected)
    for rank in range(ranks):
        local_w13 = torch.empty(experts, 2 * intermediate // ranks, hidden)
        local_w2 = torch.empty(experts, hidden, intermediate // ranks)
        gate_up = shard_expert_projection(
            w13, local_w13, rank, ranks, gate_up=True, fused_gate_up=True
        )
        down = shard_expert_projection(
            w2, local_w2, rank, ranks, gate_up=False, fused_gate_up=False
        )
        gate, up = torch.einsum("mh,eih->mei", x, gate_up).chunk(2, dim=-1)
        actual += torch.einsum(
            "mei,ehi->meh", torch.nn.functional.silu(gate) * up, down
        )
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@requires_gpu
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "mxfp4"])
def test_tensor_parallel_checkpoint_loading_preserves_gate_up_pairing(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch, quantized: bool
) -> None:
    # Weight loading needs no active collective; only its absent process group
    # is substituted. The real model and its parameter buffers are constructed.
    monkeypatch.setattr(
        module.process_group_manager, "get_device_process_group", lambda group: None
    )
    rank, ranks, intermediate = 7, 8, 4096
    config = _tiny_config()
    config.moe_intermediate_size = intermediate
    mapping = Mapping(
        rank=rank,
        world_size=ranks,
        attn_tp_size=ranks,
        attn_dp_size=1,
        dense_tp_size=ranks,
        dense_dp_size=1,
        moe_tp_size=ranks,
        moe_ep_size=1,
        moe_dp_size=1,
        vision_tp_size=1,
        vision_dp_size=ranks,
        linear_attn_tp_size=ranks,
        pp_size=1,
        pp_layer_partition=None,
        nprocs_per_node=ranks,
        nnodes=1,
        base_gpu_id=0,
        gpu_id_step=1,
    )
    quant_config = (
        Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True,
            use_dynamic_mxfp4_activations=True,
        )
        if quantized
        else None
    )
    with torch.device("cuda"):
        model = MuseSparkForConditionalGeneration(
            config,
            mapping,
            quant_config,
            is_multimodal_active=False,
            mm_attention_backend=None,
        )
    moe = model.model.layers[0].mlp
    if quantized and current_platform().is_cdna4:
        assert (
            moe.experts.plan["apply_kernel_name"]
            == "gluon_mxfp4_a4w4_ep_deferred_precomputed_moe_apply"
        )
        assert moe.experts.deferred_output_is_token_order is True
    local_intermediate = intermediate // ranks
    weight_divisor = 2 if quantized else 1
    specifications = [
        ("gate_up_proj", "w13_weight", (4, 2 * intermediate, 128 // weight_divisor)),
        ("down_proj", "w2_weight", (4, 128, intermediate // weight_divisor)),
    ]
    if quantized:
        specifications += [
            ("gate_up_proj_scale", "w13_weight_scale", (4, 2 * intermediate, 4)),
            ("down_proj_scale", "w2_weight_scale", (4, 128, intermediate // 32)),
        ]
    checkpoint, expected_shards = {}, {}
    for source_name, parameter_name, shape in specifications:
        values = torch.arange(math.prod(shape), device="cuda").remainder(97)
        values = values.to(torch.uint8 if quantized else torch.bfloat16).reshape(shape)
        checkpoint[parameter_name] = values
        model.load_weights(
            [(f"model.language_model.layers.0.mlp.experts.{source_name}", values)]
        )
        parameter = dict(moe.experts.named_parameters())[parameter_name]
        if parameter_name.startswith("w13"):
            gate, up = values.chunk(2, dim=1)
            expected = torch.cat(
                (
                    gate[
                        :, rank * local_intermediate : (rank + 1) * local_intermediate
                    ],
                    up[:, rank * local_intermediate : (rank + 1) * local_intermediate],
                ),
                dim=1,
            )
        else:
            columns = shape[-1] // ranks
            expected = values[:, :, rank * columns : (rank + 1) * columns]
        expected_shards[parameter_name] = expected.clone()
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0)

    # Quark's separate expert projections must reload the same shards as the
    # fused checkpoint, including byte-packed columns and E8M0 block scales.
    updates = []
    for parameter_name, values in checkpoint.items():
        kind = "weight_scale" if parameter_name.endswith("_scale") else "weight"
        values = values + 1
        checkpoint[parameter_name] = values
        for expert in range(4):
            if parameter_name.startswith("w13"):
                gate, up = values[expert].chunk(2, dim=0)
                projections = (("gate_proj", gate), ("up_proj", up))
            else:
                projections = (("down_proj", values[expert]),)
            updates.extend(
                (
                    f"model.language_model.layers.0.mlp.experts.{expert}.{projection}.{kind}",
                    tensor,
                )
                for projection, tensor in projections
            )
    model.load_weights(updates)
    for parameter_name, expected in expected_shards.items():
        parameter = dict(moe.experts.named_parameters())[parameter_name]
        torch.testing.assert_close(parameter, expected + 1, atol=0, rtol=0)


@requires_gpu
def test_muse_spark_checkpoint_names_load_into_runtime_layout(
    bf16_default_dtype,
) -> None:
    model = _tiny_model()
    expert_config = model.get_model_config_for_expert_location(model.config)
    assert (expert_config.num_layers, expert_config.num_logical_experts) == (1, 4)

    def full(shape: tuple[int, ...], value: float) -> torch.Tensor:
        return torch.full(shape, value, dtype=torch.bfloat16, device="cuda")

    # q and k vary along the row axis so the rotary pair restore is observable.
    q = (
        torch.arange(256, dtype=torch.bfloat16, device="cuda")
        .unsqueeze(1)
        .expand(256, 256)
        .contiguous()
    )
    k = (
        torch.arange(64, dtype=torch.bfloat16, device="cuda")
        .unsqueeze(1)
        .expand(64, 256)
        .contiguous()
    )
    v, o_gate = full((64, 256), 3.0), full((256, 256), 4.0)
    router = torch.arange(1024, dtype=torch.float32, device="cuda").view(4, 256)
    gate = torch.arange(256, dtype=torch.bfloat16, device="cuda")
    input_norm = torch.arange(256, dtype=torch.bfloat16, device="cuda") + 0.5
    w13 = torch.randn(4, 128, 128, dtype=torch.bfloat16, device="cuda")
    post_expert_norm = torch.arange(128, dtype=torch.bfloat16, device="cuda")
    vision_q, vision_k, vision_v = (
        full((32, 32), 4.0),
        full((32, 32), 5.0),
        full((32, 32), 6.0),
    )
    vision_projection = full((256, 64), 7.0)
    audio_conv = full((8, 1, 7), 8.0)
    model.load_weights(
        (
            ("model.language_model.layers.0.self_attn.q_proj.weight", q),
            ("model.language_model.layers.0.self_attn.k_proj.weight", k),
            ("model.language_model.layers.0.self_attn.v_proj.weight", v),
            ("model.language_model.layers.0.self_attn.gate_proj.weight", o_gate),
            ("model.language_model.layers.0.input_layernorm.weight", input_norm),
            ("model.language_model.layers.0.post_attention_residual_gate.gate", gate),
            ("model.language_model.layers.0.mlp.gate.weight", router),
            ("model.language_model.layers.0.mlp.experts.gate_up_proj", w13),
            (
                "model.language_model.layers.0.mlp.experts.post_expert_norm.weight",
                post_expert_norm,
            ),
            ("model.vision_tower.layers.0.attn.q_proj.weight", vision_q),
            ("model.vision_tower.layers.0.attn.k_proj.weight", vision_k),
            ("model.vision_tower.layers.0.attn.v_proj.weight", vision_v),
            ("model.vision_projection.weight", vision_projection),
            ("model.audio_tower.layers.0.conv_blocks.0.conv.weight", audio_conv),
        )
    )
    layer = model.model.layers[0]
    packed = layer.self_attn.qkv_proj.weight
    assert packed.shape[0] == 256 + 64 + 64 + 256
    assert torch.equal(
        packed,
        torch.cat(
            [restore_rotary_pairs(q, 32), restore_rotary_pairs(k, 32), v, o_gate]
        ),
    )
    assert not torch.equal(packed[:256], q)
    assert torch.equal(layer.input_layernorm.weight, input_norm)
    assert not hasattr(layer.self_attn, "gate_proj")
    assert torch.equal(layer.post_attention_residual_gate.gate, gate)
    # The router reads FP32 rows through a transposed weight.
    assert torch.equal(layer.mlp.gate.weight, router.T)
    assert torch.equal(layer.mlp.experts.w13_weight, w13)
    assert torch.equal(layer.mlp.post_expert_norm.weight, post_expert_norm)
    vision_qkv = model.vision_tower.layers[0].attn.qkv_proj.weight
    # Muse's rotary table is real-valued; the packed complex fast path must stay off.
    assert not model.vision_tower.layers[0].attn._use_packed_qkv_complex_rotary
    assert torch.equal(vision_qkv, torch.cat([vision_q, vision_k, vision_v]))
    assert torch.equal(model.vision_projection.weight, vision_projection)
    assert torch.equal(
        model.audio_tower.layers[0].conv_blocks[0].conv.weight, audio_conv
    )


def test_every_checkpoint_tensor_resolves_to_one_parameter_name() -> None:
    """Packed projections keep their shard; every other tensor maps one to one."""
    assert resolve_parameter_name("lm_head.weight") == ("lm_head.weight", None)
    assert resolve_parameter_name("model.language_model.embed_tokens.weight") == (
        "model.embed_tokens.weight",
        None,
    )
    assert resolve_parameter_name(
        "model.language_model.layers.7.self_attn.v_proj.weight"
    ) == ("model.layers.7.self_attn.qkv_proj.weight", "v")
    assert resolve_parameter_name(
        "model.language_model.layers.7.mlp.experts.down_proj_weight_scale_2"
    ) == ("model.layers.7.mlp.experts.w2_weight_scale_2", None)
    assert resolve_parameter_name(
        "model.language_model.layers.7.mlp.experts.post_expert_norm.weight"
    ) == ("model.layers.7.mlp.post_expert_norm.weight", None)
    assert resolve_parameter_name("model.vision_adapter.fc1.weight") == (
        "vision_tower.adapter.fc1.weight",
        None,
    )
    assert resolve_parameter_name("model.audio_tower.norm.weight") == (
        "audio_tower.norm.weight",
        None,
    )
    with pytest.raises(ValueError, match="no parameter"):
        resolve_parameter_name("model.language_model.layers.7.mlp.experts.up_proj")


def test_per_expert_tensors_resolve_to_their_fused_rows() -> None:
    """Quark's per-expert tensors fill one expert of the fused gate/up or down weight."""
    assert resolve_per_expert_tensor(
        "model.language_model.layers.7.mlp.experts.12.gate_proj.weight"
    ) == ("model.layers.7.mlp.experts.w13_weight", 12, 0)
    assert resolve_per_expert_tensor(
        "model.language_model.layers.7.mlp.experts.12.up_proj.weight_scale"
    ) == ("model.layers.7.mlp.experts.w13_weight_scale", 12, 1)
    assert resolve_per_expert_tensor(
        "model.language_model.layers.7.mlp.experts.3.down_proj.weight"
    ) == ("model.layers.7.mlp.experts.w2_weight", 3, None)
    assert (
        resolve_per_expert_tensor(
            "model.language_model.layers.7.mlp.experts.gate_up_proj"
        )
        is None
    )
    assert (
        resolve_per_expert_tensor(
            "model.language_model.layers.7.mlp.experts.post_expert_norm.weight"
        )
        is None
    )


def _quark_mxfp4_config(exclude: list[str]) -> Mxfp4Config:
    return Mxfp4Config.from_config(
        {
            "quant_method": "quark",
            "global_quant_config": {
                "weight": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "scale_format": "e8m0",
                    "is_dynamic": False,
                },
                "input_tensors": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "scale_format": "e8m0",
                    "is_dynamic": True,
                },
            },
            "exclude": exclude,
        }
    )


def test_quark_per_projection_exclusions_exclude_the_fused_modules() -> None:
    attention = ("q_proj", "k_proj", "v_proj", "gate_proj")
    quant_config = _quark_mxfp4_config(
        [
            f"model.language_model.layers.{layer}.self_attn.{projection}"
            for layer in range(2)
            for projection in attention
        ]
        + [
            f"model.language_model.layers.0.mlp.experts.{expert}.{projection}"
            for expert in range(2)
            for projection in ("gate_proj", "up_proj", "down_proj")
        ]
    )
    exclude_fully_excluded_fused_modules(
        quant_config, num_layers=2, num_experts=2, prefix="model"
    )
    added = set(quant_config.ignored_layers)
    assert {
        "model.layers.0.self_attn.qkv_proj",
        "model.layers.1.self_attn.qkv_proj",
        "model.layers.0.mlp.experts",
    } <= added
    assert "model.layers.1.mlp.experts" not in added


def test_quark_exclusions_reject_a_partially_excluded_fused_module() -> None:
    quant_config = _quark_mxfp4_config(
        ["model.language_model.layers.0.self_attn.q_proj"]
    )
    with pytest.raises(ValueError, match="only some projections"):
        exclude_fully_excluded_fused_modules(
            quant_config, num_layers=1, num_experts=2, prefix="model"
        )


@requires_gpu
def test_per_expert_checkpoint_tensors_load_into_the_fused_layout(
    bf16_default_dtype,
) -> None:
    model = _tiny_model()
    experts = model.model.layers[0].mlp.experts
    num_experts, fused_rows, hidden = experts.w13_weight.shape
    intermediate = fused_rows // 2
    torch.manual_seed(3)
    gates = torch.randn(num_experts, intermediate, hidden, device="cuda")
    ups = torch.randn(num_experts, intermediate, hidden, device="cuda")
    downs = torch.randn(num_experts, *experts.w2_weight.shape[1:], device="cuda")
    prefix = "model.language_model.layers.0.mlp.experts"
    model.load_weights(
        (name, tensor.to(torch.bfloat16))
        for expert in range(num_experts)
        for name, tensor in (
            (f"{prefix}.{expert}.gate_proj.weight", gates[expert]),
            (f"{prefix}.{expert}.up_proj.weight", ups[expert]),
            (f"{prefix}.{expert}.down_proj.weight", downs[expert]),
        )
    )
    assert torch.equal(
        experts.w13_weight, torch.cat([gates, ups], dim=1).to(torch.bfloat16)
    )
    assert torch.equal(experts.w2_weight, downs.to(torch.bfloat16))


@requires_gpu
def test_vision_tower_encodes_flat_image_patches_to_text_width(
    bf16_default_dtype,
) -> None:
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=torch.randn(4, 24, device="cuda"),
        model_specific_data={
            "image_grid_thw": torch.tensor([[1, 2, 2]], device="cuda")
        },
    )
    model = _tiny_model()
    # The parameters are allocated uninitialized; give them finite values.
    torch.manual_seed(0)
    for parameter in model.parameters():
        parameter.data.normal_(0.0, 0.02)
    output = model.get_vision_feature([item])
    assert output.shape == (1, 256) and output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()


def _random_vision_tower(config: dict) -> MuseSparkVisionTower:
    with torch.device("cuda"):
        tower = MuseSparkVisionTower(
            raw_config=config,
            out_hidden_size=4 * config["hidden_size"],
            projector_hidden_size=64,
            mapping=Mapping(rank=0, world_size=1),
            prefix="vision_tower",
            mm_attention_backend=None,
        )
    torch.manual_seed(0)
    for parameter in tower.parameters():
        parameter.data.normal_(0.0, 0.02)
    return tower


def _vision_item(modality: Modality, grid: list[int], scale: float = 1.0):
    patches = scale * torch.randn(math.prod(grid), 24, device="cuda").bfloat16()
    key = "image_grid_thw" if modality is Modality.IMAGE else "video_grid_thw"
    return MultimodalDataItem(
        modality=modality,
        feature=patches,
        model_specific_data={key: torch.tensor([grid])},
    )


@requires_gpu
@pytest.mark.parametrize("own_place", [False, True])
def test_vision_positions_interpolate_in_fp32(bf16_default_dtype, own_place) -> None:
    """The gateway sends BF16 pixels; the coordinates they are sampled at stay
    FP32, so only the interpolated embedding rounds to BF16. With
    ``use_ij_pos_encoding`` a patch reads its own place of the table, otherwise
    the patches read the places of the transposed grid in turn."""
    tower = _random_vision_tower(
        _vision_config(1, 32)
        | {
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "max_position_embeddings": 1024,
            "use_ij_pos_encoding": own_place,
        }
    )
    table = tower.patch_embedder.position_embedding_table.weight
    table.data.normal_()
    grid_h, grid_w = 34, 46
    embedded = []
    tower.patch_embedder.register_forward_hook(lambda *args: embedded.append(args[2]))
    with torch.inference_mode():
        tower([_vision_item(Modality.IMAGE, [1, grid_h, grid_w], scale=0.0)])

    def places(cells: int) -> list[float]:
        return [(2 * cell + 1) / cells - 1 for cell in range(cells)]

    down, along = places(grid_h), places(grid_w)
    if not own_place:
        down, along = along, down
    points = torch.tensor([(x, y) for y in down for x in along], dtype=torch.float64)
    expected = torch.nn.functional.grid_sample(
        table.double().reshape(1, 32, 32, 32).permute(0, 3, 1, 2),
        points.cuda()[None, None],
        align_corners=False,
    )[0, :, 0].T
    # Zero pixels embed to zero: what is left is the interpolated table.
    error = (embedded[0] - expected).abs().max()
    assert error < 2**-8 * expected.abs().max()


@requires_gpu
def test_vision_tower_averages_the_patches_of_videos_only(bf16_default_dtype) -> None:
    """``video_compression_ratio`` 4 averages 2 x 2 patches before the pixel
    shuffle, in an image's company too."""
    tower = _random_vision_tower(_vision_config(1, 32) | {"video_compression_ratio": 4})
    encoded, merged = [], []
    tower.ln_post.register_forward_hook(lambda *args: encoded.append(args[2]))
    tower.adapter.register_forward_pre_hook(lambda _, args: merged.append(args[0]))
    items = [
        _vision_item(Modality.IMAGE, [1, 8, 12]),
        _vision_item(Modality.VIDEO, [2, 8, 12]),
    ]
    with torch.inference_mode():
        rows = tower(items)

    grids = encoded[0].float().reshape(3, 8, 12, 32).permute(0, 3, 1, 2)
    functional = torch.nn.functional
    image = functional.pixel_unshuffle(grids[:1], 2)
    video = functional.pixel_unshuffle(functional.avg_pool2d(grids[1:], 2), 2)
    expected = [
        grid.flatten(2).transpose(1, 2).flatten(0, 1) for grid in (image, video)
    ]
    assert [len(part) for part in expected] == [24, 12]
    torch.testing.assert_close(merged[0], torch.cat(expected).bfloat16())
    assert rows.shape == (36, 64)

    with pytest.raises(ValueError, match="averages 2 by 2 patches"):
        tower([_vision_item(Modality.VIDEO, [1, 6, 7])])
    with pytest.raises(ValueError, match="perfect square"):
        _random_vision_tower(_vision_config(1, 32) | {"video_compression_ratio": 8})


def test_modelopt_substring_exclusions_widen_to_matching_globs() -> None:
    quant_config = SimpleNamespace(
        exclude_modules=[
            "self_attn",
            "lm_head",
            "layers.0.",
            "layers.61.",
            "*already.globbed*",
        ]
    )
    _widen_modelopt_exclusions(quant_config)
    excluded = list(quant_config.exclude_modules)
    assert excluded == [
        "*self_attn*",
        "*lm_head*",
        "*layers.0.*",
        "*layers.61.*",
        "*already.globbed*",
    ]
    for prefix in (
        "model.layers.0.mlp.experts",
        "model.layers.61.mlp.experts",
        "model.layers.5.self_attn.qkv_proj",
        "lm_head",
    ):
        assert should_exclude_quant_module(prefix, excluded)
    for prefix in (
        "model.layers.5.mlp.experts",
        "model.layers.10.mlp.experts",
    ):
        assert not should_exclude_quant_module(prefix, excluded)
    # A second pass must not re-wrap; absent or empty lists are left alone.
    _widen_modelopt_exclusions(quant_config)
    assert quant_config.exclude_modules == excluded
    _widen_modelopt_exclusions(None)
    empty = SimpleNamespace(exclude_modules=[])
    _widen_modelopt_exclusions(empty)
    assert empty.exclude_modules == []


def test_vision_tower_permutations_preserve_patch_geometry() -> None:
    device = torch.device("cpu")
    order, offset = pixel_shuffle_permutation(
        offset=0, grid_h=4, grid_w=4, factor=2, device=device
    )
    assert offset == 16
    assert order.tolist() == [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
    shuffled = downsample_pixel_shuffle(
        value=torch.arange(16).view(16, 1), permutation=order, factor=2
    )
    assert shuffled.tolist() == [
        [0, 1, 4, 5],
        [2, 3, 6, 7],
        [8, 9, 12, 13],
        [10, 11, 14, 15],
    ]
    sparse, lengths, sparse_offset = sparse_permutation(
        offset=0, grid_h=3, grid_w=5, block_h=2, block_w=3, device=device
    )
    assert sparse_offset == 15
    assert sorted(sparse.tolist()) == list(range(15))
    assert lengths == [6, 4, 3, 2]


@requires_gpu
def test_embedding_norm_applies_to_supplied_input_embeds() -> None:
    """The prefill graph lands raw token embeddings, so they must be normalized."""
    model = _stub(MuseSparkForConditionalGeneration.model_cls)
    model.config = SimpleNamespace(rms_norm_eps=1e-5)
    torch.manual_seed(3)
    raw = torch.randn(2, 8, device="cuda") * 5.0
    hidden = model._embed_hidden(input_ids=None, input_embeds=raw)
    torch.testing.assert_close(hidden, _rmsnorm(raw.float(), 1e-5))
    rms = hidden.square().mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-3, rtol=1e-3)
    normalized = _rmsnorm(torch.randn(4, 8, device="cuda"), 1e-5)
    once = model._embed_hidden(input_ids=None, input_embeds=normalized)
    torch.testing.assert_close(once, normalized.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("mode", ["DECODE", "EXTEND", "MIXED"])
def test_attention_leaves_norm_rope_and_kv_write_to_the_prologue(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The layer hands raw q/k/v of its QKV projection and the positions to
    PagedAttention, whose prologue normalizes, rotates and writes K/V."""
    heads, kv_heads, head_dim = 4, 2, 8
    attention = _stub(MuseSparkAttention)
    attention.hidden_size, attention.head_dim = heads * head_dim, head_dim
    attention.num_heads, attention.num_kv_heads = heads, kv_heads
    attention.q_size, attention.kv_size = heads * head_dim, kv_heads * head_dim
    attention.rms_norm_eps = 1e-5
    attention.owned_projections = None
    attention.qkv_proj = QKVOGateParallelLinear(
        hidden_size=attention.hidden_size,
        head_size=head_dim,
        total_num_heads=heads,
        total_num_kv_heads=kv_heads,
        quant_config=None,
        prefix="qkv_proj",
        tp_rank=0,
        tp_size=1,
        tp_group=(0,),
        replicate_for_owned_rows=False,
    )
    torch.manual_seed(5)
    attention.qkv_proj.weight.data.normal_(0, 0.1)
    attention._project = lambda x: (x, None, 1)
    attention.attn = Mock(return_value=torch.zeros(3, attention.q_size))
    monkeypatch.setattr(
        module, "weightless_rmsnorm_gated_sigmoid", lambda out, *args: out
    )
    monkeypatch.setattr(module, "pdl_enabled", lambda: False)
    positions = torch.arange(3)
    ctx = _forward_context(mode, 3)
    normalized = torch.randn(3, attention.hidden_size)
    rows = attention.qkv_proj(normalized)[0]
    attention(positions, normalized, None, ctx, None, None)
    q, k, v, positions_arg, ctx_arg = attention.attn.call_args.args
    q_end, kv_end = attention.q_size, attention.q_size + attention.kv_size
    assert torch.equal(q, rows[:, :q_end])
    assert torch.equal(k, rows[:, q_end:kv_end])
    assert torch.equal(v, rows[:, kv_end : kv_end + attention.kv_size])
    assert positions_arg is positions and ctx_arg is ctx


@requires_gpu
@pytest.mark.parametrize("heads_to_owners", [False, True])
@pytest.mark.parametrize("with_rope", [False, True])
@pytest.mark.parametrize("world_size", [4, 8])
def test_owned_attention_stores_prepared_rows_once(
    monkeypatch: pytest.MonkeyPatch,
    with_rope: bool,
    world_size: int,
    heads_to_owners: bool,
) -> None:
    """Prepared receiver outputs pass through the real prologue's cache store,
    preserving prefix slots and reaching attention without another head norm.
    Heads sent to the token owners skip the gate exchange: the owners gate
    them with the gate columns they kept."""
    from tokenspeed_kernel.ops.attention.prologue import HeadKVCache

    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers import paged_attention

    rows, head_dim, heads, kv_heads = 2049, 64, 128 // world_size, 16 // world_size
    attention = _stub(MuseSparkAttention)
    attention.tp_size = world_size
    attention.hidden_size, attention.head_dim = 8192, head_dim
    attention.num_heads, attention.num_kv_heads = heads, kv_heads
    attention.q_size, attention.kv_size = heads * head_dim, kv_heads * head_dim
    attention.rms_norm_eps, attention.q_scale = 1e-5, 5.4730064863875
    attention.q_norm = module._ScaledHeadNorm(
        head_dim, attention.q_scale, attention.rms_norm_eps
    ).cuda()
    attention.k_norm = module._ScaledHeadNorm(
        head_dim, 1.0, attention.rms_norm_eps
    ).cuda()
    positions = torch.arange(rows, device="cuda") + 3
    table = torch.randn(rows + 3, head_dim, device="cuda")
    attention.rotary_emb = (
        SimpleNamespace(
            cos_sin_cache=table,
            as_rotary=lambda _: pytest.fail("prepared rows rotated a second time"),
        )
        if with_rope
        else None
    )
    attention.nope_cos_sin_cache = torch.empty(1, 0, device="cuda")
    attention.attn = paged_attention.PagedAttention(
        heads,
        head_dim,
        head_dim**-0.5,
        num_kv_heads=kv_heads,
        layer_id=0,
        rotary_emb=attention.rotary_emb,
        qk_norm=(attention.q_norm, attention.k_norm),
    )
    prepared_q, prepared_k, prepared_v, gate = (
        torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
        for width in (
            attention.q_size,
            attention.kv_size,
            attention.kv_size,
            attention.q_size,
        )
    )
    local_rows = (rows + world_size - 1) // world_size
    local = torch.empty(local_rows, 8192, dtype=torch.bfloat16, device="cuda")
    attention.qkv_proj = SimpleNamespace(
        project_owned_rows=lambda value, global_rows: value,
        tp_group=tuple(range(world_size)),
    )
    attention._project = (
        (lambda value: pytest.fail("heads for the owners were projected"))
        if heads_to_owners
        else (lambda value: (value, None, 1))
    )
    attention.owned_projections = None
    local_gate = torch.randn(local_rows, 8192, dtype=torch.bfloat16, device="cuda")
    gated = []

    def transpose(*args, payload, gate):
        assert gate is not heads_to_owners
        return prepared_q, prepared_k, prepared_v, (gate_rows if gate else None)

    def heads_to_owner_rows(heads, global_rows):
        # Stands in for the exchange: any owned-row layout of the heads.
        assert global_rows == rows
        return torch.cat([heads[:local_rows]] * world_size, dim=1)

    def gate_heads(value, gate, *args, out=None):
        gated.append((gate, out))
        return value

    gate_rows = gate
    attention.iris_state = SimpleNamespace(
        all_to_all_transpose_qkvg_norm_rope=transpose,
        owned_gate_columns=lambda projected, global_rows: local_gate,
        all_to_all_heads_to_owners=heads_to_owner_rows,
    )
    attention.owned_output_proj = lambda value: (value,)
    monkeypatch.setattr(module, "weightless_rmsnorm_gated_sigmoid", gate_heads)
    monkeypatch.setattr(module, "pdl_enabled", lambda: False)
    k_cache = torch.full(
        (rows + 3, kv_heads, head_dim), 17, dtype=torch.bfloat16, device="cuda"
    )
    v_cache = torch.full_like(k_cache, -19)
    write_targets = []

    def write_target(layer_id, slots, mask):
        write_targets.append(slots)
        return HeadKVCache(k_cache, v_cache, None, slots)

    def attend(q, k, v, layer, pool, mode, bs, **kwargs):
        assert kwargs["save_kv_cache"] is False
        assert torch.equal(k.flatten(1), prepared_k)
        assert torch.equal(v.flatten(1), prepared_v)
        return q

    ctx = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        bs=1,
        attn_backend=SimpleNamespace(
            padded_write_locations=lambda *args: positions,
            cache_placement=lambda layer: None,
            sparse_topk=SparseTopKShare(),
            query_dtype=lambda layer, mode, activation: activation,
            forward=attend,
        ),
        token_to_kv_pool=SimpleNamespace(
            dtype=torch.bfloat16, kv_write_target=write_target
        ),
    )
    output, sentinel, ranks = attention(
        positions, local, None, ctx, rows, rows if heads_to_owners else None
    )
    assert sentinel is None and ranks == 1
    if heads_to_owners:
        # The owner gates each rank's heads with its own gate columns.
        assert torch.equal(
            output, torch.cat([prepared_q[:local_rows]] * world_size, dim=1)
        )
        assert len(gated) == 1
        gate_rows_used, destination = gated[0]
        assert torch.equal(gate_rows_used, local_gate.view(-1, attention.q_size))
        # The gated rows overwrite the borrowed gate buffer, not new storage.
        assert destination.data_ptr() == local_gate.data_ptr()
        assert destination.shape == gate_rows_used.shape
    else:
        assert torch.equal(output, prepared_q)
        assert len(gated) == 1
        assert torch.equal(gated[0][0], gate) and gated[0][1] is None
    assert len(write_targets) == 1
    assert torch.equal(k_cache[3:].flatten(1), prepared_k)
    assert torch.equal(v_cache[3:].flatten(1), prepared_v)
    assert torch.all(k_cache[:3] == 17) and torch.all(v_cache[:3] == -19)


def test_query_norm_keeps_the_checkpoint_scale_unrounded() -> None:
    """The prologue forms ``weight + offset`` in fp32, so an fp32 weight keeps
    the query scale the fused kernel applied before the port."""
    scale = 5.4730064863875
    q_norm = module._ScaledHeadNorm(8, scale, 1e-5)
    k_norm = module._ScaledHeadNorm(8, 1.0, 1e-5)
    assert q_norm.weight.dtype == torch.float32 and q_norm.weight_offset == 0.0
    assert torch.equal(q_norm.weight, torch.full((8,), scale, dtype=torch.float32))
    assert torch.equal(k_norm.weight, torch.ones(8))
    assert q_norm.variance_epsilon == k_norm.variance_epsilon == 1e-5


def test_mixed_rounds_are_rejected_before_any_attention_runs() -> None:
    ctx = SimpleNamespace(forward_mode=SimpleNamespace(is_mixed=lambda: True))
    with pytest.raises(ValueError, match="mixed"):
        MuseSparkDecoderLayer.forward(
            SimpleNamespace(),
            torch.arange(3),
            torch.zeros(3, 8),
            ctx,
            None,
            None,
            None,
            None,
        )


def test_packed_qkv_gate_loader_replicates_kv_heads_across_ranks() -> None:
    """Q and the gate shard by rank; K/V follow the replicated KV head."""
    hidden, head_dim, heads, kv_heads = 32, 8, 4, 1
    q_width, kv_width = heads * head_dim, kv_heads * head_dim
    full = {
        name: torch.arange(rows * hidden, dtype=torch.float32).view(rows, hidden)
        + 1000 * i
        for i, (name, rows) in enumerate(
            (("q", q_width), ("k", kv_width), ("v", kv_width), ("g", q_width))
        )
    }
    for rank in (0, 1):
        layer = QKVOGateParallelLinear(
            hidden_size=hidden,
            head_size=head_dim,
            total_num_heads=heads,
            total_num_kv_heads=kv_heads,
            quant_config=None,
            prefix="qkv_proj",
            tp_rank=rank,
            tp_size=2,
            tp_group=(0, 1),
            replicate_for_owned_rows=False,
        )
        assert layer.num_kv_head_replicas == 2 and layer.num_kv_heads == 1
        for shard, weight in full.items():
            layer.weight_loader(layer.weight, weight, shard)
        q_rows = slice(rank * q_width // 2, (rank + 1) * q_width // 2)
        expected = torch.cat(
            [full["q"][q_rows], full["k"], full["v"], full["g"][q_rows]]
        )
        assert torch.equal(layer.weight.data, expected)


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the skinny FP8 GEMM is gfx950-only"
)
def test_qkv_fp8_projection_takes_its_row_window_and_the_producer_copy(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dense-fp8-small-m qkv runs the QKV projection in FP8 only inside
    its row window and in decode forwards, and a producer's FP8 copy gives the
    bits the layer's own quantization gives."""
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")
    with torch.device("cuda"):
        # A TP4 rank's shape: Q 2048 + gate 2048 + K 256 + V 256 of 8192.
        layer = QKVOGateParallelLinear(
            hidden_size=8192,
            head_size=64,
            total_num_heads=128,
            total_num_kv_heads=16,
            quant_config=None,
            prefix="qkv_proj",
            tp_rank=0,
            tp_size=4,
            tp_group=(0, 1, 2, 3),
            replicate_for_owned_rows=False,
        )
    layer.weight.data.copy_(torch.randn_like(layer.weight) * 0.02)
    assert not layer.dense_fp8.applies(33)
    layer.prepare_fp8_weight()
    x = torch.randn(257, 8192, device="cuda").bfloat16()
    for rows in (1, 16, 32, 129, 172, 257):
        assert torch.equal(layer.forward_rows(x[:rows], None), layer(x[:rows])[0])
    for rows in (33, 64, 65, 128):
        projected = layer.forward_rows(x[:rows], None)
        reference = layer(x[:rows])[0]
        assert not torch.equal(projected, reference)
        # Its numerics: the skinny FP8 GEMM's and the row code's own tests.
        given = layer.forward_rows(x[:rows], module._quantize_rows_fp8(x[:rows]))
        assert torch.equal(given, projected)


def _fp8_qkv_attention(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> MuseSparkAttention:
    """One TP4 rank's attention (32 query and 4 K/V heads of 64) with an FP8 QKV
    copy; the core attention is a mock that returns ``rows`` zero rows."""
    heads, kv_heads, head_dim = 32, 4, 64
    attention = _stub(MuseSparkAttention)
    attention.hidden_size, attention.head_dim = 8192, head_dim
    attention.num_heads, attention.num_kv_heads = heads, kv_heads
    attention.q_size, attention.kv_size = heads * head_dim, kv_heads * head_dim
    attention.rms_norm_eps = 1e-5
    attention.owned_projections = None
    with torch.device("cuda"):
        attention.qkv_proj = QKVOGateParallelLinear(
            hidden_size=8192,
            head_size=head_dim,
            total_num_heads=128,
            total_num_kv_heads=16,
            quant_config=None,
            prefix="qkv_proj",
            tp_rank=0,
            tp_size=4,
            tp_group=(0, 1, 2, 3),
            replicate_for_owned_rows=False,
        )
    attention.qkv_proj.weight.data.copy_(
        torch.randn_like(attention.qkv_proj.weight) * 0.02
    )
    attention.qkv_proj.prepare_fp8_weight()
    attention._project = lambda x: (x, None, 1)
    attention.attn = Mock(
        return_value=torch.zeros(rows, attention.q_size, device="cuda")
    )
    monkeypatch.setattr(
        module, "weightless_rmsnorm_gated_sigmoid", lambda out, *args: out
    )
    return attention


def _head_request(rows: int, eps: float) -> dict[str, object]:
    """A NoPE layer's request for ``rows`` decode rows: FP8 query, FP8 paged
    K/V cache (zeros) of 4 heads, distinct slots."""
    from tokenspeed_kernel.ops.attention.prologue.types import HeadKVCache, HeadNorm

    norm = HeadNorm(
        torch.full((64,), 1.25, device="cuda"),
        torch.ones(64, device="cuda"),
        weight_offset=0.0,
        eps=eps,
        round_before_rope=False,
        batch_invariant=False,
    )
    generator = torch.Generator(device="cuda").manual_seed(rows)
    slots = torch.randperm(3200, device="cuda", generator=generator)[:rows]
    planes = torch.zeros(2, 50, 64, 4, 64, dtype=torch.float8_e4m3fn, device="cuda")
    return {
        "norm": norm,
        "rotary": None,
        "cache": HeadKVCache(planes[0], planes[1], None, slots.to(torch.int32)),
        "query_dtype": torch.float8_e4m3fn,
    }


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the skinny FP8 GEMM is gfx950-only"
)
@pytest.mark.parametrize("mode", ["DECODE", "EXTEND"])
def test_attention_takes_the_fp8_qkv_in_decode_forwards_only(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """With --dense-fp8-small-m, a decode forward's attention gets the FP8
    projection's q/k/v and an extend forward of the same rows the BF16
    projection's (the two differ at these rows), so prompt K / V stays BF16."""
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")
    # The merged launch writes K / V itself and hands over a prepared query; this
    # test reads the separate launches' q/k/v.
    monkeypatch.setattr(
        module, "fp8_projection_prologue_folds", lambda *args, **kwargs: False
    )
    rows = 48
    attention = _fp8_qkv_attention(monkeypatch, rows)
    attention.attn.prologue_request.return_value = {}
    normalized = torch.randn(rows, 8192, device="cuda").bfloat16()
    fp8 = attention.qkv_proj.forward_rows(normalized, None)
    bf16 = attention.qkv_proj(normalized)[0]
    assert not torch.equal(fp8, bf16)
    expected = fp8 if mode == "DECODE" else bf16
    ctx = _forward_context(mode, rows)
    attention(torch.arange(rows, device="cuda"), normalized, None, ctx, None, None)
    q, k, v, _, _ = attention.attn.call_args.args
    q_end, kv_end = attention.q_size, attention.q_size + attention.kv_size
    assert torch.equal(q, expected[:, :q_end])
    assert torch.equal(k, expected[:, q_end:kv_end])
    assert torch.equal(v, expected[:, kv_end : kv_end + attention.kv_size])


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the merged FP8 prologue is gfx950-only"
)
@pytest.mark.parametrize("override", [None, "triton_gqa_prologue"])
def test_attention_folds_the_fp8_qkv_into_the_prologue(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch, override: str | None
) -> None:
    """A decode forward in the FP8 window hands attention the prepared query
    and writes K/V itself, with the bits of the FP8 projection followed by
    ``gqa_prologue``. An override of the GQA prologue keeps the two apart."""
    from contextlib import nullcontext

    from tokenspeed_kernel.ops.attention.prologue import gqa_prologue
    from tokenspeed_kernel.selection import kernel_override

    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")
    monkeypatch.setitem(module.global_server_args_dict, "numerics", "auto")
    rows = 48
    attention = _fp8_qkv_attention(monkeypatch, rows)
    got, want = _head_request(rows, 1e-5), _head_request(rows, 1e-5)
    attention.attn.prologue_request.return_value = got
    normalized = torch.randn(rows, 8192, device="cuda").bfloat16()
    scope = (
        nullcontext()
        if override is None
        else kernel_override("attention", "gqa_prologue", override)
    )
    with scope:
        attention(
            torch.arange(rows, device="cuda"),
            normalized,
            None,
            _forward_context("DECODE", rows),
            None,
            None,
        )
    query, k, v = attention.attn.call_args.args[:3]
    if override is not None:
        assert k is not None and v is not None
        assert not bool(got["cache"].k_cache.view(torch.uint8).any())
        return
    assert k is None and v is None
    projected = attention.qkv_proj.forward_rows(normalized, None)
    q_end, kv_end = attention.q_size, attention.q_size + attention.kv_size
    expected = gqa_prologue(
        projected[:, :q_end],
        projected[:, q_end:kv_end],
        projected[:, kv_end : kv_end + attention.kv_size],
        **want,
        return_kv=False,
        solution=None,
        override=None,
    )
    assert torch.equal(query.view(torch.uint8), expected.q.view(torch.uint8))
    for plane in ("k_cache", "v_cache"):
        written = getattr(got["cache"], plane).view(torch.uint8)
        assert bool(written.any())
        assert torch.equal(written, getattr(want["cache"], plane).view(torch.uint8))


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the merged FP8 prologue is gfx950-only"
)
@pytest.mark.parametrize(
    "startup",
    [32, module._DENSE_FP8_MAX_ROWS + 32, module.MUSE_OWNED_QKVG_MIN_TOKENS],
)
@pytest.mark.parametrize("with_rope", [False, True])
def test_startup_decode_outside_the_fp8_window_compiles_the_merged_prologue(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch, startup: int, with_rope: bool
) -> None:
    """An eager startup may decode only below or only above the FP8 window.
    It compiles the merged prologue's binaries for the window's row counts
    without running them, so serving 33 to 128 rows compiles nothing. The
    largest startup decodes owned rows, which its collectives project. The
    attention backend resolves the write slots, one per row it is asked for."""
    from tokenspeed_kernel.ops.attention.prologue.gluon import fp8_parts_prologue
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )
    from tokenspeed.runtime.layers.paged_attention import PagedAttention
    from tokenspeed.runtime.layers.rotary_embedding import get_rope

    helpers = _kernel_test_utils()
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")
    monkeypatch.setitem(module.global_server_args_dict, "numerics", "auto")
    attention = _fp8_qkv_attention(monkeypatch, startup)
    # An eps no other case uses: the binaries are this case's own.
    most = max(startup, module._DENSE_FP8_MAX_ROWS)
    request = _head_request(most, 1e-6 * (startup + with_rope))
    cache = request["cache"]
    with torch.device("cuda"):
        rope = get_rope(
            64,
            rotary_dim=64,
            max_position=4096,
            base=10000,
            is_neox_style=False,
            rope_scaling=None,
            dtype=torch.float32,
            partial_rotary_factor=1.0,
        )
    attention.attn = PagedAttention(
        32,
        64,
        64**-0.5,
        num_kv_heads=4,
        layer_id=0,
        rotary_emb=rope if with_rope else None,
        qk_norm=request["norm"],
    )
    attention.attn.bind_cache_group("full")
    queries = []

    def attend(q, k, v, positions, ctx, **kwargs):
        queries.append((q.dtype, k is None))
        return torch.zeros(q.shape[0], attention.q_size, device="cuda")

    monkeypatch.setattr(attention.attn, "forward", attend)
    config = _mha_attn_config(
        kv_heads=4,
        head_dim=64,
        kv_dtype=torch.float8_e4m3fn,
        layer_types=None,
        windows=None,
        draft=False,
    )
    backend = CacheGroupRouter(
        lambda group_id, granularity: pytest.fail("no pool is bound"),
        is_draft=False,
        spec_num_tokens=1,
        device="cuda",
        consumed_group_ids=None,
    )
    backend.leaves[attention.attn.group_id] = MHAAttnBackend(
        config, config.components[0], kernel_page_size=64
    )
    normalized = torch.randn(most, 8192, device="cuda").bfloat16()
    positions = torch.arange(most, device="cuda")
    # Stands in for the owned-row projection and its exchange.
    attention.qkv_proj.project_owned_rows = lambda rows, global_rows: rows
    attention.iris_state = SimpleNamespace(
        all_to_all_transpose_qkvg=lambda projected, global_rows, payload, gate: (
            projected.new_zeros((global_rows, 2 * attention.q_size + 512))
        )
    )

    def decode(rows: int) -> None:
        owned = rows if rows >= module.MUSE_OWNED_QKVG_MIN_TOKENS else None
        local = rows if owned is None else rows // 4
        # The decode round's slots, which the router reads from a bound pool.
        monkeypatch.setattr(
            backend, "write_locations", lambda layer, mode: cache.slots[:rows]
        )
        ctx = replace(
            _forward_context("DECODE", rows),
            attn_backend=backend,
            token_to_kv_pool=SimpleNamespace(
                dtype=torch.float8_e4m3fn,
                kv_write_target=lambda layer_id, slots, owned: replace(
                    cache, slots=slots
                ),
            ),
        )
        attention(positions[:rows], normalized[:local], None, ctx, owned, None)

    with kernel_warmup(enabled=True):
        decode(startup)
    # The startup rows took the BF16 projection and the separate prologue.
    assert queries == [(torch.bfloat16, False)]
    assert not bool(cache.k_cache.view(torch.uint8).any())
    with helpers.assert_no_triton_compile(fp8_parts_prologue):
        for rows in (33, 64, 65, 128):
            decode(rows)
    assert queries[1:] == [(torch.float8_e4m3fn, True)] * 4
    assert bool(cache.k_cache.view(torch.uint8).any())


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the skinny FP8 GEMM is gfx950-only"
)
def test_dense_fp8_refuses_a_projection_without_a_tuned_gemm_at_load() -> None:
    """Preparing a projection whose shape the skinny FP8 GEMM has no config
    for (the TP8 QKV slice) fails at load, naming it, instead of running
    another FP8 kernel while serving."""
    fp8 = module._DenseFp8Weight(
        "qkv_proj",
        True,
        module._DENSE_FP8_QKV_MIN_ROWS,
        module._DENSE_FP8_MAX_ROWS,
    )
    with pytest.raises(ValueError, match=r"qkv_proj projection \[2304, 8192\]"):
        fp8.prepare(torch.zeros(2304, 8192, device="cuda", dtype=torch.bfloat16))


def _loaded(model: MuseSparkForConditionalGeneration):
    """``model`` as if its checkpoint (random weights) had loaded; the caller
    sets the server arguments the warm-up reads."""
    model._loaded_audio = {
        name for name, _ in model.named_parameters() if name.startswith("audio_tower.")
    }
    # The loader's post-processing hooks, run before post_quant_warmup.
    # Like the loader, this walks every module, so it asks for the hooks.
    for _, layer in model.named_modules():
        quant_method = getattr(layer, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(layer)
        process = getattr(layer, "process_weights_after_loading", None)
        if process is not None:
            process(layer)
    return model


@requires_gpu
@pytest.mark.parametrize("value", ["none", "qkv"])
def test_post_quant_warmup_converts_or_refuses_by_the_flag(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """At the default, loading a real model makes no FP8 copy. With qkv,
    loading checks that a weight-streaming FP8 GEMM serves the QKV weight:
    this model's [hidden 256] QKV has none, so loading refuses it by name
    rather than serving another kernel."""
    if value != "none" and not current_platform().is_cdna4:
        pytest.skip("the skinny FP8 GEMM is gfx950-only")
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", value)
    for key, setting in (
        ("chunked_prefill_size", 8192),
        ("max_cudagraph_capture_size", 64),
        ("max_num_seqs", 64),
        ("speculative_algorithm", None),
    ):
        monkeypatch.setitem(module.global_server_args_dict, key, setting)
    model = _loaded(_tiny_model())
    if value == "none":
        model.post_quant_warmup()
        for layer in model.model.layers:
            assert layer.self_attn.qkv_proj.dense_fp8.weight is None
        return
    with pytest.raises(
        ValueError, match="no weight-streaming FP8 GEMM serves the qkv_proj projection"
    ):
        model.post_quant_warmup()


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the boundary's FP8 copy is gfx950-only"
)
def test_dense_fp8_boundary_warmup_runs_on_a_real_model(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warm-up compiles the MLP boundary's FP8-copy kernel from a real
    model's norms: after it, that boundary at any row count compiles
    nothing. A model without layers warms nothing."""
    import importlib.util
    from pathlib import Path

    from tokenspeed_kernel.ops.residual import post_norm_residual_pre_norm_bf16_fp8
    from tokenspeed_kernel.ops.residual._triton import gated_boundary_fp8

    helper_path = (
        Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
    )
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "none")
    with torch.device("cuda"):
        model = MuseSparkForConditionalGeneration(
            config=_config(2),
            mapping=_single_rank_mapping(),
            quant_config=None,
            is_multimodal_active=True,
            mm_attention_backend="triton_attn",
        )
    for norm in model.modules():
        if isinstance(norm, module.MuseSparkRMSNorm) and norm.weight is not None:
            norm.weight.data.fill_(0.5)
    kernel = gated_boundary_fp8._post_norm_residual_pre_norm_fp8_kernel
    layer, following = model.model.layers[0], model.model.layers[1]

    def boundaries(rows: int) -> None:
        # The serving MLP boundary, with the norms the warm-up reads.
        stream = torch.randn(
            rows, model.config.hidden_size, dtype=torch.float32, device="cuda"
        )
        branch = torch.randn_like(stream).bfloat16()
        post, nxt = layer.post_feedforward_layernorm, following.input_layernorm
        post_norm_residual_pre_norm_bf16_fp8(
            stream, branch, post.weight, post.eps, post.weight_offset,
            *layer.post_feedforward_residual_gate._gate_coefficients(),
            nxt.weight, nxt.eps, nxt.weight_offset, False, None, 1,
        )  # fmt: skip

    helpers.assert_warmup_covers(
        (kernel,),
        lambda: model._warm_dense_fp8_boundaries(),
        boundaries,
        (17, 33, 64, 65, 128),
    )
    model.model.layers = torch.nn.ModuleList()
    # From an empty JIT cache, so a binary from above cannot hide a compile.
    kernel.device_caches.clear()
    with helpers.assert_no_triton_compile(kernel):
        model._warm_dense_fp8_boundaries()


def _enabled_copy(name: str) -> "module._DenseFp8Weight":
    """An enabled FP8 copy over the QKV window; a placeholder stands in for
    the converted weight, since the writers ask only the window."""
    fp8 = module._DenseFp8Weight(
        name, True, module._DENSE_FP8_QKV_MIN_ROWS, module._DENSE_FP8_MAX_ROWS
    )
    fp8.weight = torch.empty(0, dtype=torch.float8_e4m3fn)
    fp8.scale = torch.empty(0)
    return fp8


@pytest.mark.parametrize("rows", [32, 33, 128, 129])
@pytest.mark.parametrize("owned_rows", [False, True])
@pytest.mark.parametrize("mailbox", [False, True])
def test_layer_boundaries_write_an_fp8_copy_only_where_it_is_read(
    bf16_default_dtype, rows, owned_rows, mailbox
) -> None:
    """The MLP boundary writes the next QKV's FP8 copy for rows in the QKV
    window, not for owned rows or a mailbox branch."""
    layer = _tiny_model().model.layers[0]
    layer.self_attn.qkv_proj.dense_fp8 = _enabled_copy("qkv_proj")
    in_window = 33 <= rows <= 128
    kwargs = dict(owned_rows=owned_rows, mailbox=mailbox)
    assert layer.mlp_boundary_writes_fp8(rows, **kwargs) == (
        in_window and not owned_rows and not mailbox
    )


@pytest.mark.parametrize(
    "mode", ["post_norm_residual_pre_norm", "post_norm_residual_pre_norm_fp8"]
)
def test_an_override_of_either_boundary_form_is_seen(mode) -> None:
    """The fused MLP boundary gives way to an override of either form."""
    from tokenspeed_kernel.selection import kernel_override

    assert not module._residual_boundary_overridden()
    with kernel_override("residual", mode, "chosen"):
        assert module._residual_boundary_overridden()
    assert not module._residual_boundary_overridden()


def test_weight_update_is_refused_with_dense_fp8_copies(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _tiny_model()
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")

    with pytest.raises(RuntimeError, match="dense-fp8-small-m"):
        with weight_update_session([model], require_complete=False, cpu_group=None):
            pass

    assert not model._weight_update_active


def _forward_ctx(decode: bool) -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: decode)
    )


def _mm_context(extend: bool) -> SimpleNamespace:
    return SimpleNamespace(has_extend_inputs=lambda: extend)


def _seam_model(monkeypatch: pytest.MonkeyPatch, model_kwargs: dict):
    """A stub multimodal model whose embedder hands back a marker tensor."""
    model = _stub(MuseSparkForConditionalGeneration)
    model.is_multimodal_active = True
    model.model = torch.nn.Module()
    model.model.embed_tokens = torch.nn.Embedding(8, 4)
    merged = torch.full((3, 4), 7.0)
    seen: dict = {}
    model.multimodal_embedder = SimpleNamespace(
        apply=lambda **kwargs: seen.update(kwargs) or (merged, model_kwargs)
    )
    monkeypatch.setattr(model, "get_multimodal_encoder_specs", lambda: {"spec": 1})
    return model, merged, seen


def test_multimodal_input_embeds_merges_only_new_prefill_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prefill graph lands what this seam returns; anything else fails loudly."""
    model_kwargs: dict = {}
    model, merged, seen = _seam_model(monkeypatch, model_kwargs)
    ids = torch.arange(3)
    assert model.multimodal_input_embeds(ids, _forward_ctx(False), None) is None
    assert (
        model.multimodal_input_embeds(ids, _forward_ctx(False), _mm_context(False))
        is None
    )
    assert (
        model.multimodal_input_embeds(ids, _forward_ctx(True), _mm_context(True))
        is None
    )
    assert seen == {}
    assert (
        model.multimodal_input_embeds(ids, _forward_ctx(False), _mm_context(True))
        is merged
    )
    assert (
        seen["input_ids"] is ids and seen["text_embedding"] is model.model.embed_tokens
    )
    assert seen["encoders"] == {"spec": 1} and seen["multimodal_model"] is model
    model.is_multimodal_active = False
    with pytest.raises(RuntimeError, match="encoders are disabled"):
        model.multimodal_input_embeds(ids, _forward_ctx(False), _mm_context(True))


def test_forward_hands_the_merged_embeddings_to_the_shared_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, merged, _ = _seam_model(monkeypatch, {})
    calls: list[dict] = []
    monkeypatch.setattr(
        module.BaseCausalLM,
        "forward",
        lambda self, ctx, input_ids, positions, **kwargs: calls.append(kwargs) or "out",
    )
    ids = torch.arange(3)
    assert (
        model.forward(
            _forward_ctx(False), ids, ids, multimodal_context=_mm_context(True)
        )
        == "out"
    )
    assert calls[-1] == {"input_embeds": merged}
    assert (
        model.forward(_forward_ctx(False), ids, ids, multimodal_context=None) == "out"
    )
    assert calls[-1] == {}


def test_a_gated_projection_needs_one_activation_scale_for_both_halves() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    halves = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="one set of rows"):
        module.load_expert_input_scale(parameter, halves, 0)
    module.load_expert_input_scale(
        parameter,
        torch.tensor([[1.0, 1.0], [3.0, 3.0]]),
        0,
    )
    assert parameter.item() == 3.0


def test_a_per_expert_scale_keeps_the_rank_its_own_experts() -> None:
    """The second GEMM reads each expert's own rows, so every rank keeps its own slice."""
    parameter = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    scales = torch.tensor([1.0, 2.0, 3.0, 4.0])
    module.load_expert_input_scale(parameter, scales, 2)
    assert parameter.tolist() == [3.0, 4.0]
    module.load_expert_input_scale(parameter, scales, 0)
    assert parameter.tolist() == [1.0, 2.0]


@requires_gpu
def test_reloaded_gates_refresh_the_cached_coefficients_in_place() -> None:
    """A weight update rewrites the gate parameter; alpha/beta must follow it."""
    layer = _stub(MuseSparkDecoderLayer)
    layer.residual_gate_temperature = 0.3
    layer.post_attention_residual_gate = module.MuseSparkResidualGate(64, 0.3).cuda()
    layer.post_feedforward_residual_gate = module.MuseSparkResidualGate(64, 0.3).cuda()
    layer.post_attention_residual_gate.gate.data.copy_(
        torch.arange(64, dtype=torch.bfloat16, device="cuda") - 32
    )
    layer.post_feedforward_residual_gate.gate.data.zero_()
    layer.refresh_residual_gates()
    first = layer.post_attention_residual_gate._gate_coefficients()
    attn_gate = layer.post_attention_residual_gate.gate
    attn_gate.data.copy_(-attn_gate.data)
    layer.refresh_residual_gates()
    second = layer.post_attention_residual_gate._gate_coefficients()
    assert second[0].data_ptr() == first[0].data_ptr()
    expected = residual_gate_coefficients(attn_gate, 0.3, RESIDUAL_GATE_EPS)
    assert torch.equal(second[0], expected[0]) and torch.equal(second[1], expected[1])


@pytest.mark.parametrize("use_generic_prepare", [False, True])
def test_experts_combined_prepares_routing_once_per_token_count(
    monkeypatch: pytest.MonkeyPatch, use_generic_prepare: bool
) -> None:
    """A selected generic hook replaces the native prepare without changing caching."""
    moe = _stub(MuseSparkMoE)
    moe.expert_quant_kind = "nvfp4"
    moe.iris_state = None
    moe.tp_size, moe.ep_size = 1, 1
    moe.topk, moe.prepared_routing = 2, {}
    moe.ep_group = None
    moe.post_expert_norm = SimpleNamespace(
        weight=torch.ones(8), eps=1e-5, weight_offset=0.0
    )
    moe._reduce_expert_routes = lambda **kwargs: kwargs["routes"]
    seen: list[object] = []

    def experts_forward(**kwargs):
        seen.append(kwargs["routing_prepared"])
        return torch.zeros(4, 8), None, torch.arange(4, dtype=torch.int32)

    prepared_for: list[int] = []

    def prepare(experts_module, x_quantized, topk_ids, topk_weights, activation, pdl):
        assert not use_generic_prepare
        assert experts_module is moe.experts and activation is None
        prepared_for.append(topk_ids.shape[0])
        return object()

    def prepare_generic(plan, experts_module, tokens, top_k):
        assert use_generic_prepare and experts_module is moe.experts
        assert top_k == moe.topk
        prepared_for.append(tokens)
        return object()

    moe.experts = _stub(module.MoELayer)
    moe.experts.top_k = moe.topk
    moe.experts.plan = {
        "prepare_routing": prepare_generic if use_generic_prepare else None
    }
    monkeypatch.setattr(moe.experts, "forward", experts_forward)
    monkeypatch.setattr(module, "prepare_nvfp4_routing", prepare)
    monkeypatch.setattr(module, "pdl_enabled", lambda: False)

    def combine(tokens: int, prepared: object) -> None:
        quantized = (
            torch.zeros(tokens, 4, dtype=torch.uint8),
            torch.zeros(tokens, 1, dtype=torch.uint8),
        )
        weights, ids = torch.ones(tokens, 2), torch.zeros(tokens, 2, dtype=torch.int32)
        moe._experts_combined(
            torch.zeros(tokens, 8),
            quantized,
            weights,
            ids,
            None,
            tokens,
            tokens,
            prepared,
            False,
            payload="bf16",
            exit_wait=True,
        )

    combine(2, None)
    assert seen == [None] and prepared_for == [2]
    handle = moe.prepared_routing[2]
    combine(2, handle)
    assert seen[-1] is handle and prepared_for == [2]
    # A second miss at the same count and any count past the ceiling prepare nothing.
    combine(2, None)
    combine(module.FUSED_ROUTING_MAX_TOKENS + 1, None)
    assert prepared_for == [2] and list(moe.prepared_routing) == [2]

    moe.expert_quant_kind = "mxfp4"
    combine(3, None)
    assert prepared_for == [2] and list(moe.prepared_routing) == [2]


def test_communication_fallback_frees_the_column_split_down_copy() -> None:
    """Only the Iris intermediate exchange reads the copy; without it, free it."""
    mlp = SimpleNamespace(down_columns=MoEDownColumns(2, 16, 64, tp_rank=0, tp_size=8))
    owner = SimpleNamespace(
        # Muse prepares Iris communication only at attention TP4 or TP8.
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1, tp_group=(0,))),
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    mlp=mlp,
                    self_attn=SimpleNamespace(owned_heads_to_owners=False),
                )
            ],
            config=SimpleNamespace(decode_monokernel=False),
            owned_projections=None,
        ),
    )

    prepared = MuseSparkForConditionalGeneration.prepare_communication_runtime(
        owner, 8192
    )

    assert prepared is False
    assert mlp.down_columns is None


def test_decode_monokernels_without_iris_fail_startup_with_the_cause() -> None:
    """The launches' scratch lives on the Iris heap: with --decode-monokernel,
    a server whose Iris collectives cannot be prepared fails at startup and
    names why, instead of at its first decode."""
    owner = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1, tp_group=(0,))),
        model=SimpleNamespace(
            layers=[],
            config=SimpleNamespace(decode_monokernel=True),
            owned_projections=None,
        ),
    )

    with pytest.raises(RuntimeError, match="Iris collectives are not prepared"):
        MuseSparkForConditionalGeneration.prepare_communication_runtime(owner, 8192)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("prefill_collective_payload", "int8-block16"),
        ("owned_attention_output", "all-to-all"),
    ],
)
def test_owned_row_prefill_flags_are_refused_for_other_checkpoints(
    tmp_path, flag: str, value
) -> None:
    """The owned-row prefill flags apply to Muse Spark only: off their
    defaults, another architecture's checkpoint is refused."""
    from tokenspeed.runtime.utils.server_args import ServerArgs

    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"]})
    )
    args = ServerArgs(model="x")
    args.model = str(tmp_path)
    setattr(args, flag, value)
    with pytest.raises(ValueError, match="apply to Muse Spark"):
        args.resolve_model_defaults()
    setattr(args, flag, ServerArgs.__dataclass_fields__[flag].default)
    args.resolve_model_defaults()


def test_heads_all_to_all_without_iris_fails_startup_with_the_cause() -> None:
    """--owned-attention-output all-to-all runs only on Iris owned rows: a
    server whose Iris cannot be prepared refuses it at startup instead of
    gathering output weights it would never use."""
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(owned_heads_to_owners=True),
        mlp=SimpleNamespace(down_columns=None),
    )
    owner = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1, tp_group=(0,))),
        model=SimpleNamespace(
            layers=[layer],
            config=SimpleNamespace(decode_monokernel=False),
            owned_projections=None,
        ),
    )
    with pytest.raises(RuntimeError, match="needs Muse Spark's Iris owned-row prefill"):
        MuseSparkForConditionalGeneration.prepare_communication_runtime(owner, 8192)


def test_int8_payload_without_iris_fails_startup_with_the_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--prefill-collective-payload int8-block16 encodes only Iris owned-row
    collectives: a server whose Iris cannot be prepared refuses it at startup
    instead of serving with the flag inert."""
    monkeypatch.setitem(
        module.global_server_args_dict, "prefill_collective_payload", "int8-block16"
    )
    owner = SimpleNamespace(
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1, tp_group=(0,))),
        model=SimpleNamespace(
            layers=[],
            config=SimpleNamespace(decode_monokernel=False),
            owned_projections=None,
        ),
    )
    with pytest.raises(RuntimeError, match="needs Muse Spark's Iris owned-row prefill"):
        MuseSparkForConditionalGeneration.prepare_communication_runtime(owner, 8192)


@requires_gpu
def test_weight_update_is_refused_before_writing_with_a_column_split_down_copy(
    bf16_default_dtype,
) -> None:
    model = _tiny_model()
    layer = model.model.layers[0]
    # The tiny config is too small to build the copy; attach one.
    layer.mlp.down_columns = MoEDownColumns(4, 128, 64, tp_rank=0, tp_size=8)
    norm = layer.input_layernorm.weight
    # The parameters are allocated uninitialized and may hold NaN, which
    # never compares equal; give the norm finite values.
    norm.data.fill_(1.0)
    before = norm.clone()

    with pytest.raises(RuntimeError, match="column-split copy"):
        with weight_update_session([model], require_complete=False, cpu_group=None):
            model.load_weights(
                [
                    (
                        "model.language_model.layers.0.input_layernorm.weight",
                        before + 1,
                    )
                ]
            )

    assert torch.equal(norm, before)
    assert not model._weight_update_active


def test_select_experts_routes_in_the_topk_kernel_when_prepared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepared GEMMs take the fused top-k + routing launch; otherwise the plain top-k runs."""
    moe = _stub(MuseSparkMoE)
    moe.topk, moe.route_scale, moe.expert_start, moe.experts_per_rank = 2, 1.5, 4, 4
    moe.gate = SimpleNamespace(e_score_correction_bias=torch.zeros(8))
    logits = torch.randn(3, 8)
    calls: list[str] = []
    monkeypatch.setattr(module, "pdl_enabled", lambda: False)
    monkeypatch.setattr(
        module,
        "moe_topk",
        lambda *args, **kwargs: calls.append("topk") or ("w", "i"),
    )

    def fused(*args, bias_space):
        calls.append("fused")
        assert args[:2] == (logits, moe.gate.e_score_correction_bias)
        assert args[2:8] == (2, 1.5, True, 4, 4, routing)
        assert bias_space == "score"
        return "fw", "fi"

    monkeypatch.setattr(module, "moe_sigmoid_bias_topk_routing", fused)
    routing = object()
    assert moe._select_experts(logits, None) == ("w", "i")
    assert moe._select_experts(logits, SimpleNamespace(routing=routing)) == ("fw", "fi")
    assert calls == ["topk", "fused"]


def test_restore_rotary_pairs_interleaves_each_head() -> None:
    head_dim = 8
    rows = torch.arange(2 * head_dim, dtype=torch.float32).unsqueeze(1)
    restored = restore_rotary_pairs(rows, head_dim)
    assert restored.squeeze(1).tolist() == [
        0.0,
        4.0,
        1.0,
        5.0,
        2.0,
        6.0,
        3.0,
        7.0,
        8.0,
        12.0,
        9.0,
        13.0,
        10.0,
        14.0,
        11.0,
        15.0,
    ]


def test_vision_tower_rope_rotates_the_two_halves_of_each_head() -> None:
    """The vision tower pairs a head's dimension i with i + head_dim // 2, not with i + 1."""
    head_dim = 4
    query = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    key = torch.zeros_like(query)
    angle = math.pi / 2
    frequencies = torch.tensor(
        [[[math.cos(angle), math.sin(angle)], [math.cos(angle), math.sin(angle)]]]
    )
    rotated, _ = apply_complex_rope(query, key, frequencies, (1, 1, head_dim))
    # cos is 0 and sin is 1, so the halves swap with a sign on the first.
    torch.testing.assert_close(
        rotated, torch.tensor([[[-3.0, -4.0, 1.0, 2.0]]]), atol=1e-6, rtol=1e-6
    )


def _shard_linear(
    out_features: int,
    in_features: int,
    tp_rank: int,
    tp_size: int,
) -> module._MuseGatheredLinear:
    linear = object.__new__(module._MuseGatheredLinear)
    ColumnParallelLinear.__init__(
        linear,
        input_size=in_features,
        output_size=out_features,
        bias=False,
        gather_output=False,
        skip_bias_add=False,
        params_dtype=None,
        quant_config=None,
        output_sizes=None,
        prefix="pre_expert_proj",
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=tuple(range(tp_size)) if tp_size > 1 else None,
        use_presharded_weights=False,
        override_kernel_name=None,
        interleave_linear_and_gate=False,
    )
    linear.rank = tp_rank
    linear.group = tuple(range(tp_size)) if tp_size > 1 else (0,)
    linear.workspace = None
    linear.multicast = None
    linear.gather_column_view = False
    return linear


@requires_gpu
@pytest.mark.parametrize("quantized", [False, True])
def test_attention_output_preserves_dense_projection(
    monkeypatch: pytest.MonkeyPatch,
    quantized: bool,
) -> None:
    tokens = 3
    if quantized and not current_platform().is_cdna4:
        pytest.skip("dense dynamic MXFP4 requires CDNA4")
    config = (
        Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True,
            use_dynamic_mxfp4_activations=True,
        )
        if quantized
        else None
    )
    with torch.device("cuda"):
        linear = RowParallelLinear(
            input_size=1024,
            output_size=256,
            bias=False,
            input_is_parallel=True,
            reduce_results=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="model.layers.0.self_attn.o_proj",
            tp_rank=0,
            tp_size=4,
            tp_group=(0, 1, 2, 3),
        )
    if quantized:
        linear.weight.data.fill_(0x22)
        linear.weight_scale.data.fill_(126)
        weight = torch.full((256, 256), 0.5, device="cuda", dtype=torch.bfloat16)
    else:
        torch.manual_seed(7)
        linear.weight.data.normal_(std=0.02)
        weight = linear.weight
    row = (torch.arange(256, device="cuda") % 8 - 4).to(torch.bfloat16) / 2
    x = row.expand(tokens, -1).contiguous()
    output = torch.full((tokens, 256), torch.nan, device="cuda", dtype=x.dtype)
    monkeypatch.setattr(
        module,
        "_acquire_all_reduce_output",
        lambda shape, like, group: output,
    )
    attention = _stub(MuseSparkAttention)
    attention.o_proj = linear
    result = attention._project_output(x)

    torch.testing.assert_close(result, x @ weight.t(), atol=1e-2, rtol=1e-2)
    if quantized:
        assert output.isnan().all()
    else:
        assert result.data_ptr() == output.data_ptr()


@requires_gpu
# 2-64 rows (up to eight verify blocks) take the decode GEMV or GEMM; 96 rows
# take the decode GEMM's 128-row bucket.
@pytest.mark.parametrize("tokens", [2, 16, 32, 64, 96])
def test_gathered_projection_writes_decode_rows_into_the_caller_buffer(
    bf16_default_dtype, tokens: int
) -> None:
    """Multi-row decode batches land in the gather input, not a copy of a new result."""
    from tokenspeed_kernel.ops.gemm import mm

    if not current_platform().is_cdna4:
        pytest.skip("measured and validated on gfx950 only")
    torch.manual_seed(5)
    with torch.device("cuda"):
        linear = _shard_linear(512, 8192, tp_rank=0, tp_size=1)
    linear.weight.data.normal_(std=0.02)
    x = torch.randn((tokens, 8192), device="cuda", dtype=torch.bfloat16)
    local = torch.full((tokens, 512), torch.nan, device="cuda")
    linear._project(x, linear.weight, local)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    result = linear._project(x, linear.weight, local)

    # Copying through a fresh [tokens, 512] result would raise the peak.
    assert torch.cuda.max_memory_allocated() == before
    assert result is local
    assert torch.equal(local, mm(x, linear.weight))


@requires_gpu
def test_gathered_projection_reads_a_square_weight_as_out_by_in(
    bf16_default_dtype,
) -> None:
    """A square local weight is still applied as [out, in], not transposed."""
    torch.manual_seed(6)
    with torch.device("cuda"):
        linear = _shard_linear(256, 256, tp_rank=0, tp_size=1)
    linear.weight.data.normal_(std=0.02)
    x = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)

    result = linear._project(x, linear.weight, None)

    torch.testing.assert_close(result, x @ linear.weight.t(), atol=2**-8, rtol=2**-7)


def _lm_head_tp_under_attention_dp_worker(rank: int, rendezvous: str) -> None:
    """One of two ``mp.spawn`` ranks checking Muse's logits under attention DP.

    Attention DP 2 with ``--lm-head-tp-size 2`` on CPU over gloo: each rank's
    rows must come back with logits over the whole vocabulary.
    """
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
    from tokenspeed.runtime.utils.env import global_server_args_dict

    # Attention DP 2 with --lm-head-tp-size 2: one vocab-sharded head, distinct rows.
    mapping = Mapping(
        rank=rank, world_size=2, attn_tp_size=1, attn_dp_size=2, lm_head_tp_size=2
    )
    process_group_manager.init_distributed(
        mapping, distributed_init_method=rendezvous, backend="gloo"
    )
    group = mapping.lm_head.tp_group
    process_group_manager.init_process_group(group, backend="gloo")
    process_group_manager.register_process_group(
        "nccl", group, process_group_manager.get_process_group("gloo", group)
    )
    global_server_args_dict.update(
        logprob_order="torch",
        numerics="auto",
        mapping=mapping,
        force_deterministic_rsag=True,
    )
    config = _tiny_config()
    # The softcap is a GPU kernel; this CPU layout check leaves it out.
    config.final_logit_softcapping = 0.0
    owner = _stub(MuseSparkForConditionalGeneration)
    owner.mapping = mapping
    head = owner.resolve_lm_head(config, None, "")
    processor = owner.resolve_logits_processor(config)
    table = torch.randn(
        config.vocab_size,
        config.hidden_size,
        generator=torch.Generator().manual_seed(0),
    )
    shard = head.shard_indices
    start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
    with torch.no_grad():
        head.weight.zero_()
        head.weight[: end - start].copy_(table[start:end])
    counts = [3, 2]
    hidden = torch.randn(
        counts[rank],
        config.hidden_size,
        generator=torch.Generator().manual_seed(1 + rank),
    )
    metadata = LogitsMetadata(
        forward_mode=ForwardMode.DECODE,
        query_shard=None,
        all_decode_or_idle=True,
        global_num_tokens=counts,
    )

    logits = processor._get_logits(hidden, head, metadata, require_full_vocab=True)

    torch.testing.assert_close(
        logits[:, : config.vocab_size],
        hidden @ table.T * config.output_multiplier,
        rtol=1e-5,
        atol=1e-5,
    )
    dist.destroy_process_group()


def test_lm_head_tp_under_attention_dp_returns_the_whole_vocabulary() -> None:
    rendezvous = file_rendezvous()
    mp.spawn(
        _lm_head_tp_under_attention_dp_worker, args=(rendezvous,), nprocs=2, join=True
    )


def _gathered_mxfp4_workspace_worker(
    rank: int, rendezvous: str, world_size: int, enable_lamport: bool
) -> None:
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        prepare_muse_communication,
    )
    from tokenspeed_kernel.ops.quantization import rmsnorm_mxfp4_quant

    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
    )
    try:
        device = torch.device("cuda", rank)
        state = prepare_muse_communication(
            enable_lamport=enable_lamport,
            owned_route_max_rows=0,
            intermediate_gather_max_rows=0,
            int8_payloads=False,
            all_reduce=None,
            group=dist.group.WORLD,
            rank_in_group=rank,
            staged_max_numel=256 * 4096,
            producer_direct_max_numel=256 * 4096,
            device=device,
        )
        torch.set_default_dtype(torch.bfloat16)
        with torch.device(device):
            linear = _shard_linear(4096, 256, tp_rank=rank, tp_size=world_size)
        linear.weight.data.zero_()
        linear.weight.data[:, rank] = 1
        linear.workspace = torch.zeros(
            module._GATHER_MXFP4_MAX_ROWS, 4096, device=device
        )
        linear.iris_state = state
        norm_weight = torch.ones(4096, device=device)
        # Route the layer through the real peer kernels without a serving process.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                module,
                "all_gather",
                lambda local, group, dim, backend: state.gather.run(local),
            )
            # The pull variant needs one ready flag per row; with Lamport
            # mailboxes the fused path runs up to _GATHER_MXFP4_MAX_ROWS at
            # both TP4 and TP8.
            fused_max = (
                module._GATHER_MXFP4_MAX_ROWS
                if enable_lamport
                else state.gather.ready_flags.shape[0]
            )
            for tokens in (64, 65, 84, 85, fused_max, fused_max + 1):
                x = torch.ones(tokens, 256, device=device)
                x[:, :world_size] = torch.arange(1, world_size + 1, device=device)
                rows, packed = linear.forward_mxfp4(x, norm_weight, 1e-6, 1.0)
                assert rows.shape == (tokens, 4096)
                expected_rows = x[:, :world_size].repeat_interleave(
                    4096 // world_size, dim=1
                )
                expected = rmsnorm_mxfp4_quant(expected_rows, norm_weight, 1e-6, 1.0)
                torch.testing.assert_close(packed[0], expected[0], atol=0, rtol=0)
                m = torch.arange(tokens, device=device)[:, None]
                k = torch.arange(128, device=device)[None, :]
                offsets = (
                    ((((k // 8 * 4 + k % 4) * 16 + m % 16) * 2 + k % 8 // 4) * 2)
                    + m % 32 // 16
                    + m // 32 * 4096
                )
                torch.testing.assert_close(
                    packed[1].T.flatten()[offsets],
                    expected[1].T.flatten()[offsets],
                    atol=0,
                    rtol=0,
                )
                # The fused path returns unfilled workspace rows as a
                # placeholder; the unfused path returns the gathered rows.
                fused = rows.data_ptr() == linear.workspace.data_ptr()
                assert fused == (tokens <= fused_max)
                if not fused:
                    torch.testing.assert_close(rows, expected_rows, atol=0, rtol=0)
                torch.cuda.synchronize()
            torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


@requires_gpu
@pytest.mark.parametrize("enable_lamport", [False, True])
@pytest.mark.parametrize("world_size", [4, 8])
def test_gathered_mxfp4_preserves_rows_across_workspace_boundary(
    world_size, enable_lamport
) -> None:
    if not current_platform().is_cdna4 or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} CDNA4 GPUs")
    rendezvous = file_rendezvous()
    mp.spawn(
        _gathered_mxfp4_workspace_worker,
        args=(rendezvous, world_size, enable_lamport),
        nprocs=world_size,
        join=True,
    )


@requires_gpu
@pytest.mark.parametrize("world_size", [4, 8])
def test_replicated_pool_preserves_column_projection_after_reload(
    bf16_default_dtype, world_size
):

    torch.manual_seed(123)
    full_weight = torch.randn((4096, 8192), device="cuda", dtype=torch.bfloat16)
    inputs = [
        torch.randn((rows, 8192), device="cuda", dtype=torch.bfloat16)
        for rows in (1, 17)
    ]
    for rank in range(world_size):
        pre_expert = object.__new__(module._MuseGatheredLinear)
        ColumnParallelLinear.__init__(
            pre_expert,
            8192,
            4096,
            bias=False,
            params_dtype=torch.bfloat16,
            tp_rank=0,
            tp_size=1,
            tp_group=None,
        )
        pre_expert = pre_expert.cuda()
        pre_expert.rank, pre_expert.group = rank, tuple(range(world_size))
        pre_expert.gather_column_view = True
        pre_expert.workspace = None
        pre_expert.multicast = None
        reference = _shard_linear(4096, 8192, rank, world_size).cuda()
        for scale in (1.0, -0.5):
            loaded = full_weight * scale
            pre_expert.weight_loader(pre_expert.weight, loaded)
            reference.weight_loader(reference.weight, loaded)
            assert pre_expert._local_weight().is_contiguous()
            for x in inputs:
                torch.testing.assert_close(pre_expert(x), reference(x), atol=0, rtol=0)
            owned = inputs[1][:5].contiguous()
            output = torch.empty((5, 4096), device="cuda", dtype=torch.bfloat16)
            actual = pre_expert.forward_owned_rows(owned, output)
            torch.testing.assert_close(
                actual, torch.mm(owned, loaded.T), atol=0, rtol=0
            )
            assert actual.data_ptr() == output.data_ptr()


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_nvidia, reason="requires a NVIDIA CUDA pointer view"
)
def test_gathered_projection_stores_its_block_into_a_rank_major_mailbox(
    monkeypatch: pytest.MonkeyPatch, bf16_default_dtype
) -> None:
    """The block GEMM writes this rank's rows straight into its block, bit for bit with the projection."""
    from tokenspeed_kernel.ops.moe._cute_dsl import latent_down

    bound = {}
    monkeypatch.setattr(
        module.process_group_manager, "get_device_process_group", lambda group: group
    )
    monkeypatch.setattr(
        module.KimiK3LatentDownOp, "initialize", lambda **kwargs: bound.update(kwargs)
    )
    hidden, latent, ranks, rank, max_m = 256, 128, 4, 1, 4
    with torch.device("cuda"):
        linear = module._MuseGatheredLinear(
            input_size=hidden,
            output_size=latent,
            prefix="model.layers.0.mlp.pre_expert_proj",
            tp_rank=rank,
            tp_size=ranks,
            tp_group=tuple(range(ranks)),
            layer_id=0,
            layer_count=2,
            replicate_for_owned_rows=True,
            workspace_rows=module._GATHER_MXFP4_MAX_ROWS,
        )
    assert bound["rank_major"] is True
    with torch.no_grad():
        linear.weight.normal_(std=hidden**-0.5)
    weight = linear._local_weight()
    shard = weight.shape[0]
    mailbox = torch.zeros(max_m, latent, dtype=torch.bfloat16, device="cuda")
    producer = latent_down._MulticastVaGemm(
        multicast_ptr=mailbox.data_ptr(),
        rank=rank,
        shard_dim=shard,
        latent_size=latent,
        max_m=max_m,
        device=mailbox.device,
        publish_gemm=bound["publish_gemm"],
        rank_major=True,
    )
    blocks = mailbox.view(ranks, max_m, shard)
    for tokens in (1, 3):
        latent_down.arm_mailbox(mailbox, latent_down.HALF_POLLED_SENTINEL)
        x = torch.randn(tokens, hidden, device="cuda")
        producer(x, weight, mailbox, mailbox.data_ptr())
        torch.cuda.synchronize()
        expected = linear._project(x, weight, None).view(torch.int16)
        assert torch.equal(blocks[rank, :tokens].view(torch.int16), expected)
        # Other ranks' blocks and the rows past the batch keep the sentinel.
        blocks[rank, :tokens].view(torch.int16).fill_(-1)
        assert (mailbox.view(torch.int32) == -1).all()


class _FakeMailbox:
    sentinel = 0xFFFFFFFF

    def __init__(self, calls: list[tuple[str, int, int]]) -> None:
        self.calls = calls

    def handles(self, tokens: int) -> bool:
        return tokens <= 2

    def publish(self, x, weight):
        self.calls.append(("publish", x.shape[0], weight.shape[0]))
        return x.new_full((x.shape[0], 512), float("nan"))

    def __call__(self, x, weight, *, output_scale):
        # The real op's signature: Muse gathers BF16, never fused NVFP4.
        assert output_scale is None
        self.calls.append(("gather", x.shape[0], weight.shape[0]))
        return x.new_zeros(x.shape[0], 512)


@requires_gpu
def test_attention_publishes_a_served_batch_for_the_boundary_to_reduce(
    monkeypatch: pytest.MonkeyPatch, bf16_default_dtype
) -> None:
    """A served decode batch is published with its sentinel and rank count; the rest is projected."""
    attn = _tiny_model().model.layers[0].self_attn
    # A single rank has nothing to reduce.
    assert attn.o_proj_multicast is None
    with torch.no_grad():
        attn.o_proj.weight.normal_(std=attn.o_proj.weight.shape[1] ** -0.5)
    calls: list[tuple[str, int, int]] = []
    attn.o_proj_multicast = _FakeMailbox(calls)
    attn.tp_size = 4
    monkeypatch.setattr(
        module, "boundary_gathers_mailbox", lambda rows, width, ranks: ranks == 4
    )
    monkeypatch.setattr(
        module, "current_platform", lambda: SimpleNamespace(is_cdna4=False)
    )
    width = attn.o_proj.weight.shape[1]
    one = torch.randn(1, width, dtype=torch.bfloat16, device="cuda")
    rows, sentinel, ranks = attn._project(one)
    assert (sentinel, ranks) == (0xFFFFFFFF, 4) and rows.isnan().all()
    three = torch.randn(3, width, dtype=torch.bfloat16, device="cuda")
    rows, sentinel, ranks = attn._project(three)
    assert (sentinel, ranks) == (None, 1)
    assert rows.shape == (3, attn.hidden_size) and not rows.isnan().any()
    assert calls == [("publish", 1, attn.o_proj.weight.shape[0])]


@pytest.mark.parametrize("flag", ["bf16", "int8-block16"])
def test_prefill_collective_payload_applies_to_extend_forwards_only(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """--prefill-collective-payload selects the owned-row collectives'
    encoding of extend forwards; every other forward mode stays BF16."""
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    monkeypatch.setitem(
        module.global_server_args_dict, "prefill_collective_payload", flag
    )
    for mode in ForwardMode:
        expected = flag if mode == ForwardMode.EXTEND else "bf16"
        assert module._collective_payload(mode) == expected, mode


@pytest.mark.parametrize("flag", ["reduce-scatter", "all-to-all"])
def test_owned_heads_to_owners_needs_a_bf16_output_projection(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """all-to-all applies only to a BF16, unquantized output projection (the
    owner projects through the whole gathered weight); reduce-scatter never
    takes it, whatever the projection."""
    monkeypatch.setitem(module.global_server_args_dict, "owned_attention_output", flag)
    projections = {
        dtype: RowParallelLinear(
            input_size=64,
            output_size=64,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            params_dtype=dtype,
            reduce_results=False,
            quant_config=None,
            prefix="model.layers.0.self_attn.o_proj",
            tp_rank=0,
            tp_size=1,
            tp_group=(0,),
            use_presharded_weights=False,
            override_kernel_name=None,
        )
        for dtype in (torch.bfloat16, torch.float16)
    }
    assert module._owned_heads_to_owners(projections[torch.bfloat16]) == (
        flag == "all-to-all"
    )
    if flag == "all-to-all":
        with pytest.raises(ValueError, match="BF16 output projection"):
            module._owned_heads_to_owners(projections[torch.float16])
    else:
        assert module._owned_heads_to_owners(projections[torch.float16]) is False


def test_owned_output_proj_stays_unset_without_the_flag() -> None:
    attention = _stub(MuseSparkAttention)
    attention.owned_heads_to_owners = False
    attention.owned_output_proj = None
    attention.prepare_owned_output_weight()
    assert attention.owned_output_proj is None


def test_heads_go_to_owners_only_in_owned_prefill_with_the_gathered_weight() -> None:
    """The decoder layer sends heads to the owners only for an owned-row extend
    forward on Iris with the gathered weight; decode, mixed and idle forwards,
    replicated rows and a missing weight keep the reduce-scatter."""
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

    with_weight = SimpleNamespace(owned_output_proj=torch.empty(1))
    without_weight = SimpleNamespace(owned_output_proj=None)
    iris = object()
    for mode in ForwardMode:
        assert module._heads_to_owners_applies(2048, iris, mode, with_weight) == (
            mode == ForwardMode.EXTEND
        )
    extend = ForwardMode.EXTEND
    assert not module._heads_to_owners_applies(None, iris, extend, with_weight)
    assert not module._heads_to_owners_applies(2048, None, extend, with_weight)
    assert not module._heads_to_owners_applies(2048, iris, extend, without_weight)


def test_weight_update_is_refused_while_output_projections_are_gathered() -> None:
    layer = SimpleNamespace(
        mlp=SimpleNamespace(down_columns=None),
        self_attn=SimpleNamespace(owned_output_proj=torch.empty(1)),
    )
    owner = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    reason = MuseSparkForConditionalGeneration.weight_update_rejection(
        owner, distributed=False
    )
    assert "--owned-attention-output all-to-all" in reason


@requires_gpu
def test_weight_update_is_refused_with_decode_monokernels(bf16_default_dtype) -> None:
    """The launches and their captured graphs read weights packed after
    loading: an update would leave them on the old weights. Admission must
    see the refusal, before it flushes a cache or starts the update."""
    model = _tiny_model()
    assert model.weight_update_rejection(distributed=False) is None
    model.model.config.decode_monokernel = True
    for distributed in (False, True):
        reason = model.weight_update_rejection(distributed=distributed)
        assert "--decode-monokernel" in reason
    with pytest.raises(RuntimeError, match="--decode-monokernel"):
        with weight_update_session([model], require_complete=False, cpu_group=None):
            pass
    assert not model._weight_update_active


def test_owned_row_flags_are_validated_in_server_args() -> None:
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="--owned-attention-output"):
        ServerArgs(model="x", owned_attention_output="all-gather")
    with pytest.raises(ValueError, match="rl-bitwise"):
        ServerArgs(
            model="x", owned_attention_output="all-to-all", numerics="rl-bitwise"
        )


@pytest.mark.parametrize(
    "chunk,numerics,expected",
    [
        (None, "auto", 8192),
        (-1, "auto", 8192),
        (4096, "auto", 8192),
        (8192, "auto", 8192),
        (24576, "auto", 24576),
        (24576, "rl-bitwise", 8192),
        (24577, "auto", 24576),
        (32768, "auto", 24576),
    ],
)
def test_owned_rows_follow_the_prefill_chunk_size(
    chunk, numerics: str, expected: int
) -> None:
    """The owned-row layout serves the configured prefill chunk, at least
    8192 and at most 24576 rows; --numerics rl-bitwise keeps 8192."""
    from tokenspeed.runtime.configs.muse_spark_config import muse_owned_rows_limit

    assert muse_owned_rows_limit(chunk, numerics) == expected


def test_prefill_collective_payload_choices_match_the_iris_state() -> None:
    """ServerArgs validates the flag; the Iris state takes the same names."""
    if not current_platform().is_cdna4:
        pytest.skip("the Iris state is importable on AMD CDNA4 only")
    from tokenspeed_kernel.ops.communication._iris.muse_spark import MUSE_PAYLOADS

    from tokenspeed.runtime.utils.server_args import PREFILL_COLLECTIVE_PAYLOADS

    assert tuple(PREFILL_COLLECTIVE_PAYLOADS) == tuple(MUSE_PAYLOADS)


def test_prefill_collective_payload_is_validated_in_server_args() -> None:
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="--prefill-collective-payload"):
        ServerArgs(model="x", prefill_collective_payload="fp8")
    with pytest.raises(ValueError, match="rl-bitwise"):
        ServerArgs(
            model="x", prefill_collective_payload="int8-block16", numerics="rl-bitwise"
        )


@requires_gpu
def test_dense_fp8_refuses_a_quantized_qkv_weight(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dense-fp8-small-m converts a BF16 QKV weight; a QKV projection with
    a quantization method is refused when it is built, not left in BF16."""
    from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config

    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")
    with torch.device("cuda"), pytest.raises(ValueError, match="converts a BF16 QKV"):
        QKVOGateParallelLinear(
            hidden_size=8192,
            head_size=64,
            total_num_heads=128,
            total_num_kv_heads=16,
            quant_config=Fp8Config(),
            prefix="qkv_proj",
            tp_rank=0,
            tp_size=4,
            tp_group=(0, 1, 2, 3),
            replicate_for_owned_rows=False,
        )


@requires_gpu
@pytest.mark.parametrize("monokernel_rows", [32, 40])
def test_dense_fp8_refuses_monokernels_inside_a_window_before_any_copy(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch, monokernel_rows: int
) -> None:
    """Decode monokernels project in BF16, so a monokernel row limit inside an
    enabled FP8 window is refused before any FP8 copy is made. With qkv the
    window starts at 33: a 32-row limit passes that check (loading then
    refuses this model's untuned QKV shape at the copy), a 40-row one is
    refused first, with no copy made."""
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")
    for key, setting in (
        ("chunked_prefill_size", 8192),
        ("max_cudagraph_capture_size", 64),
        ("max_num_seqs", 64),
        ("speculative_algorithm", None),
    ):
        monkeypatch.setitem(module.global_server_args_dict, key, setting)
    # The real limit (16 rows) is below every window; raise it to test the check.
    monkeypatch.setattr(module, "MONOKERNEL_MAX_ROWS", monokernel_rows)
    model = _loaded(_tiny_model())
    model.model.config.decode_monokernel = True
    match = "decode monokernels" if monokernel_rows >= 33 else "no weight-streaming"
    with pytest.raises(ValueError, match=match):
        model.post_quant_warmup()
    for layer in model.model.layers:
        assert layer.self_attn.qkv_proj.dense_fp8.weight is None


@requires_gpu
def test_dense_fp8_none_keeps_the_bf16_projection_everywhere(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the default, none, preparing makes no copy and a QKV projection's
    rows at every row count of decode and extend forwards are the BF16
    projection's own bits (main's call)."""
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "none")
    with torch.device("cuda"):
        layer = QKVOGateParallelLinear(
            hidden_size=8192,
            head_size=64,
            total_num_heads=128,
            total_num_kv_heads=16,
            quant_config=None,
            prefix="qkv_proj",
            tp_rank=0,
            tp_size=4,
            tp_group=(0, 1, 2, 3),
            replicate_for_owned_rows=False,
        )
    layer.weight.data.copy_(torch.randn_like(layer.weight) * 0.02)
    layer.prepare_fp8_weight()
    assert layer.dense_fp8.weight is None and layer.dense_fp8.scale is None
    x = torch.randn(129, 8192, device="cuda").bfloat16()
    for rows in (1, 16, 17, 32, 33, 64, 65, 128, 129):
        assert not layer.dense_fp8.applies(rows)
        assert torch.equal(layer.forward_rows(x[:rows], None), layer(x[:rows])[0])


@requires_gpu
def test_a_decoder_layer_forward_runs_its_boundaries(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real decoder layer of a tiny model runs a decode forward end to end:
    the attention boundary (residual + norms feeding the MoE) and the MLP
    boundary (feeding the next layer), with the attention core stubbed. It
    returns the residual rows and the next attention input, and with the flag
    off no FP8 copy of it."""
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "none")
    torch.manual_seed(0)
    model = _tiny_model()
    # Small weights keep the random layer's BF16 rows finite.
    for parameter in model.parameters():
        if parameter.dtype.is_floating_point:
            parameter.data.normal_(mean=0.0, std=0.02)
    model = _loaded(model)
    # One layer: its own input norm stands in for the next layer's.
    layer = model.model.layers[0]
    rows, hidden = 3, model.config.hidden_size
    layer.self_attn.forward = lambda *args, **kwargs: (
        torch.randn(rows, hidden, device="cuda"),
        None,
        1,
    )
    # A decode forward of 3 one-token requests.
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=rows,
        num_extends=0,
        input_num_tokens=rows,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, rows, 1),
    )
    stream, next_input, next_input_fp8 = layer(
        positions=torch.arange(rows, device="cuda"),
        hidden_states=torch.randn(rows, hidden, device="cuda", dtype=torch.float32),
        ctx=ctx,
        attention_input=torch.randn(rows, hidden, device="cuda") * 0.1,
        attention_input_fp8=None,
        next_input_layernorm=layer.input_layernorm,
        owned_global_rows=None,
    )
    assert stream.shape == (rows, hidden) and next_input.shape == (rows, hidden)
    assert torch.isfinite(stream).all() and torch.isfinite(next_input.float()).all()
    assert next_input_fp8 is None


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the small-M FP8 GEMM is gfx950-only"
)
def test_dense_fp8_copy_is_allocated_in_the_weights_region(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the memory saver on, the QKV copy, made while the weights load,
    opens no region of its own and is allocated in the ``weights`` region the
    load opens, so releasing ``weights`` releases it. The memory saver is not
    available in the test environment, so this checks where the copy is
    allocated, not a release."""
    from contextlib import contextmanager

    from tokenspeed.runtime.utils import torch_memory_saver_adapter as saver_module

    monkeypatch.setitem(module.global_server_args_dict, "enable_memory_saver", True)
    regions: list[tuple[str, bool]] = []
    primary: list[str] = []

    class _Primary:
        """The weights' saver; records the region a conversion runs in."""

        @contextmanager
        def region(self, *, tag: str, enable_cpu_backup: bool):
            primary.append(tag)
            try:
                yield
            finally:
                primary.pop()

    monkeypatch.setattr(
        saver_module, "_primary_memory_saver", _Primary(), raising=False
    )

    class _Pool:
        """The persistent-buffer saver; records the regions it opens."""

        @contextmanager
        def region(self, *, tag: str, enable_cpu_backup: bool):
            regions.append((tag, enable_cpu_backup))
            yield

    monkeypatch.setattr(
        saver_module,
        "_buffer_memory_savers",
        {"persistent_buffers": _Pool()},
        raising=False,
    )
    in_region: list[tuple[bool, list[str]]] = []
    convert = module.prepare_fp8_channel_weight

    def recording_convert(weight: torch.Tensor):
        in_region.append(
            (saver_module._active_buffer_pool.get() is not None, list(primary))
        )
        return convert(weight)

    monkeypatch.setattr(module, "prepare_fp8_channel_weight", recording_convert)
    fp8 = module._DenseFp8Weight(
        "qkv_proj", True, module._DENSE_FP8_QKV_MIN_ROWS, module._DENSE_FP8_MAX_ROWS
    )
    generator = torch.Generator(device="cuda").manual_seed(11)
    weight = (
        torch.randn(4608, 8192, device="cuda", generator=generator).bfloat16() * 0.02
    )
    # As weight_loader.py loads the model: inside the weights region.
    saver = saver_module.TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.region(tag="weights", enable_cpu_backup=True):
        fp8.prepare(weight)
    assert fp8.weight is not None and fp8.scale is not None
    # The conversion runs inside the weights region and opens no other.
    assert in_region == [(False, ["weights"])]
    assert regions == []


@requires_gpu
@pytest.mark.skipif(
    current_platform().is_cdna4, reason="gfx950 has the skinny FP8 GEMM"
)
def test_dense_fp8_check_refuses_where_no_fp8_gemm_serves() -> None:
    """Off gfx950 the check refuses with its own message, not a registry
    error from the row quantizer it does not run."""
    fp8 = module._DenseFp8Weight(
        "qkv_proj",
        True,
        module._DENSE_FP8_QKV_MIN_ROWS,
        module._DENSE_FP8_MAX_ROWS,
    )
    with pytest.raises(
        ValueError, match="no weight-streaming FP8 GEMM serves the qkv_proj projection"
    ):
        fp8.check(torch.zeros(4608, 8192, dtype=torch.bfloat16, device="cuda"))


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the row quantizer is gfx950-only"
)
def test_the_fp8_probe_has_the_row_quantizers_layout() -> None:
    """The check probes with what the row quantizer would return."""
    for rows in (17, 33, 128):
        codes, scales = module._quantize_rows_fp8(
            torch.randn(rows, 8192, device="cuda").bfloat16()
        )
        probe_codes, probe_scales = module._row_fp8_probe(
            rows, 8192, torch.device("cuda")
        )
        for real, probe in ((codes, probe_codes), (scales, probe_scales)):
            assert (real.dtype, real.shape, real.stride()) == (
                probe.dtype,
                probe.shape,
                probe.stride(),
            )


@requires_gpu
def test_dense_fp8_monokernel_refuses_a_limit_inside_the_qkv_window(
    bf16_default_dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 40-row monokernel limit is inside qkv's window (from 33 rows): the
    flag is refused there, before any FP8 copy."""
    for key, setting in (
        ("chunked_prefill_size", 8192),
        ("max_cudagraph_capture_size", 64),
        ("max_num_seqs", 64),
        ("speculative_algorithm", None),
    ):
        monkeypatch.setitem(module.global_server_args_dict, key, setting)
    monkeypatch.setattr(module, "MONOKERNEL_MAX_ROWS", 40)
    model = _loaded(_tiny_model())
    model.model.config.decode_monokernel = True
    monkeypatch.setitem(module.global_server_args_dict, "dense_fp8_small_m", "qkv")
    with pytest.raises(ValueError, match="which starts at 33 rows"):
        model.post_quant_warmup()
    for layer in model.model.layers:
        assert layer.self_attn.qkv_proj.dense_fp8.weight is None


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the skinny BF16 GEMM is gfx950-only"
)
@pytest.mark.parametrize("ranks", [4, 8])
def test_gathered_projection_warmup_covers_its_gemms(
    monkeypatch: pytest.MonkeyPatch, bf16_default_dtype, ranks: int
) -> None:
    """A gathered projection's warm-up leaves none of its GEMMs to compile.

    After its local-GEMM warm-up, its GEMM at any row count compiles no decode
    or skinny GEMM binary: the pre-expert projection's [1024, 8192] columns at
    TP4 (the decode GEMM at 9-32 rows, with another config from 17 rows, and
    the skinny GEMM at 33-128) and [512, 8192] at TP8 (the decode GEMM
    only)."""
    import importlib.util
    from pathlib import Path

    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import mm, skinny

    helper_path = (
        Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
    )
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    monkeypatch.setattr(
        module.process_group_manager, "get_device_process_group", lambda group: group
    )
    monkeypatch.setattr(module.KimiK3LatentDownOp, "initialize", lambda **kwargs: None)
    hidden, latent = 8192, 4096
    with torch.device("cuda"):
        linear = module._MuseGatheredLinear(
            input_size=hidden,
            output_size=latent,
            prefix="model.layers.0.mlp.pre_expert_proj",
            tp_rank=1,
            tp_size=ranks,
            tp_group=tuple(range(ranks)),
            layer_id=0,
            layer_count=2,
            replicate_for_owned_rows=True,
            workspace_rows=module._GATHER_MXFP4_MAX_ROWS,
        )
    with torch.no_grad():
        linear.weight.normal_(std=hidden**-0.5)
    weight = linear._local_weight()
    assert tuple(weight.shape) == (latent // ranks, hidden)

    def project(rows: int) -> None:
        linear._project(torch.randn(rows, hidden, device="cuda"), weight, None)

    helpers.assert_warmup_covers(
        (
            mm.gluon_mm_a16w16_medium_gfx950,
            skinny.gluon_mm_a16w16_skinny_gfx950,
            skinny.gluon_mm_a16w16_skinny_reduce_gfx950,
        ),
        linear.warm_local_gemm,
        project,
        range(2, 129),
    )


@pytest.mark.skipif(
    not current_platform().is_cdna4,
    reason="the router + decode GEMM launch is gfx950-only",
)
@pytest.mark.parametrize("width", [512, 1024])
def test_router_with_mm_warmup_covers_every_shared_row_count(
    monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    """The router's warm-up covers every row count of the shared launch.

    After it, with this rank's pre-expert columns, the shared launch at any
    row count it serves compiles nothing, including rows past 16, which a
    large warm-up extend does not run through it."""
    import importlib.util
    from pathlib import Path

    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32 import router_gemv

    helper_path = (
        Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test/utils.py"
    )
    spec = importlib.util.spec_from_file_location("kernel_test_utils", helper_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    monkeypatch.setitem(module.global_server_args_dict, "numerics", "auto")
    hidden, experts = 8192, 256
    with torch.device("cuda"):
        router = module.MuseSparkRouter(
            hidden_size=hidden, num_experts=experts, multiplier=1.0, solution=None
        )
    router.weight.data.normal_(0.0, hidden**-0.5)
    router.process_weights_after_loading(router)
    columns = torch.randn(width, hidden, dtype=torch.bfloat16, device="cuda")
    served = []

    def launch(rows: int) -> None:
        x = torch.randn(rows, hidden, dtype=torch.float32, device="cuda")
        a = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        if router.supports_with_mm(x, a, columns):
            served.append(rows)
            router.forward_with_mm(x, a, columns, a.new_empty((rows, width)))

    helpers.assert_warmup_covers(
        (router_gemv.gluon_fp32_router_gemv_mm_a16w16_gfx950,),
        lambda: router.warm_with_mm(columns, 128),
        launch,
        range(1, 129),
    )
    # The sweep reached the launch past its first 16-row bucket.
    assert max(served) > 16


def test_router_with_mm_warmup_refuses_an_unprepared_weight() -> None:
    """The router's warm-up raises before its weight is prepared.

    Its forward raises too. Skipping instead would skip the shared launch at
    every row count and leave those compiles to serving."""
    router = module.MuseSparkRouter(
        hidden_size=256, num_experts=16, multiplier=1.0, solution=None
    )
    columns = torch.zeros(64, 256, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="not prepared"):
        router.warm_with_mm(columns, 128)


@requires_gpu
@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the split-K router GEMV is gfx950-only"
)
@pytest.mark.parametrize(("solution", "parts"), [(None, True), ("triton", False)])
def test_router_parts_stand_in_only_for_the_split_k_router(
    monkeypatch: pytest.MonkeyPatch, solution: str | None, parts: bool
) -> None:
    """route_and_quantize adds the split-K router's parts on its prepared
    weight, so another router keeps its own launch, and so does a router whose
    weight is not prepared yet."""
    monkeypatch.setitem(module.global_server_args_dict, "numerics", "auto")
    with torch.device("cuda"):
        router = module.MuseSparkRouter(
            hidden_size=8192, num_experts=256, multiplier=1.0, solution=solution
        )
    assert not router.supports_split_k_parts()
    router.process_weights_after_loading(router)
    assert router.supports_split_k_parts() == parts


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
