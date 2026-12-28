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

"""Small GLM-5.4 configs and models that the glm_loop tests share."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.glm_loop_config import GlmLoopConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers import rotary_embedding
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.utils.env import global_server_args_dict

if current_platform().is_cdna4 and not torch.cuda.is_available():
    # The vision import probes the Triton driver even for a text-only model.
    from tokenspeed_kernel._triton import triton

    with patch.object(type(triton.runtime.driver), "active") as driver:
        driver.get_current_target.return_value.backend = "hip"
        from tokenspeed.runtime.models import glm_loop
else:
    from tokenspeed.runtime.models import glm_loop


def _text_config(**overrides):
    text = dict(
        dtype="bfloat16",
        vocab_size=256,
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=64,
        num_hidden_layers=3,
        num_nextn_predict_layers=1,
        loop_layers=1,
        loop_cycles=2,
        loop_swa_window=128,
        kv_lora_rank=512,
        q_lora_rank=2048,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        index_head_dim=128,
        index_n_heads=32,
        index_topk=2048,
        max_position_embeddings=2048,
        rope_parameters=dict(
            rope_type="default", rope_theta=10000, mrope_section=[8, 12, 12]
        ),
    )
    return text | overrides


def _small_config(**overrides):
    return GlmLoopConfig(
        text_config=_text_config(
            **dict(
                hidden_size=128,
                intermediate_size=128,
                hidden_act="silu",
                first_k_dense_replace=1,
                n_routed_experts=None,
                rms_norm_eps=1e-6,
                num_attention_heads=1,
                num_key_value_heads=1,
                loop_prelude_layers=1,
                q_lora_rank=128,
                kv_lora_rank=128,
                qk_nope_head_dim=128,
                v_head_dim=128,
                index_n_heads=1,
            )
            | overrides
        )
    )


def _plan_routes(layer):
    from tokenspeed_kernel.ops.moe.block_scaled import block_scaled_moe_routes_plan

    routes = block_scaled_moe_routes_plan(
        formats=("mxfp8", "mxfp8"),
        hidden=6144,
        intermediate=256,
        device=torch.device("cuda"),
        solution="gluon",
    )
    layer.mlp.experts.plan["block_scaled_routes"] = replace(routes, w13_tiled=True)


@pytest.fixture
def target(monkeypatch):
    if not current_platform().is_cdna4:
        pytest.skip("requires the gfx950 route plan")
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=8, dense_tp_size=8, moe_tp_size=8, nnodes=1
    )
    monkeypatch.setitem(global_server_args_dict, "mapping", mapping)
    monkeypatch.setitem(global_server_args_dict, "enable_memory_saver", False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    # get_rope shares its tables, and a GPU test moves them to its device.
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    monkeypatch.setattr(
        glm_loop, "prepare_fp8_linear_weight_scales", lambda model: None
    )
    config = GlmLoopConfig(
        text_config=_text_config(
            loop_prelude_layers=1,
            loop_cycles=3,
            hidden_act="silu",
            intermediate_size=12288,
            rms_norm_eps=1e-5,
            indexer_types=["full", "shared", "full"],
            indexer_rope_interleave=True,
            first_k_dense_replace=1,
            n_routed_experts=256,
            n_shared_experts=1,
            moe_intermediate_size=2048,
            moe_router_dtype="float32",
            topk_method="noaux_tc",
            n_group=1,
            topk_group=1,
            num_experts_per_tok=8,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
    )
    assert not config.text_config.decode_monokernel
    config.text_config.decode_monokernel = True
    quant = Mxfp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[1, 32])
    with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
        model = glm_loop.GlmLoopForConditionalGeneration(
            config, mapping, quant, is_multimodal_active=False
        )
        for layer in model.model.layers:
            attn = layer.self_attn
            attn.w_kc = torch.empty(8, 512, 192).transpose(1, 2)
            attn.w_vc = torch.empty(8, 256, 512).transpose(1, 2)
            if attn.indexer is not None:
                attn.indexer.set_wk_weights_proj_loaded()
    for layer in model.model.layers[1:]:
        _plan_routes(layer)
    return model


@pytest.fixture
def draft(target, monkeypatch):
    """The draft of ``target``, and its regular build. The models have no
    memory, so packing the draft compiles nothing."""
    from tokenspeed.runtime.models import glm_loop_monokernel as mk

    monkeypatch.setattr(mk, "_compile_draft_launches", lambda layer, device: None)
    models = []
    for switch in (True, False):
        target.config.decode_monokernel = switch
        with torch.device("meta"), set_default_torch_dtype(torch.bfloat16):
            model = glm_loop.GlmLoopForConditionalGenerationNextN(
                target.config, target.mapping, target.quant_config
            )
        models.append(model)
    target.config.decode_monokernel = True
    decoder = models[0].model.decoder
    _plan_routes(decoder)
    with torch.device("meta"):
        w_kc = torch.empty(8, 512, 192, dtype=torch.bfloat16)
    decoder.self_attn.w_kc = w_kc.transpose(1, 2)
    decoder.self_attn.indexer.set_wk_weights_proj_loaded()
    return models


class CpuComm:
    def get_num_tokens(self, ctx):
        return ctx.input_num_tokens, ctx.input_num_tokens

    def input_reduce_norm(self, x, residual, *, ctx):
        return x, torch.zeros_like(x)

    def post_attn_reduce_norm(self, x, residual, ctx):
        return x, residual

    def pre_mlp_comm_keeps_rows(self, ctx):
        return False

    def pre_mlp_comm(self, x, ctx):
        return x + 1

    def should_fuse(self, num_tokens, *, ctx):
        return False

    def post_mlp_fused(self, x, residual, ctx):
        return x + 3, residual

    def reduce_output(self, x, residual, ctx):
        return x, residual

    def final_norm(self, x, residual, ctx, norm):
        return x, residual
