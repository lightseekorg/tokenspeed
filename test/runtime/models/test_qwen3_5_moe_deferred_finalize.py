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

"""The Qwen3.5 MoE block's deferred finalize; only the GPU experts are replaced."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from tokenspeed.runtime.configs.qwen3_5_text_base_config import Qwen3_5BaseTextConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.moe import utils as moe_utils
from tokenspeed.runtime.layers.moe.deferred_output import DeferredSharedGateMoEOutput
from tokenspeed.runtime.layers.moe.topk import TopKOutputFormat
from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.models import qwen3_5_moe
from tokenspeed.runtime.models.qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the finalize kernels require a GPU"
)


class TokenOrderExperts(nn.Module):
    """Stand-in for GPU experts: expert e computes (e + 1) * x per route, and
    defers its FP32 slot-order finalize as the gfx950 A4W4 kernel does."""

    def __init__(self, *, num_experts, hidden_size, **kwargs):
        super().__init__()
        self.num_experts = num_experts
        self.topk_output_format = TopKOutputFormat.STANDARD
        self.deferred_finalize_is_slot_sum = True

    def forward(self, *, hidden_states, topk_output, do_finalize, **kwargs):
        ids, weights = topk_output.topk_ids, topk_output.topk_weights
        routes = hidden_states[:, None, :] * (ids[..., None] + 1).to(
            hidden_states.dtype
        )
        routes = routes.reshape(-1, hidden_states.shape[1])
        if not do_finalize:
            return routes, weights.float(), None
        acc = torch.zeros_like(hidden_states, dtype=torch.float32)
        for slot in range(ids.shape[1]):
            acc += routes.view(*ids.shape, -1)[:, slot].float() * weights[:, slot, None]
        return acc.to(hidden_states.dtype)


def _block(defers: bool) -> Qwen3_5MoeSparseMoeBlock:
    config = Qwen3_5BaseTextConfig(
        hidden_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    mapping = Mapping(
        rank=0,
        world_size=1,
        attn_tp_size=1,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
    )
    with (
        patch.object(moe_utils, "MOE_BACKEND", MoeBackend.AUTO),
        patch.object(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE),
        patch.object(qwen3_5_moe, "MoELayer", TokenOrderExperts),
    ):
        block = Qwen3_5MoeSparseMoeBlock(config, mapping)
    block.experts.deferred_finalize_is_slot_sum = defers
    block = block.to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.uniform_(-0.1, 0.1)
    return block


def _ctx(tokens: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        input_num_tokens=tokens,
        forward_mode=None,
        output_layout=None,
        global_num_tokens=[tokens],
    )


@pytest.mark.parametrize("tokens", [1, 5, 32])
@torch.inference_mode()
def test_deferred_output_finalizes_to_forward(tokens):
    torch.manual_seed(7)
    block = _block(defers=True)
    x = torch.randn(tokens, 64, device="cuda", dtype=torch.bfloat16)
    ctx = _ctx(tokens)
    total, capacity = block.comm_manager.get_num_tokens(ctx)
    expected = block(x, total, capacity, ctx)
    deferred = block.forward_deferring_finalize(x, total, capacity, ctx)
    assert isinstance(deferred, DeferredSharedGateMoEOutput)
    assert torch.equal(deferred.finalize(), expected)


@torch.inference_mode()
def test_experts_without_slot_sum_finalize_in_the_block():
    torch.manual_seed(11)
    block = _block(defers=False)
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    ctx = _ctx(4)
    total, capacity = block.comm_manager.get_num_tokens(ctx)
    output = block.forward_deferring_finalize(x, total, capacity, ctx)
    assert isinstance(output, torch.Tensor)
    assert torch.equal(output, block(x, total, capacity, ctx))


class FusingExperts(TokenOrderExperts):
    """Token-order experts whose kernel can also run the shared expert, as the
    gfx950 A4W4 launch does: once fused, a deferred launch returns the shared
    expert's token rows (here ``x / 2``) after the route rows."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.plan = {"fuse_shared_expert": object()}
        self.fused_weights = None

    def process_weights_after_loading(self, module) -> None:
        del module

    def fuse_shared_expert(self, gate_up, gate_up_scale, down, down_scale) -> bool:
        self.fused_weights = (gate_up, gate_up_scale, down, down_scale)
        return True

    def forward(self, *, hidden_states, topk_output, do_finalize, **kwargs):
        if self.fused_weights is None:
            return super().forward(
                hidden_states=hidden_states,
                topk_output=topk_output,
                do_finalize=do_finalize,
                **kwargs,
            )
        assert not do_finalize
        routes, weights, _ = super().forward(
            hidden_states=hidden_states,
            topk_output=topk_output,
            do_finalize=False,
            **kwargs,
        )
        return torch.cat([routes, hidden_states * 0.5]), weights, None


class HalfInput(nn.Module):
    """The shared expert ``FusingExperts`` computes once fused."""

    def forward(self, hidden_states):
        return hidden_states * 0.5


def _mxfp4_shared_block():
    config = Qwen3_5BaseTextConfig(
        hidden_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    mapping = Mapping(
        rank=0,
        world_size=1,
        attn_tp_size=1,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
    )
    with (
        patch.object(moe_utils, "MOE_BACKEND", MoeBackend.AUTO),
        patch.object(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE),
        patch.object(qwen3_5_moe, "MoELayer", FusingExperts),
    ):
        block = Qwen3_5MoeSparseMoeBlock(
            config,
            mapping,
            Mxfp4Config(
                is_checkpoint_mxfp4_serialized=True,
                use_dynamic_mxfp4_activations=True,
            ),
        )
    block = block.to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for parameter in block.parameters():
            if parameter.is_floating_point():
                parameter.uniform_(-0.1, 0.1)
    return block


@pytest.mark.parametrize("tokens", [1, 5, 32])
@torch.inference_mode()
def test_fused_shared_expert_rows_follow_the_routes(tokens):
    torch.manual_seed(13)
    block = _mxfp4_shared_block()
    shared = block.shared_expert
    loaded = shared.gate_up_proj.weight.data.clone()
    block.process_weights_after_loading(block)
    assert block.shared_expert_fused
    # The kernel got its own copy of the loaded weights; the projection's
    # stay as loaded for the decode monokernel.
    fused_gate_up = block.experts.fused_weights[0]
    assert torch.equal(fused_gate_up, loaded)
    assert fused_gate_up.data_ptr() != shared.gate_up_proj.weight.data_ptr()
    assert torch.equal(shared.gate_up_proj.weight.data, loaded)
    x = torch.randn(tokens, 64, device="cuda", dtype=torch.bfloat16)
    ctx = _ctx(tokens)
    total, capacity = block.comm_manager.get_num_tokens(ctx)
    deferred = block.forward_deferring_finalize(x, total, capacity, ctx)
    assert isinstance(deferred, DeferredSharedGateMoEOutput)
    assert deferred.route_outputs.shape == (tokens * 2, 64)
    assert deferred.route_rows is None
    assert torch.equal(deferred.shared_output, x * 0.5)

    # An unfused block with the same routed experts and a shared expert that
    # computes the same rows gives the same bits.
    block.experts.fused_weights = None
    block.shared_expert_fused = False
    block.shared_expert = HalfInput()
    assert torch.equal(deferred.finalize(), block(x, total, capacity, ctx))


@torch.inference_mode()
def test_fused_shared_expert_refuses_the_kernel_finalize():
    # The kernel's own finalize would add the shared rows without the gate.
    block = _mxfp4_shared_block()
    block.process_weights_after_loading(block)
    block.experts.deferred_finalize_is_slot_sum = False
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    ctx = _ctx(4)
    total, capacity = block.comm_manager.get_num_tokens(ctx)
    with pytest.raises(RuntimeError, match="deferred gate-add finalize"):
        block(x, total, capacity, ctx)
