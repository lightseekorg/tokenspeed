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

"""Front fusion through the attention-DP MoE block with unloaded experts."""

import math
import os
import sys

import pytest
import torch
from tokenspeed_kernel.ops.moe import try_latent_moe_input_projections
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cuda import kimi3_latent_front
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="the fused front and the CuTe DSL MegaMoE runner are NVIDIA-only",
)

from tokenspeed.runtime.configs.kimi_k3_config import KimiLinearConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution import forward_step
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.moe.topk import TopKOutputFormat
from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend
from tokenspeed.runtime.models import kimi_k3

#: Largest row count the test drives through the block.
MAX_ROWS = 32768


class UnloadedExperts(nn.Module):
    """Replace missing expert weights/EP ranks while exercising real dense layers."""

    def __init__(self, *, top_k, num_experts, hidden_size, **kwargs):
        super().__init__()
        self.plan = {"weight_dtype": "bf16", "a2a_backend": "none"}
        self.supports_precomputed_topk = True
        self.topk_weights_dtype = torch.float32
        self.sorted_route_rows: frozenset[int] = frozenset()
        self.num_experts = num_experts
        self.activation = torch.empty(MAX_ROWS, hidden_size, dtype=torch.bfloat16)
        self.scales = torch.empty(MAX_ROWS, hidden_size // 16, dtype=torch.uint8)
        self.ids = torch.empty(MAX_ROWS, top_k, dtype=torch.int64)
        self.weights = torch.empty(MAX_ROWS, top_k, dtype=torch.float32)

    def input_buffers(self, tokens, capacity):
        return (
            self.activation[:tokens],
            self.scales[:tokens],
            self.ids[:tokens],
            self.weights[:tokens],
        )

    def prepare_mega_moe_inputs(self, *args):
        return None

    def forward(
        self,
        *,
        hidden_states,
        topk_output,
        num_global_tokens,
        max_num_tokens_per_gpu,
        do_finalize,
        out=None,
        defer_topk_reduce=False,
        routing_prepared=None,
        routing_staged,
    ):
        assert out is None and not defer_topk_reduce and not routing_staged
        factor = (
            topk_output.topk_weights.float()
            * (1.0 + topk_output.topk_ids.float() / self.num_experts)
        ).sum(-1, keepdim=True)
        return (hidden_states.float() * factor).to(hidden_states.dtype)


def build_layer(monkeypatch, *, alt_stream):
    """An attention-DP Kimi-K3 MoE block with packed projection weights."""
    if not (current_platform().is_nvidia and kimi3_latent_front.available()):
        pytest.skip("requires an SM100/SM103 device")
    # Imported after the skip: the CuTe DSL runner needs the NVIDIA toolchain.
    from tokenspeed_kernel.thirdparty.cute_dsl.mega_moe import runner

    monkeypatch.setattr(kimi_k3, "MoELayer", UnloadedExperts)
    monkeypatch.setattr(runner, "get_runner", lambda plan, experts, **kwargs: experts)
    monkeypatch.setattr(kimi_k3, "get_moe_backend", lambda: MoeBackend.MEGA_MOE)
    monkeypatch.setattr(kimi_k3, "get_all2all_backend", lambda: All2AllBackend.NONE)
    monkeypatch.setenv("TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE", "1")
    mapping = Mapping(rank=0, world_size=2, attn_dp_size=2, moe_ep_size=2)
    config = KimiLinearConfig(
        hidden_size=7168,
        routed_expert_hidden_size=3584,
        moe_intermediate_size=6144,
        num_shared_experts=1,
        num_experts=896,
        num_experts_per_token=16,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            layer = kimi_k3.KimiLinearMoE(
                config=config,
                mapping=mapping,
                layer_index=1,
                model_scope="front_test",
                moe_block_count=1,
                quant_config=None,
                prefix="moe",
                alt_stream=alt_stream,
            )
    finally:
        torch.set_default_dtype(dtype)
    # Weight loading packs the three projections into one tensor, which is
    # what lets the generic packed kernels match the inputs.
    layer.pack_input_projection_weights()
    return layer


def test_repacking_after_a_live_update_keeps_the_packed_storage(monkeypatch):
    layer = build_layer(monkeypatch, alt_stream=None)
    packed = layer.packed_input_projection_weight
    gate_rows = layer.gate.weight.shape[0]
    shared = layer.shared_experts.gate_up_proj
    updated_shared = torch.randn_like(shared.weight)
    with torch.no_grad():
        # One loader writes its row view in place, another rebinds the data.
        layer.gate.weight.fill_(0.5)
        shared.weight.data = updated_shared

    layer.pack_input_projection_weights()

    assert layer.packed_input_projection_weight is packed
    assert torch.equal(packed[:gate_rows], torch.full_like(packed[:gate_rows], 0.5))
    assert torch.equal(packed[-shared.weight.shape[0] :], updated_shared)
    assert shared.weight.data_ptr() == packed[-shared.weight.shape[0] :].data_ptr()


def forward_context(rows):
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        global_num_tokens=[rows, rows],
    )


def init_parameters(layer, rows):
    torch.manual_seed(271 + rows)
    for parameter in layer.parameters():
        if parameter.ndim == 1:
            parameter.fill_(1.0)
        else:
            parameter.normal_(std=1.0 / math.sqrt(parameter.shape[-1]))
    layer.gate.e_score_correction_bias.zero_()
    hidden = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16) * 0.25
    prefix = torch.randn_like(hidden)
    return hidden, prefix


@pytest.mark.parametrize("rows", [64, 2048, 8192, 32768])
def test_attention_dp_front_preserves_routing_and_output(monkeypatch, rows):
    layer = build_layer(monkeypatch, alt_stream=None)
    ctx = forward_context(rows)
    with torch.no_grad():
        hidden, prefix = init_parameters(layer, rows)

        def reference():
            logits = layer.gate(hidden)
            routing = layer.topk(
                hidden,
                logits,
                output_format=TopKOutputFormat.STANDARD,
                num_token_non_padded=None,
                expert_location_dispatch_info=None,
                out=(layer.experts.weights[:rows], layer.experts.ids[:rows]),
            )
            latent, _ = layer.routed_expert_down_proj(hidden)
            routed = layer.experts(
                hidden_states=latent,
                topk_output=routing,
                num_global_tokens=2 * rows,
                max_num_tokens_per_gpu=rows,
                do_finalize=True,
                routing_staged=False,
            )
            if layer.routed_expert_norm is not None:
                routed = layer.routed_expert_norm(routed)
            shared = layer.shared_experts(hidden, down_out=None)
            return layer.routed_expert_up_proj.forward_add3(
                routed,
                prefix,
                shared,
                norm_weight=None,
                eps=None,
            )

        fused = try_latent_moe_input_projections(
            hidden,
            layer.gate.weight,
            layer.routed_expert_down_proj.weight,
            layer.shared_experts.gate_up_proj.weight,
            gate_clamp=4.0,
            up_clamp=25.0,
        )
        # Below the fused front's row bound no fused kernel matches on NVIDIA
        # (the generic packed Triton kernel is AMD-only), so the block keeps
        # the separate projections.
        assert (fused is not None) == (rows >= 2048)
        expected = reference()
        actual = layer(hidden, prefix, 2 * rows, rows, ctx, prefix_is_sharded=False)
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(
                hidden, prefix, 2 * rows, rows, ctx, prefix_is_sharded=False
            )
        hidden.normal_(std=0.125)
        graph.replay()
        torch.testing.assert_close(captured, reference(), atol=1e-2, rtol=1e-2)


def test_attention_dp_front_and_shared_work_finish_before_their_consumers(monkeypatch):
    """Delay each stream to expose missing front-to-shared and shared-to-MoE waits."""
    rows = 2048
    layer = build_layer(monkeypatch, alt_stream=torch.cuda.Stream())
    ctx = forward_context(rows)
    monkeypatch.setattr(forward_step, "_is_cuda_graph_phase", True)
    monkeypatch.setattr(forward_step, "_is_capture_mode", True)
    front = kimi_k3.try_latent_moe_input_projections

    def delayed_front(*args, **kwargs):
        torch.cuda._sleep(2_000_000_000)
        return front(*args, **kwargs)

    monkeypatch.setattr(kimi_k3, "try_latent_moe_input_projections", delayed_front)
    with torch.no_grad():
        hidden, prefix = init_parameters(layer, rows)
        shared = layer.shared_experts(hidden, down_out=None)
        logits, latent, activated = front(
            hidden,
            layer.gate.weight,
            layer.routed_expert_down_proj.weight,
            layer.shared_experts.gate_up_proj.weight,
            gate_clamp=4.0,
            up_clamp=25.0,
        )
        routing = layer.topk(
            hidden,
            logits,
            output_format=TopKOutputFormat.STANDARD,
            num_token_non_padded=None,
            expert_location_dispatch_info=None,
            out=(layer.experts.weights[:rows], layer.experts.ids[:rows]),
        )
        routed = layer.experts(
            hidden_states=latent,
            topk_output=routing,
            num_global_tokens=2 * rows,
            max_num_tokens_per_gpu=rows,
            do_finalize=True,
            routing_staged=False,
        )
        if layer.routed_expert_norm is not None:
            routed = layer.routed_expert_norm(routed)
        expected = layer.routed_expert_up_proj.forward_add3(
            routed, prefix, shared, norm_weight=None, eps=None
        )
        shared_done = torch.zeros(1, device="cuda")
        observed = torch.empty_like(shared_done)
        shared_down = kimi_k3.kimi3_shared_down_projection

        def delayed_shared_down(*args, **kwargs):
            output = shared_down(*args, **kwargs)
            torch.cuda._sleep(20_000_000)
            shared_done.fill_(1)
            return output

        def observe_shared_completion(module, args):
            observed.copy_(shared_done)

        monkeypatch.setattr(
            kimi_k3, "kimi3_shared_down_projection", delayed_shared_down
        )
        layer.experts.register_forward_pre_hook(observe_shared_completion)
        actual = layer(hidden, prefix, 2 * rows, rows, ctx, prefix_is_sharded=False)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        assert observed.item() == 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(
                hidden, prefix, 2 * rows, rows, ctx, prefix_is_sharded=False
            )
        shared_done.zero_()
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=1e-2, rtol=1e-2)
        assert observed.item() == 1
