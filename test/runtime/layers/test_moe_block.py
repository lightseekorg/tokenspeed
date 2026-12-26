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

"""MoEBlock adds the shared expert to the routed experts' output."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.platform import current_platform
from torch import nn
from transformers import PretrainedConfig

from tokenspeed.runtime.configs.glm53_flash_config import Glm53FlashTextConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution import forward_step
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows
from tokenspeed.runtime.layers.mlp import GatedMLP
from tokenspeed.runtime.layers.moe.block import MoEBlock, MoEBlockFusion
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.topk import TopK
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config, Mxfp8Config
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
from tokenspeed.runtime.models import deepseek_v3
from tokenspeed.runtime.models.deepseek_v3 import DeepseekV3MLP, DeepseekV3MoE
from tokenspeed.runtime.models.glm53_flash import Glm53FlashMoE

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

_HIDDEN = 1024
_INTERMEDIATE = 256
_EXPERTS = 8
_TOP_K = 2


def _block(fusions, alt_stream) -> MoEBlock:
    """A softmax-routed block on BF16 weights seeded the same for every call."""
    generator = torch.Generator().manual_seed(0)

    def randn(*shape):
        return (torch.randn(*shape, generator=generator) * 0.05).to(
            "cuda", torch.bfloat16
        )

    dense = Mapping(rank=0, world_size=1).dense
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        gate = nn.Linear(_HIDDEN, _EXPERTS, bias=False)
        experts = MoELayer(
            top_k=_TOP_K,
            num_experts=_EXPERTS,
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            quant_config=None,
            layer_index=0,
            prefix="model.layers.0.mlp",
        )
        shared = GatedMLP.tensor_parallel(
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            activation=SiluAndMul(),
            tp_rank=dense.tp_rank,
            tp_size=dense.tp_size,
            tp_group=dense.tp_group,
            reduce_results=False,
            fusions=(),
            quant_config=None,
            prefix="model.layers.0.mlp.shared_experts",
        )
    topk = TopK(
        top_k=_TOP_K,
        renormalize=True,
        output_format=experts.topk_output_format,
        router_bias_space="score",
    )
    gate.weight.data.copy_(randn(_EXPERTS, _HIDDEN))
    for e in range(_EXPERTS):
        for shard_id in ("w1", "w3"):
            w = randn(_INTERMEDIATE, _HIDDEN)
            experts.w13_weight.weight_loader(experts.w13_weight, w, shard_id, e)
        w2 = randn(_HIDDEN, _INTERMEDIATE)
        experts.w2_weight.weight_loader(experts.w2_weight, w2, "w2", e)
    experts.process_weights_after_loading(experts)
    shared.gate_up_proj.weight.data.copy_(randn(2 * _INTERMEDIATE, _HIDDEN))
    shared.down_proj.weight.data.copy_(randn(_HIDDEN, _INTERMEDIATE))
    return MoEBlock(gate, topk, experts, shared, alt_stream, fusions)


def _sigmoid_routed_block(fusions) -> MoEBlock:
    """A block whose biased sigmoid router a fused router kernel can serve."""
    experts_count, top_k = 128, 8
    generator = torch.Generator().manual_seed(1)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        gate = nn.Linear(_HIDDEN, experts_count, bias=False)
        experts = MoELayer(
            top_k=top_k,
            num_experts=experts_count,
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            quant_config=None,
            layer_index=0,
            prefix="model.layers.0.mlp",
        )
    gate.weight.data.copy_(
        (torch.randn(experts_count, _HIDDEN, generator=generator) * 0.05).to(
            "cuda", torch.bfloat16
        )
    )
    bias = (torch.randn(experts_count, generator=generator) * 0.01).cuda()
    topk = TopK(
        top_k=top_k,
        renormalize=True,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        correction_bias=bias,
        routed_scaling_factor=2.5,
        output_format=experts.topk_output_format,
        router_bias_space="score",
    )
    experts.process_weights_after_loading(experts)
    return MoEBlock(gate, topk, experts, None, None, fusions)


@torch.no_grad()
def test_fused_router_topk_selects_like_router_and_topk() -> None:
    block = _sigmoid_routed_block((MoEBlockFusion.ROUTER_TOPK,))
    if block.experts.support_routing:
        # These experts route the logits themselves (BF16 experts on NVIDIA),
        # so the block keeps the router and leaves top-k to them.
        assert not block.router_topk_fused
        pytest.skip("this GPU's experts route tokens themselves")
    assert block.router_topk_fused
    x = _input(4)
    fused = block.fused_router_topk_output(x, None)
    if fused is None:
        pytest.skip("no fused router top-k kernel serves this GPU")
    separate = block.topk(x, block.gate(x))

    # The fused kernel rounds the logits to BF16 like the separate GEMM; only
    # its FP32 accumulation order differs, which can flip a near tie.
    order, ref_order = fused.topk_ids.argsort(-1), separate.topk_ids.argsort(-1)
    ids = fused.topk_ids.gather(1, order)
    ref_ids = separate.topk_ids.gather(1, ref_order)
    same = (ids == ref_ids).all(dim=-1)
    assert same.float().mean().item() >= 0.75
    torch.testing.assert_close(
        fused.topk_weights.gather(1, order)[same],
        separate.topk_weights.gather(1, ref_order)[same].float(),
        atol=2.0**-7,
        rtol=2.0**-7,
    )


def test_fusions_off_keep_router_and_shared_expert() -> None:
    block = _block(
        (MoEBlockFusion.ROUTER_TOPK, MoEBlockFusion.SHARED_EXPERT_IN_ROUTED), None
    )
    # Softmax routing has no fused router kernel, and BF16 routed experts
    # cannot take the shared expert into their launch.
    assert not block.router_topk_fused
    block.process_weights_after_loading(block)
    assert not block.shared_expert_fused


def _input(rows: int, seed: int = 0) -> torch.Tensor:
    x = torch.randn(rows, _HIDDEN, generator=torch.Generator().manual_seed(seed))
    return x.to("cuda", torch.bfloat16)


@torch.no_grad()
@pytest.mark.parametrize("rows", [1, 77])
def test_adds_shared_expert_to_routed_experts(rows: int) -> None:
    block = _block((), None)
    x = _input(rows)

    routed = block.experts(
        hidden_states=x,
        topk_output=block.topk(x, block.gate(x)),
        num_global_tokens=rows,
        max_num_tokens_per_gpu=rows,
        routing_staged=False,
    )
    assert torch.equal(block(x, rows, rows), routed + block.shared_experts(x))


@torch.no_grad()
def test_calls_an_input_only_shared_expert() -> None:
    """Shared experts whose forward takes only the input (DeepSeek-V3's MLP)
    keep working when no producer FP8 rows are passed."""
    block = _block((), None)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        shared = DeepseekV3MLP(
            hidden_size=_HIDDEN,
            intermediate_size=_INTERMEDIATE,
            hidden_act="silu",
            mapping=Mapping(rank=0, world_size=1),
            is_shared_expert=True,
            batch_invariant=False,
        )
    shared.gate_up_proj.weight.data.copy_(block.shared_experts.gate_up_proj.weight)
    shared.down_proj.weight.data.copy_(block.shared_experts.down_proj.weight)
    block.shared_experts = shared
    x = _input(13)

    routed = block.experts(
        hidden_states=x,
        topk_output=block.topk(x, block.gate(x)),
        num_global_tokens=13,
        max_num_tokens_per_gpu=13,
        routing_staged=False,
    )
    assert torch.equal(block(x, 13, 13), routed + shared(x))


@torch.no_grad()
def test_writes_block_output_into_destination() -> None:
    """A caller-owned destination (producer-direct all-reduce memory) receives
    the bits the block returns otherwise."""
    block = _block((), None)
    x = _input(13)
    expected = block(x, 13, 13)
    out = torch.full((13, _HIDDEN), float("nan"), device="cuda", dtype=torch.bfloat16)

    actual = block(x, 13, 13, out=out)

    assert actual is out
    assert torch.equal(out, expected)


@torch.no_grad()
@pytest.mark.parametrize("fusions", [(), (MoEBlockFusion.FINALIZE_ADD_SHARED,)])
def test_empty_input(fusions) -> None:
    assert _block(fusions, None)(_input(0), 0, 0).shape == (0, _HIDDEN)


@torch.no_grad()
def test_refuses_quantized_rows_without_a_shared_expert() -> None:
    block = _sigmoid_routed_block(())
    x = _input(4)
    rows = GroupFp8Rows.empty(4, _HIDDEN, x.device)
    for forward in (block.forward, block.forward_deferred_combine):
        with pytest.raises(ValueError, match="need the separate shared expert"):
            forward(x, 4, 4, shared_input_fp8=rows)


@torch.no_grad()
def test_fused_finalize_matches_separate_kernels() -> None:
    block = _block((MoEBlockFusion.FINALIZE_ADD_SHARED,), None)
    if not block.experts.supports_deferred_cuda_finalize:
        pytest.skip("the MoE backend on this GPU finalizes its own rows")
    x = _input(77)
    expected = _block((), None)(x, 77, 77)

    out = block(x, 77, 77)

    # The fused epilogue rounds routed plus shared once, so only close.
    torch.testing.assert_close(out, expected, atol=2**-6, rtol=2**-7)


@torch.no_grad()
def test_graph_overlaps_shared_expert_bitwise(monkeypatch) -> None:
    # The shared expert runs on the auxiliary stream only under CUDA graphs.
    block = _block((MoEBlockFusion.FINALIZE_ADD_SHARED,), torch.cuda.Stream())
    x = _input(33)
    expected = block(x, 33, 33)

    static = torch.zeros_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    monkeypatch.setattr(forward_step, "_is_cuda_graph_phase", True)
    with torch.cuda.stream(stream):
        block(static, 33, 33)
    torch.cuda.current_stream().wait_stream(stream)
    monkeypatch.setattr(forward_step, "_is_capture_mode", True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = block(static, 33, 33)
    static.copy_(x)
    graph.replay()

    assert torch.equal(out, expected)


# GLM-5.3 MTP batches: drafts of 1-64 requests, and verifies of 4, 6 or 8
# tokens a request (draft lengths 3, 5 and 7).
_GLM_DRAFT_AND_VERIFY_TOKENS = sorted(
    {
        requests * tokens
        for requests in (1, 2, 4, 8, 16, 32, 64)
        for tokens in (1, 4, 6, 8)
    }
)
# The fused router GEMM + top-k beats the router GEMM and the top-k kernel up
# to 16 tokens and ties them to 32; beyond, its token tiles re-read the router
# weight too often.
_GLM_FUSED_ROUTER_MAX_TOKENS = 32


def _quark_mxfp4_config() -> Mxfp4Config:
    """The W4A4 MXFP4 quantization of the GLM-5.3 Quark checkpoints."""
    e8m0 = {
        "dtype": "fp4",
        "qscheme": "per_group",
        "ch_axis": -1,
        "group_size": 32,
        "scale_format": "e8m0",
        "scale_calculation_mode": "even",
    }
    return Mxfp4Config.from_config(
        {
            "quant_method": "quark",
            "global_quant_config": {
                "input_tensors": {**e8m0, "is_dynamic": True},
                "weight": {**e8m0, "is_dynamic": False},
            },
            "exclude": ["lm_head", "model.layers.3.mlp.gate"],
            "export": {"pack_method": "reorder", "weight_format": "real_quantized"},
        }
    )


def _tp_mapping(tp_size: int) -> Mapping:
    """Rank 0 of a ``tp_size`` group running attention and the MoE in TP."""
    return Mapping(
        rank=0,
        world_size=tp_size,
        attn_tp_size=tp_size,
        attn_kvp_size=1,
        attn_qcp_size=1,
        attn_dp_size=1,
        dense_tp_size=tp_size,
        dense_dp_size=1,
        moe_tp_size=tp_size,
        moe_ep_size=1,
        moe_dp_size=1,
        vision_tp_size=1,
        vision_dp_size=tp_size,
        linear_attn_tp_size=tp_size,
        pp_size=1,
        pp_layer_partition=None,
        nprocs_per_node=tp_size,
        nnodes=1,
        base_gpu_id=0,
        gpu_id_step=1,
    )


def _load_random_weights(block: MoEBlock) -> None:
    """Random weights (E2M1 codes and E8M0 scales around 2**-6, E4M3 weights
    with block scales around 0.01), post-load processed in the loader's
    order."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    for name, param in block.named_parameters():
        shape = param.shape
        if param.dtype == torch.uint8:
            values = torch.randint(118, 124, shape, device="cuda", generator=generator)
        elif param.dtype == torch.float8_e4m3fn:
            values = torch.randn(shape, device="cuda", generator=generator) * 0.5
        elif name.endswith("scale_inv"):
            values = (
                torch.rand(shape, device="cuda", generator=generator) * 0.01 + 0.005
            )
        else:
            values = torch.randn(shape, device="cuda", generator=generator) * 0.02
        param.data.copy_(values.to(param.dtype))
    # The loader's post-load pass: every module's quant-method hook, then its
    # own, the block before its children.
    for module in block.modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(module)
        process = getattr(module, "process_weights_after_loading", None)
        if process is not None:
            process(module)


def _glm_moe(tp_size: int, quant_config) -> DeepseekV3MoE:
    """GLM-5's MoE on rank 0 of a ``tp_size`` group, built and post-load
    processed as the server builds it."""
    config = PretrainedConfig(
        hidden_size=6144,
        hidden_act="silu",
        n_routed_experts=256,
        n_shared_experts=1,
        moe_intermediate_size=2048,
        num_experts_per_tok=8,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        norm_topk_prob=True,
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        block = DeepseekV3MoE(
            config,
            _tp_mapping(tp_size),
            quant_config,
            layer_index=3,
            prefix="model.layers.3.mlp",
            float32_router_logits=False,
        )
    _load_random_weights(block)
    return block


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the A4W4 MoE kernels are gfx950-only"
)
@pytest.mark.parametrize("tp_size", [4, 8])
@torch.no_grad()
def test_glm_mtp_batches_take_the_a4w4_block(tp_size: int) -> None:
    """Every GLM-5.3 draft and verify batch runs the A4W4 experts with the
    shared expert in the routed launch, the combine left to the fused
    all-reduce, and, where it is faster, the fused router, which also
    prepares the experts' routing ahead of them. At TP4 (512 intermediate
    values a rank) the deferred-finalize EP kernel also serves the layer, and
    once took it for every batch size."""
    # amd/GLM-5.3-Quark-MXFP4-AttnFP8
    block = _glm_moe(tp_size, _quark_mxfp4_config())
    assert (
        block.experts.plan["apply_kernel_name"] == "gluon_mxfp4_a4w4_moe_apply_gfx950"
    )
    assert block.shared_expert_fused
    assert block.router_topk_fused
    generator = torch.Generator(device="cuda").manual_seed(1)
    for tokens in _GLM_DRAFT_AND_VERIFY_TOKENS:
        assert block.defers_combine(tokens), tokens
        fused_router = tokens <= _GLM_FUSED_ROUTER_MAX_TOKENS
        # Only the fused router fills the prepared routing.
        prepared = block.experts.prepare_routing(tokens)
        assert (prepared is not None) == fused_router, tokens
        x = torch.randn(
            tokens, 6144, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        fused = block.fused_router_topk_output(x, prepared)
        assert (fused is not None) == fused_router, tokens


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the MXFP8 routes are gfx950-only"
)
@torch.no_grad()
def test_mxfp8_decode_batches_leave_their_combine_to_the_all_reduce() -> None:
    """The MXFP8 experts leave weighted slot rows and the separate shared
    expert its own rows; their finalize is the block's output, bit for bit."""
    quant = Mxfp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[1, 32])
    block = _glm_moe(8, quant)
    assert block.shared_experts is not None
    assert not block.defers_combine(0) and not block.defers_combine(129)
    generator = torch.Generator(device="cuda").manual_seed(1)
    for tokens in (1, 4, 16, 63, 64, 128):
        assert block.defers_combine(tokens)
        x = torch.randn(
            tokens, 6144, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        expected = block(x, tokens, tokens)
        output = block.forward_deferred_combine(x, tokens, tokens)
        assert output.route_outputs.shape == (tokens * 8, 6144)
        assert (output.route_weights == 1).all()
        shared = block.shared_experts(x)
        assert output.shared_outputs.view(torch.int16).equal(shared.view(torch.int16))
        finalized = output.finalize()
        assert finalized.view(torch.int16).equal(expected.view(torch.int16)), tokens


def _glm_flash_moe(tp_size: int) -> Glm53FlashMoE:
    """GLM-5.3-Flash's MoE (288 experts over 4096) on rank 0 of a ``tp_size``
    group, built and post-load processed as the server builds it
    (amd/GLM-5.3-Flash-Quark-MXFP4)."""
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        block = Glm53FlashMoE(
            Glm53FlashTextConfig(),
            _tp_mapping(tp_size),
            _quark_mxfp4_config(),
            layer_index=3,
            prefix="model.layers.3.mlp",
        )
    _load_random_weights(block)
    return block


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the A4W4 MoE kernels are gfx950-only"
)
@pytest.mark.parametrize("tp_size", [4, 8])
@torch.no_grad()
def test_glm_flash_routes_mtp_batches_through_the_fused_router(tp_size: int) -> None:
    """GLM-5.3-Flash draft and verify batches up to the fused router's token
    limit route in one launch that also prepares the A4W4 experts' routing;
    larger batches take the router and top-k modules through the same
    ``route`` entry."""
    block = _glm_flash_moe(tp_size)
    assert (
        block.experts.plan["apply_kernel_name"] == "gluon_mxfp4_a4w4_moe_apply_gfx950"
    )
    assert block.router_topk_fused
    generator = torch.Generator(device="cuda").manual_seed(1)
    for tokens in _GLM_DRAFT_AND_VERIFY_TOKENS:
        x = torch.randn(
            tokens, 4096, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        topk_output, prepared = block.route(x)
        separate = block.topk(x, block.router_logits(x))
        if tokens > _GLM_FUSED_ROUTER_MAX_TOKENS:
            assert prepared is None, tokens
            assert torch.equal(topk_output.topk_ids, separate.topk_ids), tokens
            assert torch.equal(topk_output.topk_weights, separate.topk_weights)
            continue
        assert prepared is not None, tokens
        # Only the logits' FP32 summation order differs from the router GEMM,
        # which can flip a near tie.
        ids = topk_output.topk_ids.sort(-1).values
        same = (ids == separate.topk_ids.sort(-1).values).all(-1)
        assert same.float().mean().item() >= 0.9, tokens

        def experts(routing_prepared):
            return block.experts(
                hidden_states=x,
                topk_output=topk_output,
                num_global_tokens=tokens,
                max_num_tokens_per_gpu=tokens,
                routing_prepared=routing_prepared,
                routing_staged=False,
            )

        # The experts read the launch's quantized tokens and expert grouping
        # instead of running their prep launch, bit for bit.
        assert torch.equal(experts(prepared), experts(None)), tokens


def test_glm_flash_gate_keeps_bf16_logits(monkeypatch) -> None:
    """The config declares a float32 router, but the fused router and the
    decode monokernel of this model use BF16 logits, so the gate does too."""
    config = Glm53FlashTextConfig()
    assert config.moe_router_dtype == "float32"
    with set_default_torch_dtype(torch.bfloat16), torch.device("meta"):
        gate = Glm53FlashMoE(
            config,
            _tp_mapping(8),
            _quark_mxfp4_config(),
            layer_index=3,
            prefix="model.layers.3.mlp",
        ).gate
    assert not gate.float32_logits
    calls = []
    monkeypatch.setattr(
        deepseek_v3, "mm", lambda a, b, **options: calls.append(options) or a @ b.T
    )
    monkeypatch.setattr(deepseek_v3, "_platform", SimpleNamespace(is_amd=True))
    gate.use_dsv3_router_gemm = False
    gate.weight = nn.Parameter(torch.randn(4, 8).to(torch.bfloat16))
    logits = gate(torch.randn(3, 8).to(torch.bfloat16))
    assert logits.dtype == torch.bfloat16
    assert calls == [{}]


def _glm_flash_moe_and_reference(tp_size: int, quant) -> tuple[Glm53FlashMoE, MoEBlock]:
    """GLM-5.3-Flash's MoE on rank 0 of a ``tp_size`` group (288 experts of
    2048 intermediate values, top 8, SwiGLU clamped at 10), built and
    post-load processed as the server builds it, and the same layer with the
    same weights as a block that fuses only the router and top-k, so both
    blocks select the same experts with the same weights."""
    blocks = []
    for fused in (True, False):
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            block = Glm53FlashMoE(
                Glm53FlashTextConfig(),
                _tp_mapping(tp_size),
                quant,
                layer_index=3,
                prefix="model.layers.3.mlp",
            )
        if not fused:
            block = MoEBlock(
                block.gate,
                block.topk,
                block.experts,
                block.shared_experts,
                None,
                (MoEBlockFusion.ROUTER_TOPK,),
            )
        _load_random_weights(block)
        blocks.append(block)
    return blocks[0], blocks[1]


# GLM-5.3-Flash K3 MTP verify batches (4 tokens a request): one request takes
# the A4W4 decode stages, 48 the block stages.
_GLM53_FLASH_VERIFY_TOKENS = (4, 192)


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the A4W4 MoE kernels are gfx950-only"
)
@pytest.mark.parametrize("tp_size", [4, 8])
@torch.no_grad()
def test_glm53_flash_mxfp4_runs_the_shared_expert_in_the_routed_launch(
    tp_size: int,
) -> None:
    """amd/GLM-5.3-Flash-Quark-MXFP4's shared expert (512 intermediate values
    a rank at TP4, 256 at TP8) runs inside the A4W4 routed launch with the
    clamped SwiGLU, writing the block output into a caller's destination,
    and matches the separate MXFP4 shared expert added to the routed output
    up to the separate path's BF16 rounding of the SwiGLU."""
    fused, separate = _glm_flash_moe_and_reference(tp_size, _quark_mxfp4_config())
    # Without the fusion both blocks would run the same separate shared expert
    # and match trivially.
    assert fused.shared_expert_fused
    generator = torch.Generator(device="cuda").manual_seed(1)
    for tokens in _GLM53_FLASH_VERIFY_TOKENS:
        x = torch.randn(
            tokens, 4096, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        expected = separate(x, tokens, tokens)
        out = torch.full_like(expected, float("nan"))

        actual = fused(x, tokens, tokens, out=out)

        assert actual is out
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=2e-2)
        assert (actual == expected).float().mean().item() > 0.99, tokens


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the block-FP8 MoE kernels run on gfx950"
)
@torch.no_grad()
def test_glm53_flash_fp8_keeps_the_separate_shared_expert() -> None:
    """zai-org/GLM-5.3-Flash's block-FP8 shared expert stays outside the
    routed launch, so the block computes what a block fusing only the router
    and top-k does (up to the FP8 MoE kernel's own run-to-run accumulation
    order)."""
    quant = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    fused, separate = _glm_flash_moe_and_reference(4, quant)
    assert not fused.shared_expert_fused
    generator = torch.Generator(device="cuda").manual_seed(1)
    for tokens in _GLM53_FLASH_VERIFY_TOKENS:
        x = torch.randn(
            tokens, 4096, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        torch.testing.assert_close(
            fused(x, tokens, tokens),
            separate(x, tokens, tokens),
            atol=2**-12,
            rtol=2**-7,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
