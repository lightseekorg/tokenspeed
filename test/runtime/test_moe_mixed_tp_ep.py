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

"""Mixed MoE TP x EP without all-to-all: the ServerArgs layout rules, the
partials of real TP2 x EP2 MoE layers against one unsharded layer, and the
refusal of a kernel that does not declare the split."""

from __future__ import annotations

import itertools
import os
import sys
from dataclasses import dataclass
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import KernelRegistry

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.layers.moe import expert as expert_module
from tokenspeed.runtime.layers.moe import utils as moe_utils
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.loader import build_moe_checkpoint_loader
from tokenspeed.runtime.layers.moe.schema import ExpertCheckpointSchema
from tokenspeed.runtime.layers.moe.topk import (
    BypassedTopKOutput,
    StandardTopKOutput,
    TopKConfig,
)
from tokenspeed.runtime.layers.moe.utils import (
    All2AllBackend,
    MoeBackend,
    RoutingMethodType,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.quantization.nvfp4 import Nvfp4Config
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

TOP_K, EXPERTS, HIDDEN, INTERMEDIATE, TOKENS = 8, 32, 512, 256, 64
TP, EP = 2, 2
SCHEMA = ExpertCheckpointSchema(
    gate_proj_name="w1", up_proj_name="w3", down_proj_name="w2"
)


class TestServerArgs:
    def test_mixed_tp_ep_without_all_to_all_or_attention_dp(self):
        args = ServerArgs(
            model="x", world_size=8, attn_tp_size=8, ep_size=2, moe_tp_size=4
        )
        assert (args.mapping.moe.tp_size, args.mapping.moe.ep_size) == (4, 2)
        assert args.all2all_backend == "none"

    def test_mixed_tp_ep_refuses_an_all_to_all(self):
        with pytest.raises(ValueError, match="only with --all2all-backend none"):
            ServerArgs(
                model="x",
                world_size=8,
                attn_tp_size=8,
                ep_size=2,
                moe_tp_size=4,
                all2all_backend="deepep",
            )

    def test_mixed_tp_ep_refuses_attention_dp(self):
        with pytest.raises(ValueError, match="without attention DP"):
            ServerArgs(
                model="x",
                world_size=8,
                attn_tp_size=4,
                data_parallel_size=2,
                ep_size=2,
                moe_tp_size=4,
            )


def _runs_here(kernel: str) -> bool:
    spec = KernelRegistry.get().get_by_name(kernel)
    return (
        torch.cuda.is_available()
        and spec is not None
        and spec.capability.satisfied_by(current_platform())
    )


@dataclass(frozen=True)
class Case:
    """A kernel declaring supports_mixed_tp_ep and how a layer selects it."""

    kernel: str
    backend: MoeBackend
    quant: str
    activation: str
    routing: str

    @property
    def routes_only(self) -> bool:
        """Whether the kernel returns unfinalized routes for the caller to finalize."""
        return self.kernel == "triton_bf16_routes_moe_apply"


CASES = [
    Case(
        "flashinfer_trtllm_mxfp4_situ_moe_apply",
        MoeBackend.FLASHINFER_TRTLLM,
        "mxfp4",
        "situ",
        "precomputed_topk",
    ),
    Case(
        "flashinfer_trtllm_mxfp4_situ_moe_apply",
        MoeBackend.FLASHINFER_TRTLLM,
        "mxfp4",
        "situ",
        "kernel_routing",
    ),
    Case(
        "flashinfer_trtllm_nvfp4_moe_apply",
        MoeBackend.FLASHINFER_TRTLLM,
        "nvfp4",
        "silu",
        "kernel_routing",
    ),
    Case(
        "flashinfer_trtllm_nvfp4_routed_moe_apply",
        MoeBackend.FLASHINFER_TRTLLM,
        "nvfp4",
        "silu",
        "precomputed_topk",
    ),
    Case(
        "flashinfer_trtllm_nvfp4_situ_routed_moe_apply",
        MoeBackend.FLASHINFER_TRTLLM,
        "nvfp4",
        "situ",
        "precomputed_topk",
    ),
    Case(
        "flashinfer_trtllm_fp8_moe_apply",
        MoeBackend.FLASHINFER_TRTLLM,
        "fp8",
        "silu",
        "kernel_routing",
    ),
    Case(
        "flashinfer_trtllm_fp8_routed_moe_apply",
        MoeBackend.FLASHINFER_TRTLLM,
        "fp8",
        "swiglu",
        "precomputed_topk",
    ),
    Case(
        "flashinfer_cutlass_unquant_moe_apply",
        MoeBackend.FLASHINFER_CUTLASS,
        "bf16",
        "silu",
        "precomputed_topk",
    ),
    Case(
        "triton_bf16_routes_moe_apply",
        MoeBackend.TRITON,
        "bf16",
        "silu",
        "precomputed_topk",
    ),
    Case(
        "marlin_mxfp4_precomputed_moe_apply",
        MoeBackend.MARLIN,
        "mxfp4",
        "situ",
        "precomputed_topk",
    ),
]


def _projection(
    quant: str, rows: int, cols: int, generator: torch.Generator
) -> dict[str, torch.Tensor]:
    """One expert projection's checkpoint tensors, scaled to keep outputs near unit size."""
    if quant == "bf16":
        weight = (
            torch.randn(rows, cols, dtype=torch.float32, generator=generator)
            * cols**-0.5
        )
        return {"weight": weight.to(torch.bfloat16)}
    if quant == "fp8":
        blocks = torch.rand(
            rows // 128, cols // 128, dtype=torch.float32, generator=generator
        )
        return {
            "weight": torch.randn(
                rows, cols, dtype=torch.float32, generator=generator
            ).to(torch.float8_e4m3fn),
            "weight_scale_inv": (0.5 + blocks) * cols**-0.5,
        }
    codes = torch.randint(
        0, 256, (rows, cols // 2), dtype=torch.uint8, generator=generator
    )
    if quant == "mxfp4":
        # E8M0 block scales of 2**-9 to 2**-2.
        exponents = torch.randint(
            118, 126, (rows, cols // 32), dtype=torch.uint8, generator=generator
        )
        return {"weight": codes, "weight_scale": exponents}
    block_scales = 0.5 + torch.rand(
        rows, cols // 16, dtype=torch.float32, generator=generator
    )
    return {
        "weight": codes,
        "weight_scale": block_scales.to(torch.float8_e4m3fn),
        "weight_scale_2": torch.tensor(cols**-0.5 / 3),
        "input_scale": torch.tensor(1.0),
    }


def _checkpoint(quant: str, generator: torch.Generator) -> dict[str, torch.Tensor]:
    shapes = {
        "w1": (INTERMEDIATE, HIDDEN),
        "w3": (INTERMEDIATE, HIDDEN),
        "w2": (HIDDEN, INTERMEDIATE),
    }
    return {
        f"experts.{expert}.{proj}.{name}": tensor
        for expert in range(EXPERTS)
        for proj, (rows, cols) in shapes.items()
        for name, tensor in _projection(quant, rows, cols, generator).items()
    }


def _quant_config(quant: str) -> QuantizationConfig | None:
    if quant == "bf16":
        return None
    if quant == "fp8":
        return Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        )
    if quant == "mxfp4":
        return Mxfp4Config(ignored_layers=[], is_checkpoint_mxfp4_serialized=True)
    return Nvfp4Config()


def _layer(
    case: Case,
    checkpoint: dict[str, torch.Tensor],
    *,
    tp_rank: int,
    tp_size: int,
    ep_rank: int,
    ep_size: int,
) -> MoELayer:
    """A layer of the case's kernel, loaded through the real checkpoint loader."""
    with torch.device("cuda"):
        layer = MoELayer(
            top_k=TOP_K,
            num_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            quant_config=_quant_config(case.quant),
            layer_index=0,
            prefix="layers.0.mlp",
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=ep_rank,
            ep_size=ep_size,
            activation=case.activation,
            activation_situ_beta=4.0 if case.activation == "situ" else None,
            activation_situ_linear_beta=25.0 if case.activation == "situ" else None,
            routing_config={
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 1.0,
                "normalize_topk_weights": True,
                "correction_bias": torch.zeros(EXPERTS, dtype=torch.float32),
                "routing_method_type": RoutingMethodType.DeepSeekV3,
            },
            routing_mode=case.routing,
            requires_deferred_finalize=case.routes_only,
            # FlashInfer's TRT-LLM MXFP4 SiTU kernel runs MXFP8 activations.
            internal_activation_dtype_override=(
                "fp8"
                if case.kernel == "flashinfer_trtllm_mxfp4_situ_moe_apply"
                else None
            ),
            input_dtype=torch.bfloat16,
        )
    assert layer.plan["apply_kernel_name"] == case.kernel
    loader = build_moe_checkpoint_loader(
        params_dict={
            f"experts.{name}": param for name, param in layer.named_parameters()
        },
        expert_schema=SCHEMA,
        num_experts=EXPERTS,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    for name, tensor in checkpoint.items():
        if loader.matches(name):
            loader.load(name, tensor.cuda())
    layer.process_weights_after_loading(layer)
    return layer


def shard_partials(
    case: Case, seed: int
) -> tuple[torch.Tensor, dict[tuple[int, int], torch.Tensor]]:
    """The unsharded layer's output and each (EP rank, TP rank) layer's partial, in FP32."""
    generator = torch.Generator().manual_seed(seed)
    checkpoint = _checkpoint(case.quant, generator)
    hidden_states = torch.randn(
        TOKENS, HIDDEN, dtype=torch.float32, generator=generator
    ).to(device="cuda", dtype=torch.bfloat16)
    router_logits = torch.randn(
        TOKENS, EXPERTS, dtype=torch.float32, generator=generator
    ).cuda()
    topk_weights, topk_ids = torch.sigmoid(router_logits).topk(TOP_K, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)

    def forward(layer: MoELayer) -> torch.Tensor:
        if case.routing == "kernel_routing":
            routing = BypassedTopKOutput(
                hidden_states,
                router_logits,
                TopKConfig(top_k=TOP_K, router_topk="fused", router_bias_space="score"),
            )
        else:
            routing = StandardTopKOutput(
                topk_weights.to(layer.topk_weights_dtype),
                topk_ids.to(torch.int32),
                None,
            )
        if case.routes_only:
            routes, weights, _ = layer(
                hidden_states,
                routing,
                TOKENS,
                TOKENS,
                do_finalize=False,
                routing_staged=False,
            )
            routes = routes.view(TOKENS, TOP_K, HIDDEN).float()
            return (routes * weights.float().unsqueeze(-1)).sum(1)
        return layer(
            hidden_states, routing, TOKENS, TOKENS, routing_staged=False
        ).float()

    reference = forward(
        _layer(case, checkpoint, tp_rank=0, tp_size=1, ep_rank=0, ep_size=1)
    )
    partials = {
        (ep_rank, tp_rank): forward(
            _layer(
                case,
                checkpoint,
                tp_rank=tp_rank,
                tp_size=TP,
                ep_rank=ep_rank,
                ep_size=EP,
            )
        )
        for ep_rank, tp_rank in itertools.product(range(EP), range(TP))
    }
    return reference, partials


@pytest.fixture
def bf16_default_dtype():
    """Unquantized experts take the default dtype, BF16 when serving."""
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield
    torch.set_default_dtype(dtype)


@pytest.mark.parametrize(
    "case", CASES, ids=[f"{case.kernel}-{case.routing}" for case in CASES]
)
@torch.inference_mode()
def test_tp_ep_partials_sum_to_the_unsharded_layer(
    monkeypatch: pytest.MonkeyPatch, bf16_default_dtype: None, case: Case
) -> None:
    if not _runs_here(case.kernel):
        pytest.skip(f"{case.kernel} does not run on this device")
    monkeypatch.setattr(moe_utils, "MOE_BACKEND", case.backend)
    monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE)
    reference, partials = shard_partials(case, seed=0)
    total = sum(partials.values())
    # Each partial and the reference round their BF16 route rows and outputs once.
    tolerance = 2**-6 * reference.abs().amax().item()
    torch.testing.assert_close(total, reference, rtol=0, atol=tolerance)
    # Dropping any one shard misses the reference by far more than the tolerance.
    for shard, partial in partials.items():
        assert (total - partial - reference).abs().amax() > 8 * tolerance, shard


@pytest.mark.skipif(
    not _runs_here("flashinfer_cutlass_nvfp4_moe_apply"),
    reason="FlashInfer's CUTLASS NVFP4 MoE does not run on this device",
)
def test_cutlass_nvfp4_refuses_mixed_tp_ep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(moe_utils, "MOE_BACKEND", MoeBackend.FLASHINFER_CUTLASS)
    monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE)
    with pytest.raises(ValueError, match="does not declare supports_mixed_tp_ep"):
        MoELayer(
            top_k=TOP_K,
            num_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            quant_config=Nvfp4Config(),
            layer_index=0,
            prefix="layers.0.mlp",
            tp_rank=0,
            tp_size=TP,
            ep_rank=0,
            ep_size=EP,
            activation="silu",
            routing_mode="precomputed_topk",
            input_dtype=torch.bfloat16,
        )


@pytest.mark.skipif(
    not _runs_here("deep_gemm_mxfp4_mega_moe_apply"),
    reason="DeepGEMM's MXFP4 MegaMoE does not run on this device",
)
def test_mega_moe_refuses_mixed_tp_ep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(moe_utils, "MOE_BACKEND", MoeBackend.MEGA_MOE)
    monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", All2AllBackend.NONE)
    monkeypatch.setitem(
        global_server_args_dict,
        "mapping",
        Mapping(rank=0, world_size=4, attn_tp_size=4, moe_tp_size=TP, moe_ep_size=EP),
    )
    # The single test process has no EP process group for MegaMoE to hold.
    monkeypatch.setattr(
        expert_module.pg_manager, "get_device_process_group", mock.Mock()
    )
    with pytest.raises(ValueError, match="does not declare supports_mixed_tp_ep"):
        MoELayer(
            top_k=TOP_K,
            num_experts=EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            quant_config=Mxfp4Config(
                ignored_layers=[], is_checkpoint_mxfp4_serialized=True
            ),
            layer_index=0,
            prefix="layers.0.mlp",
            tp_rank=0,
            tp_size=TP,
            ep_rank=0,
            ep_size=EP,
            activation="silu",
            routing_mode="precomputed_topk",
            persistent_max_num_tokens_per_gpu=TOKENS,
            input_dtype=torch.bfloat16,
        )
