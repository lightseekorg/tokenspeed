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

import functools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32, mm_mxfp8_swiglu_quantize_fp8
from tokenspeed_kernel.ops.moe import (
    EplbDispatch,
    ExpertDispatch,
    MaskedGateRouting,
    MegaMoEStagingBuffers,
    moe_topk,
)
from tokenspeed_kernel.ops.moe import record_expert_load as kernel_record_expert_load
from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.workspace import persistent_workspace_region
from torch import nn

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_step import get_is_capture_mode
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.topk import (
    ExpertLocationDispatchInfo,
    StandardTopKOutput,
    TopK,
    TopKOutput,
    record_expert_load,
    simulated_router_logits,
    topk_ids_logical_to_physical,
)
from tokenspeed.runtime.layers.moe.utils import RoutingMethodType, get_moe_backend
from tokenspeed.runtime.layers.quantization import Fp8Config, Mxfp4Config
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask
from tokenspeed.runtime.moe.expert_location import get_global_expert_location_metadata
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig


logger = logging.getLogger(__name__)


def _deepseek_v4_mega_moe_max_num_tokens() -> int:
    override = int(
        global_server_args_dict.get("deepseek_v4_mega_moe_max_num_tokens", 0) or 0
    )
    if override > 0:
        return override

    candidates = [
        global_server_args_dict.get("chunked_prefill_size", 0),
        global_server_args_dict.get("prefill_graph_max_tokens", 0),
        global_server_args_dict.get("max_cudagraph_capture_size", 0),
        global_server_args_dict.get("max_num_seqs", 0),
    ]
    return max([int(value or 0) for value in candidates] + [1])


def _random_expert_ids(
    param: torch.Tensor, generator: torch.Generator, num_experts: int
) -> None:
    """Give each token distinct experts, chosen uniformly at random."""
    scores = torch.rand(
        param.shape[0], num_experts, generator=generator, device=param.device
    )
    param.data.copy_(scores.topk(param.shape[1], dim=1).indices)


@dataclass(frozen=True)
class V41GateRows:
    """Per-stage inputs shared by the V4.1 layers using masked MegaGate."""

    valid: torch.Tensor
    random_rank: int | None
    single_replica_counts: torch.Tensor | None

    def routing(
        self, placement: ExpertLocationDispatchInfo | None
    ) -> MaskedGateRouting:
        dispatch = None
        if placement is not None:
            if self.random_rank is not None:
                # Native random MegaGate draws uniformly across [0, sum(num_valid)),
                # so pass the full replica counts (sum == num_physical_experts) to
                # balance load uniformly across all physical experts and EP ranks.
                dispatch = ExpertDispatch(
                    placement.partial_logical_to_all_physical_map,
                    placement.partial_logical_to_all_physical_map_num_valid,
                )
            else:
                # Static EP dispatch has already chosen the nearest physical copy for
                # this rank. Expose exactly one choice, including for redundant experts.
                physical = placement.partial_logical_to_rank_dispatch_physical_map
                assert physical is not None and self.single_replica_counts is not None
                dispatch = ExpertDispatch(
                    physical.unsqueeze(1), self.single_replica_counts
                )
        return MaskedGateRouting(self.valid, self.random_rank, dispatch)


class DeepseekV4MoEGate(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_index: int,
        hash_indices_dtype: torch.dtype = torch.int32,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.n_routed_experts, config.hidden_size)
        )
        self.is_hash_moe = layer_index < config.num_hash_layers
        if self.is_hash_moe:
            self.tid2eid = nn.Parameter(
                torch.empty(
                    config.vocab_size,
                    config.num_experts_per_tok,
                    dtype=hash_indices_dtype,
                ),
                requires_grad=False,
            )
            self.tid2eid.dummy_initializer = functools.partial(
                _random_expert_ids, num_experts=config.n_routed_experts
            )
            self.e_score_correction_bias = None
        elif getattr(config, "topk_method", None) == "noaux_tc":
            self.register_parameter("tid2eid", None)
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.register_parameter("tid2eid", None)
            self.e_score_correction_bias = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return dsv4_linear_fp32(
            hidden_states,
            self.weight,
        )


class DeepseekV4TopK(TopK):
    def __init__(
        self,
        top_k: int,
        renormalize: bool,
        correction_bias: torch.Tensor | None,
        routed_scaling_factor: float,
        hash_routing: bool,
        weights_dtype: torch.dtype,
    ) -> None:
        super().__init__(
            top_k=top_k,
            renormalize=renormalize,
            correction_bias=correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            # The correction bias is added to the sqrt-softplus scores.
            router_bias_space="score",
        )
        self.hash_routing = hash_routing
        self.weights_dtype = weights_dtype

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        routing_correction_bias: torch.Tensor | None = None,
        hash_indices_table: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> TopKOutput:
        correction_bias = (
            self.topk_config.correction_bias
            if routing_correction_bias is None
            else routing_correction_bias
        )
        if self.simulate_routing:
            router_logits = simulated_router_logits(router_logits)
        topk_weights, topk_ids = moe_topk(
            router_logits,
            self.topk_config.top_k,
            "sqrt_softplus",
            "hash" if self.hash_routing else "topk",
            self.topk_config.renormalize,
            self.topk_config.routed_scaling_factor,
            correction_bias=correction_bias,
            hash_indices_table=hash_indices_table,
            input_ids=input_ids,
            topk_weights_dtype=self.weights_dtype,
        )
        return StandardTopKOutput(topk_weights, topk_ids, router_logits)


def _takes_shared_rows(out: torch.Tensor | None, *inputs: torch.Tensor) -> bool:
    """Whether the shared expert can write its rows into out first.

    The routed kernel's BF16 output and the shared expert's down projection
    need a contiguous destination, and out must overlap none of the experts'
    inputs (the rows, and the shared expert's FP8 codes and scales), since the
    routed rows can land before the shared expert reads them.
    """
    if out is None or out.dtype != torch.bfloat16 or not out.is_contiguous():
        return False
    out_start, out_end = _byte_span(out)
    for tensor in inputs:
        start, end = _byte_span(tensor)
        if start < out_end and out_start < end:
            return False
    return True


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    """The device byte range a strided tensor covers; empty for no elements."""
    start = tensor.data_ptr()
    if tensor.numel() == 0:
        return start, start
    last = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return start, start + (last + 1) * tensor.element_size()


def _is_group32_fp8_projection(proj: nn.Module) -> bool:
    """Whether a projection holds E4M3 weights with UE8M0 [N, K / 32] scales."""
    method = proj.quant_method
    if not (
        isinstance(method, Fp8LinearMethod)
        and method.block_quant
        and method.quant_config.is_checkpoint_fp8_serialized
    ):
        return False
    weight = proj.weight
    scales = proj.weight_scale_inv
    return (
        weight.dtype == torch.float8_e4m3fn
        and scales.dtype == torch.uint8
        and scales.shape == (weight.shape[0], weight.shape[1] // 32)
    )


def _deepseek_v4_routed_expert_quant_config(
    config: PretrainedConfig,
    quant_config: QuantizationConfig,
) -> tuple[QuantizationConfig, bool]:
    # ``quant_method=fp8`` describes the model-wide quantization, but DeepSeek
    # V4 can still serialize routed experts as packed MXFP4. Prefer the explicit
    # expert contract so packed FP4 tensors are never allocated as block FP8.
    is_block_fp8 = isinstance(quant_config, Fp8Config) and (
        getattr(config, "expert_dtype", None) != "fp4"
    )
    if is_block_fp8:
        return quant_config, True
    return (
        Mxfp4Config(
            ignored_layers=quant_config.ignored_layers,
            is_checkpoint_mxfp4_serialized=True,
        ),
        False,
    )


class DeepseekV4MoE(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        layer_index: int,
        prefix: str,
        aux_stream: object | None = None,
        load_stream: torch.cuda.Stream | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.layer_index = layer_index
        self.n_shared_experts = config.n_shared_experts
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.scoring_func = getattr(config, "scoring_func", "sqrtsoftplus")
        if self.scoring_func != "sqrtsoftplus":
            raise ValueError(
                f"Unsupported DeepSeek V4 MoE scoring: {self.scoring_func}"
            )
        moe_backend = get_moe_backend()
        self.use_mega_moe = moe_backend.is_mega_moe()
        self.use_gluon_petit = moe_backend.is_gluon_petit()
        self.owns_ep_communication = self.use_mega_moe or self.use_gluon_petit
        self.stream_fork = StreamFork(aux_stream)
        self.load_stream_fork = StreamFork(load_stream)
        placement = get_global_expert_location_metadata()
        self.eplb_routing: tuple[EplbDispatch, ExpertLoadRowMask] | None = None
        self.static_dispatch: ExpertLocationDispatchInfo | None = None
        self._static_single_replica_counts: torch.Tensor | None = None
        physical_experts = config.n_routed_experts
        if placement is not None:
            if (
                not self.use_mega_moe
                or mapping.attn.tp_size != 1
                or global_server_args_dict["ep_dispatch_algorithm"] != "static"
            ):
                raise ValueError(
                    "V4.1 expert placement requires MegaMoE, attention TP1 and static replica dispatch"
                )
            if (
                placement.num_logical_experts != config.n_routed_experts
                or placement.ep_size != mapping.moe.ep_size
            ):
                raise ValueError(
                    "V4.1 expert placement does not match the routed expert geometry"
                )
            physical_experts = placement.num_physical_experts
            if (
                global_server_args_dict["enable_eplb"]
                and placement.physical_load is not None
            ):
                row_mask = placement.load_rows
                assert row_mask is not None and placement.physical_load is not None
                dispatch = EplbDispatch(
                    placement.logical_to_all_physical_map[layer_index],
                    placement.logical_to_all_physical_map_num_valid[layer_index],
                    placement.physical_load[layer_index],
                    row_mask.recording_enabled,
                    mapping.moe.ep_rank,
                )
                self.eplb_routing = dispatch, row_mask
            else:
                self.static_dispatch = ExpertLocationDispatchInfo.init_new(
                    layer_id=layer_index,
                    ep_dispatch_algorithm="static",
                    expert_location_metadata=placement,
                    all_to_all_ep=True,
                )
                physical = (
                    self.static_dispatch.partial_logical_to_rank_dispatch_physical_map
                )
                if physical is not None:
                    self._static_single_replica_counts = torch.ones(
                        physical.shape, dtype=torch.int32, device=physical.device
                    )
        if self.use_mega_moe:
            if mapping.moe.ep_size <= 1:
                raise ValueError("DeepSeek V4 MegaMoE requires expert parallelism.")
            if mapping.moe.tp_size != 1:
                raise ValueError("DeepSeek V4 MegaMoE does not support mixed TP/EP.")
            if physical_experts % mapping.moe.ep_size != 0:
                raise ValueError(
                    "DeepSeek V4 MegaMoE requires its expert slots divisible by EP size."
                )
        elif mapping.moe.ep_size > 1:
            if mapping.attn.tp_size not in (1, mapping.moe.tp_ep_size):
                raise ValueError(
                    "DeepSeek V4 normal EP requires attention TP size 1 or "
                    "attention TP size equal to the MoE TPxEP size."
                )
            if config.hidden_size % 256:
                raise ValueError(
                    "DeepSeek V4 normal EP requires hidden_size divisible by 256."
                )
        self.hash_indices_dtype = torch.int32
        self.gate = DeepseekV4MoEGate(
            config,
            layer_index,
            hash_indices_dtype=self.hash_indices_dtype,
        )

        if config.n_shared_experts is not None:
            # MegaMoE outputs are complete, so its shared expert stays dense and local.
            if self.use_mega_moe or self.use_gluon_petit:
                shared_tp_rank = mapping.dense.tp_rank
                shared_tp_size = mapping.dense.tp_size
                shared_tp_group = mapping.dense.tp_group
            else:
                shared_tp_rank = mapping.moe.tp_ep_rank
                shared_tp_size = mapping.moe.tp_ep_size
                shared_tp_group = mapping.moe.tp_ep_group
            self.shared_experts = GatedMLP.tensor_parallel(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size
                * config.n_shared_experts,
                activation=gated_activation(
                    config.hidden_act, getattr(config, "swiglu_limit", None)
                ),
                tp_rank=shared_tp_rank,
                tp_size=shared_tp_size,
                tp_group=shared_tp_group,
                reduce_results=False,
                fusions=(),
                quant_config=quant_config,
                prefix=add_prefix("shared_experts", prefix),
            )
        else:
            self.shared_experts = None
        # Set once MegaMoE runs the shared expert inside its own launch.
        self.shared_expert_fused = False

        if self.use_mega_moe and global_server_args_dict["moe_mxfp4_fp8_activation"]:
            raise ValueError(
                "--moe-mxfp4-fp8-activation selects the FlashInfer cutlass W4A8 "
                "MoE; it does not apply to MegaMoE"
            )
        routed_quant_config, _ = _deepseek_v4_routed_expert_quant_config(
            config, quant_config
        )
        self.experts = MoELayer(
            top_k=config.num_experts_per_tok,
            num_experts=physical_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=routed_quant_config,
            layer_index=layer_index,
            prefix=prefix,
            tp_rank=mapping.moe.tp_rank,
            tp_size=mapping.moe.tp_size,
            ep_rank=mapping.moe.ep_rank,
            ep_size=mapping.moe.ep_size,
            activation="swiglu",
            swiglu_limit=getattr(config, "swiglu_limit", None),
            with_bias=False,
            routing_mode="precomputed_topk",
            routing_config={
                "routed_scaling_factor": 1.0,
                "normalize_topk_weights": config.norm_topk_prob,
                "correction_bias": self.gate.e_score_correction_bias,
                "routing_method_type": RoutingMethodType.Renormalize,
            },
            persistent_max_num_tokens_per_gpu=(
                _deepseek_v4_mega_moe_max_num_tokens() if self.use_mega_moe else None
            ),
        )
        self.topk = DeepseekV4TopK(
            top_k=config.num_experts_per_tok,
            renormalize=self._renormalize_routing_weights(),
            correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            hash_routing=self.gate.tid2eid is not None,
            weights_dtype=self.experts.topk_weights_dtype,
        )

    def process_weights_after_loading(self, module: nn.Module) -> None:
        # Loaders call this once per module. The sharded-state loader calls it
        # before copying a saved state in, which then holds the fused layout,
        # as the routed experts' processing expects too.
        self.fuse_shared_expert()

    def fuse_shared_expert(self) -> None:
        """Hand the shared expert to MegaMoE when its kernel can run it.

        The shared expert's weights are then laid out in place for MegaMoE and
        its own forward is no longer used.
        """
        shared = self.shared_experts
        if not self.use_mega_moe or shared is None or self.shared_expert_fused:
            return
        gate_up, down = shared.gate_up_proj, shared.down_proj
        if (
            gate_up.weight.dtype != torch.float8_e4m3fn
            or down.weight.dtype != torch.float8_e4m3fn
        ):
            reason = (
                f"its weights are {gate_up.weight.dtype} and {down.weight.dtype}, "
                "not torch.float8_e4m3fn"
            )
        # MegaMoE clamps every expert with the routed experts' limit.
        elif shared.act_fn.swiglu_limit != self.experts.swiglu_arg.limit:
            reason = (
                f"its SwiGLU limit {shared.act_fn.swiglu_limit} differs from the "
                f"routed experts' {self.experts.swiglu_arg.limit}"
            )
        else:
            self.experts.process_weights_after_loading(self.experts)
            self.shared_expert_fused = self.experts.fuse_shared_expert(
                gate_up.weight.data,
                gate_up.weight_scale_inv.data,
                down.weight.data,
                down.weight_scale_inv.data,
            )
            if self.shared_expert_fused:
                return
            reason = (
                "the MegaMoE kernel does not take its weight shapes "
                f"{tuple(gate_up.weight.shape)} and {tuple(down.weight.shape)}"
            )
        logger.info(
            f"Layer {self.layer_index} runs its shared expert outside MegaMoE: "
            f"{reason}"
        )

    def warmup(self) -> None:
        warmup = self.experts.plan.get("warmup")
        if warmup is not None:
            if not self.experts._weights_processed:
                raise RuntimeError("MoE weights must be processed before warmup")
            if self.eplb_routing is None:
                warmup(self.experts.plan, self.experts)
            else:
                dispatch, _ = self.eplb_routing
                warmup(self.experts.plan, self.experts, eplb_dispatch=dispatch)

    def _routing_inputs(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if hidden_states.shape[0] == 0:
            router_logits = hidden_states.new_empty(
                (0, self.config.n_routed_experts), dtype=torch.float32
            )
        else:
            router_logits = self.gate(hidden_states)
        hash_indices_table = self.gate.tid2eid
        return (
            router_logits,
            self.gate.e_score_correction_bias,
            hash_indices_table,
            input_ids if hash_indices_table is not None else None,
        )

    def _renormalize_routing_weights(self) -> bool:
        return self.config.norm_topk_prob

    def mega_moe_staging_buffers(self, num_tokens: int) -> MegaMoEStagingBuffers | None:
        """MegaMoE's input views for a ``num_tokens``-row forward, or None.

        The producer that writes the FP8 codes also writes the fused shared
        expert's scales, so direct staging needs that expert in the launch.
        """
        if not self.use_mega_moe or not self.shared_expert_fused or num_tokens <= 0:
            return None
        return self.experts.mega_moe_staging_buffers(num_tokens)

    def _compute_topk_output(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        *,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> TopKOutput:
        router_logits, correction_bias, hash_indices_table, routing_input_ids = (
            self._routing_inputs(hidden_states, input_ids)
        )
        result = self.topk(
            hidden_states,
            router_logits,
            routing_correction_bias=correction_bias,
            hash_indices_table=hash_indices_table,
            input_ids=routing_input_ids,
        )
        if out is None:
            return result
        weights, ids = out
        weights.copy_(result.topk_weights)
        ids.copy_(result.topk_ids)
        return result._replace(topk_weights=weights, topk_ids=ids)

    def _fused_expert_dispatch(self) -> tuple[ExpertDispatch, int] | None:
        """Return fused MegaGate physical-slot dispatch tables, or None.

        Online EPLB exposes its multi-replica map with this rank's EP index so
        the fused router spreads tokens across replicas. Static placement
        exposes this rank's nearest physical slot per logical expert as a
        single-replica table.

        Returns:
            Pair ``(dispatch, ep_rank)`` for ``moe_topk(expert_dispatch=...)``,
            or None when routing remains in logical expert space.
        """
        if self.eplb_routing is not None:
            dispatch, _ = self.eplb_routing
            return dispatch, dispatch.source_rank
        if self.static_dispatch is None:
            return None
        physical = self.static_dispatch.partial_logical_to_rank_dispatch_physical_map
        if physical is None:
            return None
        counts = self._static_single_replica_counts
        if (
            counts is None
            or counts.shape != physical.shape
            or counts.device != physical.device
        ):
            if physical.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Static MegaGate replica counts must be initialized before capture"
                )
            with persistent_workspace_region():
                counts = torch.ones(
                    physical.shape, dtype=torch.int32, device=physical.device
                )
            self._static_single_replica_counts = counts
        return ExpertDispatch(physical.unsqueeze(1), counts), 0

    def _compute_staged_topk_output(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        routing_out: tuple[torch.Tensor, torch.Tensor],
        *,
        live_token_mask: torch.Tensor | None = None,
    ) -> TopKOutput | None:
        """The top-k a fused router wrote into ``routing_out``, or None.

        ``routing_out`` is MegaMoE's ``(topk_weights, topk_idx)`` views
        (``MegaMoEStagingBuffers.routing_out``). Optional ``live_token_mask``
        masks padded filler rows to ``-1`` IDs and zero weights inside the
        launch. V4 routes through separate logits and top-k, so nothing fills
        them; V4.1 overrides this.
        """
        return None

    def _forward_routed_experts(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool,
        *,
        low_latency: bool | None,
        x_quantized: tuple[torch.Tensor, ...] | None,
        routing_staged: bool,
        load_fork: StreamFork,
        out: torch.Tensor | None = None,
        out_addend: Callable[[torch.Tensor | None], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the routed experts with optional pre-staged MegaMoE inputs.

        See ``forward_mega_moe`` for the ``x_quantized`` and ``routing_staged``
        staging contract, and ``MoELayer.forward`` for ``out`` and
        ``out_addend``. Staged EPLB expert-load recording runs inside
        ``load_fork.branch()`` (inline when ``load_fork``'s scope is inactive,
        or on ``load_fork.aux_stream`` overlapping the routed experts and
        joining on scope exit).
        """
        routing_prepared = None
        if self.eplb_routing is not None:
            dispatch, row_mask = self.eplb_routing
            if routing_staged:
                # The fused router already wrote physical slots directly into
                # MegaMoE's symmetric buffer (masking filler rows to -1 during
                # CUDA-graph capture). Captured graphs keep the device-gated
                # load recorder so an open window counts replays accurately.
                capturing = (
                    hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
                )
                if capturing or not row_mask.is_recording_window_closed:
                    live_rows = row_mask.rows(topk_output.topk_ids.shape[0])
                    with load_fork.branch():
                        if load_fork.overlaps:
                            aux = load_fork.aux_stream
                            assert aux is not None
                            topk_output.topk_ids.record_stream(aux)
                            live_rows.record_stream(aux)
                        kernel_record_expert_load(
                            topk_output.topk_ids,
                            live_rows,
                            dispatch.physical_load,
                            recording_enabled=dispatch.recording_enabled,
                            override=None,
                            solution=None,
                        )
            else:
                routing_prepared = dispatch, row_mask.rows(
                    topk_output.topk_ids.shape[0]
                )
        elif self.static_dispatch is not None:
            if not routing_staged:
                ids = topk_ids_logical_to_physical(
                    topk_output.topk_ids, self.static_dispatch
                )
                topk_output = topk_output._replace(topk_ids=ids)
            record_expert_load(self.static_dispatch.load, topk_output.topk_ids)
        return self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=do_finalize,
            low_latency=low_latency,
            routing_prepared=routing_prepared,
            x_quantized=x_quantized,
            routing_staged=routing_staged,
            **({"out": out} if out is not None else {}),
            **({"out_addend": out_addend} if out_addend is not None else {}),
        )

    def _forward_shared_experts(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext | None = None,
        comm_manager: CommManager | None = None,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run the shared expert, from producer-quantized rows when supplied.

        ``x_quantized`` is the gate/up projection's input when the producer
        quantized ``hidden_states`` (E4M3 codes and their block scales).
        ``out`` is a destination for the shared expert's rows; it then
        quantizes ``hidden_states`` itself when the projections take group-32
        FP8 rows, so its gate/up GEMM applies SwiGLU in the epilogue.
        """
        if self.shared_experts is None:
            return None
        if comm_manager is not None:
            hidden_states = comm_manager.pre_dense_comm(hidden_states, ctx)
        if hidden_states.shape[0] == 0:
            return None
        with nvtx_range("moe_shared_experts"):
            if (
                out is not None
                and x_quantized is None
                and comm_manager is None
                and self._shared_takes_group32_fp8(hidden_states)
            ):
                x_quantized = quantize_fp8(
                    hidden_states,
                    granularity="token_group",
                    group_size=32,
                    scale_encoding="ue8m0",
                )
            if x_quantized is None or comm_manager is not None:
                shared = self.shared_experts(hidden_states)
            else:
                shared = self._forward_shared_experts_fp8(
                    x_quantized, hidden_states, out
                )
        if comm_manager is not None:
            shared, _ = comm_manager.post_dense_comm(shared, None, ctx)
        if out is not None and shared is not out:
            shared = out.copy_(shared)
        return shared

    def _shared_takes_group32_fp8(self, hidden_states: torch.Tensor) -> bool:
        """Whether the shared expert's fused SwiGLU path serves these rows."""
        return (
            isinstance(self.shared_experts.act_fn, SiluAndMul)
            and hidden_states.dtype == torch.bfloat16
            and _is_group32_fp8_projection(self.shared_experts.gate_up_proj)
            and _is_group32_fp8_projection(self.shared_experts.down_proj)
        )

    def _forward_shared_experts_fp8(
        self,
        x_quantized: tuple[torch.Tensor, torch.Tensor],
        hidden_states,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The shared expert from its input's group-32 FP8 rows.

        The gate/up GEMM applies SwiGLU and quantizes for the down projection
        in its epilogue when a kernel serves the shape. The down projection
        writes ``out`` when given.
        """
        gate_up_proj = self.shared_experts.gate_up_proj
        down_proj = self.shared_experts.down_proj
        activated = None
        if self._shared_takes_group32_fp8(hidden_states):
            activated = mm_mxfp8_swiglu_quantize_fp8(
                *x_quantized,
                gate_up_proj.weight,
                gate_up_proj.weight_scale_inv,
                self.shared_experts.act_fn.swiglu_limit,
                gate_up_proj.quant_method.decode_weight,
            )
        if activated is not None:
            shared, _ = down_proj(
                *activated, **({"out": out} if out is not None else {})
            )
            return shared
        gate_up, _ = gate_up_proj(*x_quantized, hidden_states.dtype)
        shared, _ = down_proj.forward_with_activation(
            gate_up, self.shared_experts.act_fn
        )
        return shared

    def forward_mega_moe(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        ctx: ForwardContext,
        comm_manager: CommManager,
        staging: MegaMoEStagingBuffers | None,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        gate_rows: V41GateRows | None = None,
        live_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MegaMoE over ``hidden_states``, the shared expert included.

        ``staging`` holds this forward's ``mega_moe_staging_buffers`` when
        the producer of ``hidden_states`` already wrote their FP8 codes and
        scales there. The fused router writes routing weights and physical IDs
        directly into ``staging.routing_out`` (including under online EPLB and
        static placement via in-kernel replica mapping). Under CUDA-graph
        capture, direct staging requires a per-step ``live_token_mask`` so
        filler rows receive ``-1`` IDs and zero weights inside the router;
        otherwise routing stays unstaged and ``stage_mega_moe_routing_inputs``
        masks filler rows via ``mega_moe_live_requests``.
        """
        if staging is not None and not self.shared_expert_fused:
            raise ValueError("Pre-staged MegaMoE inputs require a fused shared expert")
        if live_token_mask is not None and staging is None:
            raise ValueError("live_token_mask requires pre-staged MegaMoE inputs")
        if live_token_mask is not None and gate_rows is not None:
            raise ValueError("live_token_mask cannot be combined with gate_rows")
        # Padded CUDA-graph replays without a live-token mask must stage
        # routing through the kernel so filler rows are masked via
        # mega_moe_live_requests.
        capturing = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
        can_direct_stage = (
            staging is not None
            and (not capturing or live_token_mask is not None)
            and (
                self.static_dispatch is None
                or self._fused_expert_dispatch() is not None
            )
        )
        routing_out = staging.routing_out if can_direct_stage else None
        with nvtx_range("moe_select_experts"):
            if (
                (x_quantized is not None or gate_rows is not None)
                and (self.static_dispatch is None or gate_rows is not None)
                and self.eplb_routing is None
            ):
                _, _, ids, weights = self.experts.input_buffers(
                    hidden_states.shape[0], max_num_tokens_per_gpu
                )
                routing_out = weights, ids
            topk_output = None
            if gate_rows is not None:
                config = self.topk.topk_config
                weights, ids = moe_topk(
                    None,
                    config.top_k,
                    "sqrt_softplus",
                    "topk",
                    config.renormalize,
                    config.routed_scaling_factor,
                    correction_bias=self.gate.e_score_correction_bias,
                    hidden_states=hidden_states,
                    gate_weight=self.gate.weight,
                    prepared_routing=gate_rows.routing(self.static_dispatch),
                    topk_indices_dtype=torch.int64,
                    topk_weights_dtype=torch.float32,
                    out=routing_out,
                )
                topk_output = StandardTopKOutput(weights, ids, None)
            elif routing_out is not None:
                topk_output = self._compute_staged_topk_output(
                    hidden_states,
                    input_ids,
                    routing_out,
                    live_token_mask=live_token_mask,
                )
            routing_staged = topk_output is not None and routing_out is not None
            if topk_output is None:
                topk_output = self._compute_topk_output(hidden_states, input_ids)
        decode = ctx is not None and (
            ctx.all_decode_or_idle
            if self.mapping.attn.has_dp
            else ctx.forward_mode is not None and ctx.forward_mode.is_decode_or_idle()
        )
        row_limit = self.experts.plan["decode_low_latency_rows"]
        low_latency = (
            max_num_tokens_per_gpu <= row_limit
            if decode and row_limit is not None
            else None
        )
        if self.shared_expert_fused:
            # The routed output already includes the shared expert. Overlap
            # staged EPLB load recording on load_stream_fork (independent of
            # aux_stream's cross-layer decode index work) with MegaMoE and join
            # on scope exit before returning so the next layer cannot overwrite
            # staging.routing_out.
            use_load_fork = (
                routing_staged
                and self.eplb_routing is not None
                and hidden_states.is_cuda
                and self.load_stream_fork.aux_stream is not None
                and self.load_stream_fork.aux_stream.device == hidden_states.device
                and (capturing or not self.eplb_routing[1].is_recording_window_closed)
            )
            with self.load_stream_fork.scope(enable=use_load_fork) as fork:
                with nvtx_range("moe_mega_experts"):
                    return self._forward_routed_experts(
                        hidden_states,
                        topk_output,
                        num_global_tokens,
                        max_num_tokens_per_gpu,
                        do_finalize=True,
                        low_latency=low_latency,
                        x_quantized=(
                            x_quantized if staging is None else staging.x_quantized
                        ),
                        routing_staged=routing_staged,
                        load_fork=fork,
                    )
        shared = None
        with self.stream_fork.scope(enable=get_is_capture_mode()) as fork:
            with nvtx_range("moe_mega_experts"):
                routed = self._forward_routed_experts(
                    hidden_states,
                    topk_output,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=True,
                    low_latency=low_latency,
                    x_quantized=x_quantized,
                    routing_staged=routing_staged,
                    load_fork=self.load_stream_fork,
                )
            with fork.branch():
                shared = self._forward_shared_experts(
                    hidden_states,
                    ctx=ctx,
                    comm_manager=comm_manager,
                )
        return routed + shared if shared is not None else routed

    def forward_normal(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        out: torch.Tensor | None = None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Write the routed + shared sum into out when supplied.

        The following all-reduce can read this memory in place.
        ``shared_x_quantized`` is ``_forward_shared_experts``'s ``x_quantized``.
        """
        output, _ = self._forward_normal(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            False,
            out,
            shared_x_quantized,
        )
        return output

    def forward_normal_split(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """forward_normal's routed and shared outputs, unsummed.

        For a reduction that adds them itself. The shared output is None for
        a layer without a separate one. ``shared_x_quantized`` is
        ``forward_normal``'s.
        """
        return self._forward_normal(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            True,
            None,
            shared_x_quantized,
        )

    def _normal_expert_rows(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        *,
        deferred_finalize: bool,
        split_shared: bool,
        out: torch.Tensor | None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ):
        # On ROCm, a kernel that does not overlap shared experts opens the fork
        # before the router. In a CUDA graph the shared expert then runs beside
        # the router, top-k and sorting, whose small grids leave CUs idle.
        # Captured after the routed experts, it leaves them and the join on the
        # capturing stream's queue. Eager forwards take the same path inline.
        router_fork = (
            not graph_branches_overlap()
            and self.shared_experts is not None
            and not self.experts.overlaps_shared_experts
        )
        if not router_fork:
            with nvtx_range("moe_select_experts"):
                topk_output = self._compute_topk_output(hidden_states, input_ids)
        shared = None
        # A routed-expert kernel that overlaps shared experts (Gluon Petit)
        # leaves this rank waiting for its EP peers: issue the shared expert on
        # the auxiliary stream before it in every forward, eager and captured
        # (HIP graphs included). Such a kernel runs with dense TP1, so the
        # branch has no collective, and it reads nothing the kernel writes; the
        # scope joins it once, before the sum. Other kernels fork under capture
        # only, after the routed experts.
        early_fork = self.experts.overlaps_shared_experts
        with self.stream_fork.scope(
            enable=early_fork or get_is_capture_mode(),
            fork_in_hip_graph=early_fork or router_fork,
        ) as fork:
            if router_fork:
                with nvtx_range("moe_select_experts"):
                    topk_output = self._compute_topk_output(hidden_states, input_ids)
            if early_fork:
                with fork.branch():
                    shared = self._forward_shared_experts(
                        hidden_states, None, None, shared_x_quantized
                    )
            if (
                router_fork
                and _takes_shared_rows(out, hidden_states, *(shared_x_quantized or ()))
                and not split_shared
                and not deferred_finalize
                and self.experts.supports_out_addend
            ):
                # The routed experts add onto the shared expert's rows in out,
                # so no separate add runs. The shared expert is captured and
                # joined between the routed GEMMs.

                def shared_addend(dst: torch.Tensor | None) -> torch.Tensor:
                    with fork.branch():
                        addend = self._forward_shared_experts(
                            hidden_states, None, None, shared_x_quantized, dst
                        )
                    fork.join()
                    return addend

                with nvtx_range("moe_experts"):
                    routed = self._forward_routed_experts(
                        hidden_states,
                        topk_output,
                        num_global_tokens,
                        max_num_tokens_per_gpu,
                        do_finalize=True,
                        low_latency=None,
                        x_quantized=None,
                        routing_staged=False,
                        load_fork=self.load_stream_fork,
                        out=out,
                        out_addend=shared_addend,
                    )
                return routed, None
            with nvtx_range("moe_experts"):
                routed = self._forward_routed_experts(
                    hidden_states,
                    topk_output,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=not deferred_finalize,
                    low_latency=None,
                    x_quantized=None,
                    routing_staged=False,
                    load_fork=self.load_stream_fork,
                )
            if not early_fork:
                with fork.branch():
                    shared = self._forward_shared_experts(
                        hidden_states, None, None, shared_x_quantized
                    )
        return routed, shared

    def forward_uncombined(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        *,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> DeferredExpertRows:
        """Retain the per-route GEMM rows for an admitted mHC reduction."""
        routed, shared = self._normal_expert_rows(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            deferred_finalize=True,
            split_shared=False,
            out=None,
            shared_x_quantized=shared_x_quantized,
        )
        values, weights, index = routed
        return DeferredExpertRows(values, weights, index, shared)

    def _forward_normal(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        split_shared: bool,
        out: torch.Tensor | None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (routed, shared) with ``split_shared``, else (sum, None)."""
        if hidden_states.shape[0] == 0 and not self.use_gluon_petit:
            return (hidden_states if out is None else out.copy_(hidden_states)), None
        # The deferred finalize adds the shared expert, which split_shared keeps apart.
        deferred_finalize = (
            not split_shared
            and hidden_states.dtype == torch.bfloat16
            and self.experts.supports_deferred_cuda_finalize
        )
        routed, shared = self._normal_expert_rows(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            deferred_finalize=deferred_finalize,
            split_shared=split_shared,
            out=out,
            shared_x_quantized=shared_x_quantized,
        )
        if deferred_finalize:
            # Reduce routed rows and add the shared expert in one finalize.
            gemm2_out, expert_weights, expanded_idx = routed
            result = moe_finalize_fuse_shared(
                gemm2_out,
                expanded_idx,
                expert_weights,
                shared,
                top_k=expert_weights.shape[1],
                enable_pdl=pdl_enabled(),
                hidden_dim=hidden_states.shape[-1],
            )
            return (result if out is None else out.copy_(result)), None
        if shared is None or split_shared:
            return (
                routed if out is None or routed is out else out.copy_(routed)
            ), shared
        return torch.add(routed, shared, out=out), None

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        ctx: ForwardContext | None = None,
        comm_manager: CommManager | None = None,
        out: torch.Tensor | None = None,
        staging: MegaMoEStagingBuffers | None = None,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        gate_rows: V41GateRows | None = None,
        shared_x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        live_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the MoE output.

        ``staging`` and ``live_token_mask`` are ``forward_mega_moe``'s and
        ``shared_x_quantized`` is ``forward_normal``'s.
        """
        if self.use_mega_moe:
            if out is not None:
                raise ValueError("DeepSeek V4 MegaMoE does not support out")
            if shared_x_quantized is not None:
                raise ValueError(
                    "DeepSeek V4 MegaMoE does not support shared_x_quantized"
                )
            return self.forward_mega_moe(
                hidden_states,
                input_ids,
                num_global_tokens,
                max_num_tokens_per_gpu,
                ctx,
                comm_manager,
                staging,
                x_quantized=x_quantized,
                gate_rows=gate_rows,
                live_token_mask=live_token_mask,
            )
        if (
            staging is not None
            or x_quantized is not None
            or gate_rows is not None
            or live_token_mask is not None
        ):
            raise ValueError("Pre-staged MoE inputs require MegaMoE")
        return self.forward_normal(
            hidden_states,
            input_ids,
            num_global_tokens,
            max_num_tokens_per_gpu,
            out,
            shared_x_quantized,
        )
