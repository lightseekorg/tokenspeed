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


import logging
import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

import torch
from tokenspeed_kernel.op_profile import (
    OpProfile,
    count_unique_valid_gpu,
    current_op_metadata,
    observer_scope,
    profile_function,
    record_integer_selection,
)
from tokenspeed_kernel.ops.communication.peer_weights import (
    ExpertWeightStorage,
    PreparedExpertWeights,
)
from tokenspeed_kernel.ops.moe import (
    MegaMoEStagingBuffers,
)
from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import (
    moe_prepare_input_buffers as kernel_moe_prepare_input_buffers,
)
from tokenspeed_kernel.ops.moe import (
    moe_prepare_mega_moe_staging_buffers as kernel_moe_prepare_mega_moe_staging_buffers,
)
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights
from tokenspeed_kernel.ops.moe.flashinfer import (
    TRTLLM_NVFP4_ISPP_ALIGNMENT,
    TRTLLM_NVFP4_RELU2_ISPP_ALIGNMENT,
    TRTLLM_UNQUANT_ISPP_ALIGNMENT,
)
from tokenspeed_kernel.ops.moe.gluon import GLUON_PETIT_WORLD_SIZES
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.layers.activation import SwigluArg
from tokenspeed.runtime.layers.moe.peer_weights import MoEPeerWeights
from tokenspeed.runtime.layers.moe.topk import TopKOutput, TopKOutputFormat
from tokenspeed.runtime.layers.moe.types import MoELayerSpec
from tokenspeed.runtime.layers.moe.utils import (
    RoutingMethodType,
    decode_tokens_per_rank,
    get_all2all_backend,
    get_deepep_mode,
    get_moe_backend,
)
from tokenspeed.runtime.layers.moe.weights import create_layer_weights
from tokenspeed.runtime.layers.moe.weights.fp8_channel import (
    check_fp8_channel_scales,
)
from tokenspeed.runtime.layers.moe.weights.loaders import round_up
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.quantization.utils import (
    should_exclude_quant_module,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
    initialize_communication,
)

logger = logging.getLogger(__name__)


def _moe_quant_config(quant_config, prefix: str):
    """The MoE layer at ``prefix``'s quantization config, or None when its
    experts stay unquantized. ignored_layers (compressed-tensors) keys the MoE
    block; exclude_modules (ModelOpt) keys the fused experts."""
    if (
        quant_config is None
        or should_ignore_quant_layer(prefix, quant_config.ignored_layers)
        or should_exclude_quant_module(
            f"{prefix}.experts", quant_config.exclude_modules
        )
    ):
        return None
    return quant_config.get_moe_quant_config(prefix)


def moe_expert_weight_dtype(quant_config, prefix: str) -> str:
    """The stored weight format of the routed experts of the MoE layer at
    ``prefix`` ("unquant", "fp8", "mxfp4", ...), as that layer resolves it."""
    moe_quant_config = _moe_quant_config(quant_config, prefix)
    if moe_quant_config is None:
        return "unquant"
    return moe_quant_config.moe_weight_dtype(prefix)


_TRITON_ROUTE_SUMMARY_KERNEL: Any = None


def _get_triton_route_summary_kernel():
    global _TRITON_ROUTE_SUMMARY_KERNEL
    if _TRITON_ROUTE_SUMMARY_KERNEL is not None:
        return _TRITON_ROUTE_SUMMARY_KERNEL
    import tokenspeed_triton as triton
    import tokenspeed_triton.language as tl

    @triton.jit
    def _summarize_local_routes_kernel(
        topk_ptr,
        out_ptr,
        n_elements,
        first_local,
        num_local,
        NUM_BINS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        local_count = tl.zeros((), dtype=tl.int64)
        seen = tl.zeros((NUM_BINS,), dtype=tl.int32)
        for start in range(0, n_elements, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < n_elements
            ids = tl.load(topk_ptr + offs, mask=mask, other=-1).to(tl.int64)
            local_idx = ids - first_local
            in_range = mask & (local_idx >= 0) & (local_idx < num_local)
            local_count += tl.sum(in_range.to(tl.int64), axis=0)
            safe_idx = tl.where(in_range, local_idx, num_local).to(tl.int32)
            seen += tl.histogram(safe_idx, NUM_BINS)
        bins = tl.arange(0, NUM_BINS)
        unique_local = tl.sum(((seen > 0) & (bins < num_local)).to(tl.int64), axis=0)
        tl.store(out_ptr + 0, local_count)
        tl.store(out_ptr + 1, unique_local)

    _TRITON_ROUTE_SUMMARY_KERNEL = _summarize_local_routes_kernel
    return _TRITON_ROUTE_SUMMARY_KERNEL


def _summarize_local_routes_tensor(
    topk_ids: torch.Tensor, first_local: int, num_local: int
) -> torch.Tensor:
    """Compute [local_count, unique_local] in 1 CUDA-Graph-safe Triton kernel when profiling."""
    with observer_scope():
        if topk_ids.is_cuda and 0 < num_local < 4096:
            try:
                import tokenspeed_triton as triton

                kernel = _get_triton_route_summary_kernel()
                num_bins = max(2, triton.next_power_of_2(num_local + 1))
                out = torch.empty(2, dtype=torch.int64, device=topk_ids.device)
                kernel[(1,)](
                    topk_ids.view(-1),
                    out,
                    topk_ids.numel(),
                    first_local,
                    num_local,
                    NUM_BINS=num_bins,
                    BLOCK_N=1024,
                )
                return out
            except Exception:
                logger.debug(
                    "Falling back to PyTorch route summary after Triton failure",
                    exc_info=True,
                )
        local_idx = topk_ids - first_local
        local_mask = (local_idx >= 0) & (local_idx < num_local)
        local_count = local_mask.sum(dtype=torch.int64)
        unique_local = count_unique_valid_gpu(
            local_idx, local_mask, max_domain=num_local
        )
        return torch.stack((local_count, unique_local))


def _prepare_moe_profile_metadata(arguments: dict[str, Any]) -> None:
    """Record actual MoE routing and placement fields for grouped_experts.v2."""
    metadata = current_op_metadata()
    if metadata is None:
        return
    layer = arguments["self"]
    topk_output = arguments["topk_output"]
    enable_eplb = bool(global_server_args_dict["enable_eplb"])
    moe_group_size = int(layer.routing_config.get("moe_group_size", 1))
    metadata.setdefault("moe_group_count", moe_group_size)
    metadata.setdefault("moe_enable_eplb", enable_eplb)
    metadata.setdefault("moe_top_k", int(layer.top_k))
    router_logits = getattr(topk_output, "router_logits", None)
    if isinstance(router_logits, torch.Tensor):
        metadata.setdefault("moe_router_logits_bytes", int(router_logits.numel() * router_logits.element_size()))
    topk_ids = getattr(topk_output, "topk_ids", None)
    if (
        isinstance(topk_ids, torch.Tensor)
        and topk_ids.ndim == 2
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_ids.is_contiguous()
        and topk_ids.numel() > 8192
    ):
        first_local = layer.ep_rank * layer.num_local_experts
        num_local = layer.num_local_experts

        def _summarize_local_routes() -> torch.Tensor:
            return _summarize_local_routes_tensor(topk_ids, first_local, num_local)

        record_integer_selection("local_route_summary", _summarize_local_routes)
    if "moe_expert_placement" not in metadata:
        if enable_eplb or layer.ep_num_redundant_experts != 0:
            placement_kind = "non_trivial"
        else:
            from tokenspeed.runtime.moe.expert_location import (
                get_global_expert_location_metadata,
            )

            placement = get_global_expert_location_metadata()
            init_loc = global_server_args_dict["init_expert_location"]
            if placement is None:
                placement_kind = (
                    "trivial" if init_loc in (None, "trivial") else "custom"
                )
            elif (
                placement.num_physical_experts
                == placement.num_logical_experts
                == layer.num_experts
                and 0 <= layer.layer_index < placement.num_layers
            ):
                row = placement.physical_to_logical_map_cpu[layer.layer_index]
                expected = torch.arange(layer.num_experts, dtype=row.dtype)
                placement_kind = (
                    "trivial" if torch.equal(row, expected) else "non_trivial"
                )
            else:
                placement_kind = "unknown"
        metadata["moe_expert_placement"] = placement_kind
    if "moe_route_policy" not in metadata:
        use_kernel_routing = topk_output.format.is_bypassed() or (
            layer.support_routing and not layer.supports_precomputed_topk
        )
        if use_kernel_routing:
            route_policy = "kernel_routing"
        elif (
            arguments["routing_staged"]
            or arguments.get("routing_prepared") is not None
            or arguments.get("valid_token_mask") is not None
        ):
            route_policy = "custom_routing"
        elif topk_output.format.is_standard() and topk_output.topk_ids is not None:
            route_policy = "global_expert_id"
        else:
            route_policy = "unknown"
        metadata["moe_route_policy"] = route_policy


class MoELayer(torch.nn.Module):
    def __init__(
        self,
        top_k: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig,
        layer_index: int,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        ep_rank: int | None = None,
        ep_size: int | None = None,
        zero_expert_num: int = 0,
        activation: str = "silu",
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
        activation_clamped_relu2_limit: float | None = None,
        activation_alpha=None,
        swiglu_limit=None,
        swiglu_beta: float | None = None,
        w13_input_layout: str = "concatenated",
        with_bias=False,
        routing_config: dict = {},
        routing_mode: str | None = None,
        requires_deferred_finalize: bool = False,
        internal_activation_dtype_override: str | None = None,
        persistent_max_num_tokens_per_gpu: int | None = None,
        input_dtype: torch.dtype | None = None,
        peer_weights: MoEPeerWeights | None = None,
        a2a_backend: str | None = None,
        # The routed-expert bank layout the selected kernel must read
        # (``moe_plan``'s ``expert_layout``); None leaves it to selection.
        expert_layout: str | None = None,
    ):
        super().__init__()
        self.layer_index = layer_index
        self.weight_storage: ExpertWeightStorage | None = None
        self.peer_weights = peer_weights
        # Deployment-level override for the activation precision (e.g. a K3
        # w4a8 flag), forcing the value the quant_config would otherwise derive.
        self._internal_activation_dtype_override = internal_activation_dtype_override
        self.prefix = prefix
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.profile_useful_intermediate_size = intermediate_size
        self.quant_config = quant_config
        self.ep_num_redundant_experts = global_server_args_dict[
            "ep_num_redundant_experts"
        ]
        # LongCat routes some top-k slots to "zero experts" that no kernel
        # computes; the model rewrites those slots to a placeholder expert id
        # with weight zero, so a token can hand the kernel the same expert id
        # more than once. Kernels whose permutation assumes distinct ids per
        # token declare that and drop out of selection.
        self.zero_expert_num = zero_expert_num
        self.activation = activation
        self.activation_situ_beta = activation_situ_beta
        self.activation_situ_linear_beta = activation_situ_linear_beta
        self.activation_clamped_relu2_limit = activation_clamped_relu2_limit
        if self.activation == "situ" and (
            activation_situ_beta is None
            or activation_situ_beta <= 0
            or (
                activation_situ_linear_beta is not None
                and activation_situ_linear_beta <= 0
            )
        ):
            raise ValueError("SiTU beta values must be positive")
        if self.activation == "clamped_relu2":
            if (
                activation_clamped_relu2_limit is None
                or isinstance(activation_clamped_relu2_limit, bool)
                or not math.isfinite(activation_clamped_relu2_limit)
                or activation_clamped_relu2_limit <= 0
            ):
                raise ValueError(
                    "clamped_relu2 requires a positive finite activation_clamped_relu2_limit"
                )
        elif activation_clamped_relu2_limit is not None:
            raise ValueError(
                "activation_clamped_relu2_limit applies only to clamped_relu2 activation"
            )
        self.swiglu_arg = None
        if self.activation == "swiglu":
            self.swiglu_arg = SwigluArg(alpha=activation_alpha, limit=swiglu_limit)
        # Per-model knobs the MoE backend reads in process_weights_after_loading.
        # ``swiglu_beta``: gpt-oss uses silu(α·gate)·(up + 1) and sets 1.0;
        # standard SwiGLU (e.g. DeepSeek V4.1) leaves it None.
        # ``w13_input_layout``: "interleaved" for HF gpt-oss-style row layout
        # ([w1_0, w3_0, w1_1, w3_1, ...]); "concatenated" (default) for the
        # shared MoE checkpoint loader's [w1_all | w3_all] block layout.
        self.swiglu_beta = swiglu_beta
        if w13_input_layout not in {"interleaved", "concatenated"}:
            raise ValueError(
                f"w13_input_layout must be 'interleaved' or 'concatenated', "
                f"got {w13_input_layout!r}"
            )
        self.w13_input_layout = w13_input_layout

        if tp_rank is None:
            assert tp_size is None
            tp_rank, tp_size = 0, 1
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.moe_tp_size = self.tp_size
        if ep_rank is None:
            assert ep_size is None
            ep_rank, ep_size = 0, 1
        self.ep_rank, self.ep_size = ep_rank, ep_size

        if num_experts % self.ep_size:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by ep_size "
                f"({self.ep_size}) for contiguous expert ownership"
            )
        self.num_local_experts = num_experts // self.ep_size

        # TODO: Unify alltoall backends at MoELayer level
        # `None` selects the server's `--all2all-backend`. A model passes a
        # backend, such as "none", for layers that exchange tokens themselves.
        if a2a_backend is None:
            a2a_backend = get_all2all_backend().value
        if a2a_backend in ("agrs", "flashinfer"):
            a2a_backend = "none"
        self._spec = MoELayerSpec(
            top_k=top_k,
            num_experts=num_experts,
            num_local_experts=self.num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation=activation,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            ep_rank=self.ep_rank,
            ep_size=self.ep_size,
            prefix=prefix,
            a2a_backend=a2a_backend,
        )

        # Routing config
        self.routing_config = routing_config
        self._correction_bias = routing_config.get("correction_bias", None)
        self._routing_method_type = routing_config.get(
            "routing_method_type", RoutingMethodType.DeepSeekV3
        )
        self._routing_logits_dtype = torch.bfloat16
        if self._routing_method_type in (
            RoutingMethodType.DeepSeekV3,
            RoutingMethodType.MiniMax2,
        ):
            self._routing_logits_dtype = torch.float32
        self._n_group = routing_config.get("n_group", 0)
        self._topk_group = routing_config.get("topk_group", 0)
        self._routed_scaling_factor = routing_config.get("routed_scaling_factor", 1.0)
        self._normalize_topk_weights = routing_config.get(
            "normalize_topk_weights", True
        )
        # Route with the DeepSeekV3 correction bias added in FP32, in the
        # kernel when it can, otherwise with TokenSpeed's top-k.
        self._fp32_correction_bias = bool(
            routing_config.get("fp32_correction_bias", False)
        )
        if (
            self._fp32_correction_bias
            and self._routing_method_type != RoutingMethodType.DeepSeekV3
        ):
            raise ValueError("fp32_correction_bias requires DeepSeekV3 routing")

        self._quant_kind = "unquant"
        moe_quant_config = _moe_quant_config(quant_config, self.prefix)
        if moe_quant_config is not None:
            self.quant_config = moe_quant_config
            self._quant_kind = self.quant_config.moe_weight_dtype(self.prefix)

        fp8_scale_block_shape = None
        internal_activation_dtype = "input"
        if self._quant_kind in ("fp8", "w8a16_fp8_block"):
            fp8_scale_block_shape = tuple(self.quant_config.weight_block_size)
            # The loader slices each rank's block scales at ceil(ispp / block)
            # rows, which follow its weight rows only for a block-aligned
            # ispp, whatever kernel then runs the layer: pad for every backend.
            self._apply_trtllm_ispp_padding(
                fp8_scale_block_shape[0],
                "FP8 block scales tile it",
                every_backend=True,
            )
        self.profile_scale_block_shape = fp8_scale_block_shape
        if self._quant_kind == "unquant":
            # The flashinfer_trtllm unquant kernels (SiLU/SwiGLU) declare
            # ispp_alignment={TRTLLM_UNQUANT_ISPP_ALIGNMENT}: 64, or 128 when
            # the installed FlashInfer launcher cannot be relaxed or built
            # (ops/moe/flashinfer.py); without padding
            # moe_plan does not select them for a misaligned intermediate
            # size. Other activations keep 128. The padded tail rows/columns
            # stay zero (create_dense_weight_pair zero-initializes) and
            # contribute nothing to the MoE output.
            self._apply_trtllm_ispp_padding(
                (
                    TRTLLM_UNQUANT_ISPP_ALIGNMENT
                    if activation in ("silu", "swiglu")
                    else 128
                ),
                "the flashinfer_trtllm unquant kernel accepts it",
            )
        if self._quant_kind == "nvfp4":
            self._apply_trtllm_ispp_padding(
                (
                    TRTLLM_NVFP4_ISPP_ALIGNMENT
                    if self._spec.gated
                    else TRTLLM_NVFP4_RELU2_ISPP_ALIGNMENT
                ),
                "the flashinfer_trtllm NVFP4 weight layout accepts it",
            )
        if self._quant_kind == "mxfp4":
            if self.quant_config.is_w4a8_fp8:
                internal_activation_dtype = "fp8"
            elif getattr(self.quant_config, "use_dynamic_mxfp4_activations", False):
                internal_activation_dtype = "mxfp4"
        # --moe-mxfp4-fp8-activation: FP8 activations for every MXFP4 routed
        # expert layer in the model. "fp8" matches only the FlashInfer cutlass
        # W4A8 registration, so the flag fails closed where that kernel is
        # unavailable; a layer that is not MXFP4 cannot honour it and rejects
        # it rather than silently serving the default path.
        if global_server_args_dict["moe_mxfp4_fp8_activation"]:
            if self._quant_kind != "mxfp4":
                raise ValueError(
                    "--moe-mxfp4-fp8-activation applies to MXFP4 routed experts; "
                    f"{self.prefix!s} stores them as {self._quant_kind!s}"
                )
            # A model that pins its own activation precision (Kimi-K3 passes
            # "input" for its Marlin and gfx950 paths) cannot honour the flag;
            # refuse rather than let the pin overwrite the explicit request.
            if self._internal_activation_dtype_override not in (None, "fp8"):
                raise ValueError(
                    "--moe-mxfp4-fp8-activation asks for FP8 activations, but "
                    f"{self.prefix!s} pins its MXFP4 experts to "
                    f"{self._internal_activation_dtype_override!r} activations; "
                    "drop the flag for this model"
                )
            internal_activation_dtype = "fp8"
        if self._internal_activation_dtype_override is not None:
            internal_activation_dtype = self._internal_activation_dtype_override

        if self._spec.use_gluon_petit:
            if internal_activation_dtype not in {"input", "mxfp4"}:
                raise ValueError(
                    "Gluon Petit MegaMoE requires MXFP4 activations; "
                    f"the requested {internal_activation_dtype} activations are unsupported"
                )
            # Keep Petit hardware and expert constraints here; ServerArgs checks
            # shared backends, model dtype, and scheduling capacity.
            if not current_platform().is_cdna4:
                raise ValueError(
                    "Gluon Petit MegaMoE currently requires AMD CDNA4 (gfx950)"
                )
            mapping = global_server_args_dict["mapping"]
            if mapping.nnodes != 1:
                raise ValueError("Gluon Petit MegaMoE currently supports one node only")
            if mapping.moe.tp_size != 1 or self.tp_size != 1:
                raise ValueError(
                    "Gluon Petit MegaMoE requires MoE tensor parallel size 1"
                )
            if (
                mapping.world_size not in GLUON_PETIT_WORLD_SIZES
                or mapping.moe.ep_size != mapping.world_size
                or self.ep_size != mapping.world_size
            ):
                raise ValueError(
                    "Gluon Petit MegaMoE requires world_size=ep_size in "
                    f"{sorted(GLUON_PETIT_WORLD_SIZES)}; got world_size="
                    f"{mapping.world_size}, moe.ep_size={mapping.moe.ep_size}, "
                    f"layer ep_size={self.ep_size}"
                )
            if (
                global_server_args_dict["enable_eplb"]
                or self.ep_num_redundant_experts
                or global_server_args_dict["init_expert_location"]
                not in (None, "trivial")
            ):
                raise ValueError(
                    "Gluon Petit MegaMoE requires trivial expert placement "
                    "without EPLB or redundant experts"
                )
            if self._quant_kind != "mxfp4" or not (
                (
                    isinstance(self.quant_config, Mxfp4Config)
                    and self.quant_config.is_checkpoint_mxfp4_serialized
                )
                or (
                    isinstance(self.quant_config, CompressedTensorsConfig)
                    and self.quant_config.quant_format == "mxfp4-pack-quantized"
                )
            ):
                raise ValueError(
                    "Gluon Petit MegaMoE requires serialized MXFP4 expert weights"
                )
            if swiglu_beta is None and activation_alpha is not None:
                raise ValueError(
                    "Gluon Petit MegaMoE does not support nonstandard SiLU alpha"
                )
            internal_activation_dtype = "mxfp4"
            # Petit's workspace holds the most tokens one rank feeds a forward:
            # its prefill chunk or its full decode batch.
            persistent_max_num_tokens_per_gpu = max(
                global_server_args_dict["chunked_prefill_size"],
                decode_tokens_per_rank(
                    global_server_args_dict["max_num_seqs"],
                    mapping.attn.dp_size,
                    global_server_args_dict["speculative_algorithm"],
                    global_server_args_dict["speculative_num_draft_tokens"],
                ),
            )

        if input_dtype is None:
            input_dtype = torch.get_default_dtype()
            if input_dtype not in {torch.float16, torch.bfloat16}:
                input_dtype = torch.float16
        elif input_dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError("MoE input dtype must be FP16 or BF16")
        # The activation dtype the plan is signed for; callers that feed the
        # layer synthetic inputs (kernel tuning) must match it.
        self.input_dtype = input_dtype

        # Moe Backend plan
        moe_backend = get_moe_backend().value
        # Preserve the legacy CLI name; weight dtype selects the MegaMoE implementation.
        if moe_backend == "deep_gemm_mega_moe":
            moe_backend = "mega_moe"
        if moe_backend == "gluon_petit":
            moe_backend = "gluon"
        moe_backend = None if moe_backend == "auto" else moe_backend
        process_group = None
        deepep_mode = None
        deepep_low_latency_max_num_tokens_per_gpu = None
        if self._spec.use_deepep:
            mapping = global_server_args_dict["mapping"]
            process_group = pg_manager.get_process_group(
                "nccl",
                mapping.moe.tp_ep_group,
            )
            deepep_mode = get_deepep_mode().value
            # Pin capacity before common weight processing reserves the DeepEP
            # buffer. The first dispatch must not choose persistent capacity
            # from whichever batch happens to arrive first.
            deepep_low_latency_max_num_tokens_per_gpu = global_server_args_dict[
                "low_latency_max_num_tokens_per_gpu"
            ]
        elif moe_backend == "mega_moe":
            mapping = global_server_args_dict["mapping"]
            process_group = pg_manager.get_device_process_group(mapping.moe.ep_group)
        # --moe-combine-order: how a token's routed contributions meet across
        # the MoE TP-EP group (docs/design/numerics.md, alignment.trainer).
        # ServerArgs already refused MoE TP > 1 under "slot"; over DeepEP the
        # plan admits only a leaf that owns the exchange and folds in slot
        # order (supports_all_to_all_ep with the slot combine).
        combine_order = global_server_args_dict["moe_combine_order"]
        self.combine_order: str = combine_order
        if combine_order == "slot" and self.ep_size > 1:
            # The leaf folds the per-route outputs over the EP device group;
            # it is the fold's group whatever the plan's solution.
            mapping = global_server_args_dict["mapping"]
            process_group = pg_manager.get_device_process_group(mapping.moe.ep_group)
        precision_policy = routing_config.get("precision_policy", "default")
        output_scale = float(routing_config.get("output_scale", 1.0))
        if precision_policy not in {
            "default",
            "bf16_route_accum_fp32",
            "bf16_vendor_fp32_route",
            "nvfp4_vendor_fp32_route",
            "fp8ch_vendor_fp32_route",
        }:
            raise ValueError(f"Unsupported MoE precision policy: {precision_policy!r}")
        if precision_policy == "bf16_route_accum_fp32":
            # A BF16 finalized output cannot be rescaled to recover a scale
            # applied before its rounding. Select only the implementation that
            # owns all of the requested intermediate rounding boundaries.
            if (
                self._quant_kind != "unquant"
                or input_dtype != torch.bfloat16
                or self.activation != "silu"
                or self.ep_size != 1
                or with_bias
                or self._spec.use_deepep
                or combine_order != "rank"
            ):
                raise ValueError(
                    f"{precision_policy} requires BF16 input and unquantized "
                    "weights with SiLU, without expert parallelism, all-to-all, "
                    "bias or slot combine"
                )
            if moe_backend not in {None, "triton"}:
                raise ValueError(
                    f"{precision_policy} requires --moe-backend triton for "
                    f"unquantized weights, not {moe_backend!r}"
                )
            if routing_mode not in {None, "precomputed_topk"}:
                raise ValueError(f"{precision_policy} requires precomputed top-k")
            if self._routed_scaling_factor != 1.0:
                raise ValueError(f"{precision_policy} requires unscaled route weights")
            if not 0.0 < output_scale < float("inf"):
                raise ValueError("MoE output_scale must be finite and positive")
            moe_backend = "triton"
            routing_mode = "precomputed_topk"
        elif precision_policy == "bf16_vendor_fp32_route":
            # FlashInfer's TRT-LLM BF16 experts with a finalized BF16 output
            # and no later scale. The DeepSeekV3 correction bias is added in
            # FP32: in the kernel when its hook builds that router, otherwise
            # by TokenSpeed's top-k on precomputed routes (moe_plan). Expert
            # parallelism runs on precomputed routes.
            if (
                self._quant_kind != "unquant"
                or input_dtype != torch.bfloat16
                or self.activation != "silu"
                or with_bias
                or self._spec.use_deepep
                or moe_backend != "flashinfer_trtllm"
                or combine_order != "rank"
                or output_scale != 1.0
                or self._routing_method_type != RoutingMethodType.DeepSeekV3
            ):
                raise ValueError(
                    "bf16_vendor_fp32_route requires BF16 unquantized SiLU experts "
                    "with DeepSeekV3 routing on --moe-backend flashinfer_trtllm, "
                    "without all-to-all, bias, slot combine or an output scale"
                )
            if self.intermediate_size != intermediate_size:
                # Padding moves channels between the MoE TP ranks (the loader
                # shards the padded size), and a rank whose FlashInfer takes
                # 64 would not pad: serve the policy only where the kernels
                # take the size as is.
                raise ValueError(
                    "bf16_vendor_fp32_route requires an intermediate size per "
                    f"partition that is a multiple of {TRTLLM_UNQUANT_ISPP_ALIGNMENT}"
                )
            self._fp32_correction_bias = True
            if self.ep_size > 1:
                routing_mode = "precomputed_topk"
        elif precision_policy in ("nvfp4_vendor_fp32_route", "fp8ch_vendor_fp32_route"):
            # The vendor policy's contract on FlashInfer's TRT-LLM NVFP4 or FP8
            # per-channel (fp8_channel) experts, always on precomputed routes
            # (the caller's top-k folds the routed scale into the FP32 route
            # weights): the kernel quantizes its BF16 input itself and the
            # output is finalized with the FP32 route weights.
            quant_kind, label = (
                ("nvfp4", "NVFP4")
                if precision_policy == "nvfp4_vendor_fp32_route"
                else ("fp8_channel", "FP8 per-channel")
            )
            if (
                self._quant_kind != quant_kind
                or input_dtype != torch.bfloat16
                or self.activation != "silu"
                or with_bias
                or self._spec.use_deepep
                or moe_backend != "flashinfer_trtllm"
                or combine_order != "rank"
                or output_scale != 1.0
                or routing_mode not in {None, "precomputed_topk"}
            ):
                raise ValueError(
                    f"{precision_policy} requires {label} SiLU experts on "
                    "--moe-backend flashinfer_trtllm and precomputed top-k, "
                    "without all-to-all, bias, slot combine or an output scale; "
                    f"the layer has {self._quant_kind} {self.activation} experts"
                )
            routing_mode = "precomputed_topk"
        elif output_scale != 1.0:
            raise ValueError("MoE output_scale requires an explicit precision policy")
        self.plan = kernel_moe_plan(
            self._quant_kind,
            input_dtype=input_dtype,
            activation=self.activation,
            # e.g. "precomputed_topk" when fused kernels cannot reproduce the routing; None = unconstrained.
            routing_mode=routing_mode,
            # True for callers that always finalize the routes themselves.
            requires_deferred_finalize=requires_deferred_finalize,
            a2a_backend=self._spec.a2a_backend,
            ep_size=self.ep_size,
            ispp=self.intermediate_size // self.tp_size,
            hidden=hidden_size,
            num_experts=self.num_experts,
            top_k=self.top_k,
            swiglu_form=self._swiglu_form(),
            activation_clamped=(
                (self.swiglu_arg is not None and self.swiglu_arg.limit is not None)
                or self.activation_clamped_relu2_limit is not None
            ),
            expert_id_repeats=self.zero_expert_num > 0,
            fp8_scale_block_shape=fp8_scale_block_shape,
            internal_activation_dtype=internal_activation_dtype,
            expert_layout=expert_layout,
            with_bias=with_bias,
            process_group=process_group,
            deepep_mode=deepep_mode,
            deepep_low_latency_max_num_tokens_per_gpu=(
                deepep_low_latency_max_num_tokens_per_gpu
            ),
            persistent_max_num_tokens_per_gpu=persistent_max_num_tokens_per_gpu,
            features=(
                frozenset({"batch_invariant"})
                if global_server_args_dict["numerics"] in BITWISE_ENVELOPES
                else frozenset()
            ),
            solution=moe_backend,
            # rl-bitwise promises one reduction order; fast-math epilogues
            # trade exactly that away.
            fast_math=global_server_args_dict["numerics"] not in BITWISE_ENVELOPES,
            combine_order=combine_order,
            fp32_correction_bias=self._fp32_correction_bias,
        )
        self.plan["cutlass_fused_finalize"] = global_server_args_dict[
            "moe_cutlass_fused_finalize"
        ]
        if precision_policy == "bf16_route_accum_fp32":
            if self.plan["apply_kernel_name"] != "triton_bf16_precomputed_moe_apply":
                raise ValueError(
                    "Selected MoE kernel does not implement the precision policy"
                )
            self.plan["precision_policy"] = precision_policy
            self.plan["output_scale"] = output_scale
        elif precision_policy in (
            "bf16_vendor_fp32_route",
            "nvfp4_vendor_fp32_route",
            "fp8ch_vendor_fp32_route",
        ):
            if self.plan["solution"] != "flashinfer_trtllm":
                raise ValueError(
                    "Selected MoE kernel does not implement the precision policy"
                )
            # The policy's output is the kernel's finalized combine.
            self.plan["supports_deferred_finalize"] = False
            self.plan["precision_policy"] = precision_policy
            self.plan["output_scale"] = output_scale
        if (
            self.tp_size > 1
            and self.ep_size > 1
            and not self.plan["supports_mixed_tp_ep"]
        ):
            raise ValueError(
                f"MoE kernel {self.plan['apply_kernel_name']!r} does not declare "
                f"supports_mixed_tp_ep, so it cannot run MoE TP {self.tp_size} with "
                f"EP {self.ep_size}; choose a --moe-backend whose kernel declares it, "
                "or set --moe-tp-size 1 or --ep-size 1"
            )

        self._storage_spec = self._spec
        if peer_weights is not None:
            partition = peer_weights.partition
            if (
                self.tp_size != 1
                or self.ep_size != 1
                or num_experts != peer_weights.num_logical_experts
            ):
                raise ValueError(
                    "Peer weights require local full-expert TP1/EP1 compute"
                )
            if not (
                self.plan["supports_peer_weights"]
                or (
                    self.activation == "situ"
                    and (self.plan["solution"], self._quant_kind)
                    in {
                        ("flashinfer_trtllm", "nvfp4"),
                        ("flashinfer_trtllm", "mxfp4"),
                        ("flashinfer_cutedsl", "nvfp4"),
                    }
                )
            ):
                raise ValueError(
                    "Peer weights require a MoE kernel that declares "
                    "supports_peer_weights, or FlashInfer TRTLLM NVFP4/MXFP4 "
                    "or CuTe DSL NVFP4 SiTU"
                )
            self._storage_spec = replace(
                self._spec,
                num_experts=partition.num_experts,
                ep_rank=partition.rank,
                ep_size=partition.size,
                num_local_experts=partition.count,
            )

        # Declared for every layer; the bias-capable weight formats replace them.
        self.register_parameter("w13_weight_bias", None)
        self.register_parameter("w2_weight_bias", None)
        create_layer_weights(
            self._storage_spec,
            self,
            self._quant_kind,
            self.quant_config,
            with_bias=with_bias,
            solution=self.plan["solution"],
        )
        self._weights_processed = False
        self.cutedsl_fc1_alpha: torch.nn.Parameter | None = None
        self.cutedsl_fc1_norm: torch.nn.Parameter | None = None
        self._moe_backend_state: object | None = None
        self._input_buffer_factory: (
            Callable[
                [int, int],
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            ]
            | None
        ) = None

    def _swiglu_form(self) -> str | None:
        """``"standard"`` for silu(gate)*up with an optional clamp, ``"generalized"``
        when a sigmoid multiplier (alpha) or an up-branch offset (swiglu_beta) is
        in play (gpt-oss, MiniMax-M3); None for other activations."""
        if self.activation != "swiglu":
            return None
        alpha = None if self.swiglu_arg is None else self.swiglu_arg.alpha
        if alpha in (None, 1.0) and self.swiglu_beta in (None, 0.0):
            return "standard"
        return "generalized"

    def _apply_trtllm_ispp_padding(
        self, alignment: int, reason: str, *, every_backend: bool = False
    ) -> None:
        """Round the intermediate size up when the trtllm backend needs it.

        Args:
            alignment: Required multiple along the intermediate dimension
                (the FP8 scale block size, or the kernel's declared
                ``ispp_alignment``).
            reason: Log fragment describing why the padding is required.
            every_backend: Pad whatever ``--moe-backend`` is, for a layout
                that every kernel needs aligned (FP8 block scales).
        """
        backend = get_moe_backend().value
        # Only the trtllm kernels run non-gated experts, so ``auto`` selects them.
        trtllm_only = backend == "auto" and not self._spec.gated
        if not every_backend and backend != "flashinfer_trtllm" and not trtllm_only:
            return
        ispp = self.intermediate_size // self.tp_size
        if ispp % alignment == 0:
            return
        padded = round_up(ispp, alignment)
        logger.info(
            f"{self.prefix!s}: padding MoE intermediate size per partition {ispp:d} -> "
            f"{padded:d} so {reason!s}",
        )
        self.intermediate_size = padded * self.tp_size
        self._spec = replace(self._spec, intermediate_size=self.intermediate_size)

    def process_weights_after_loading(self, module) -> None:
        if self._weights_processed:
            return

        if self._quant_kind == "fp8_channel":
            check_fp8_channel_scales(module, self.prefix)
        if self._quant_kind == "w8a16_fp8_block":
            from tokenspeed.runtime.layers.quantization.w8a16_fp8_block import (
                validate_w8a16_weights,
            )

            validate_w8a16_weights(module.w13_weight, module.w13_weight_scale_inv)
            validate_w8a16_weights(module.w2_weight, module.w2_weight_scale_inv)
        if self.peer_weights is not None and self._quant_kind == "nvfp4":
            partition = self.peer_weights.partition
            valid = max(0, self.peer_weights.num_logical_experts - partition.first)
            if valid < partition.count:
                # No checkpoint initializes the per-tensor scales of padding rows.
                module.w13_weight_scale_2.data[valid:].fill_(1)
                module.w2_weight_scale_2.data[valid:].fill_(1)
        prepared = kernel_moe_process_weights(
            self.plan, module, communication_initializer=initialize_communication
        )
        if self.peer_weights is not None:
            if not isinstance(prepared, PreparedExpertWeights):
                raise RuntimeError(
                    "Selected MoE kernel cannot publish processed expert weights"
                )
            self.peer_weights.publish(self.layer_index, module, prepared)
        if isinstance(prepared, PreparedExpertWeights):
            self.weight_storage = prepared.storage
        self._weights_processed = True

    def input_buffers(
        self, num_tokens: int, max_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The selected kernel's activation, scale, ID and routing-weight views."""
        if self._input_buffer_factory is None:
            saver = TorchMemorySaverAdapter.create(
                enable=global_server_args_dict["enable_memory_saver"],
                device=global_server_args_dict["device"],
            )
            with saver.named_region("workspace"):
                self._input_buffer_factory = kernel_moe_prepare_input_buffers(
                    self.plan, self
                )
        return self._input_buffer_factory(num_tokens, max_tokens)

    def prepare_mega_moe_inputs(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        max_tokens: int,
    ) -> object | None:
        """Stage local inputs before the shared stream joins.

        Pass the result to the next forward as ``routing_prepared``. Plans
        whose producers already prepared their inputs need no extra work.
        """
        prepare = self.plan["prepare_mega_moe_inputs"]
        if prepare is None:
            return None
        return prepare(
            self.plan, self, hidden_states, topk_ids, topk_weights, max_tokens
        )

    def mega_moe_staging_buffers(self, num_tokens: int) -> MegaMoEStagingBuffers | None:
        """The planned MegaMoE launch's input views for ``num_tokens`` rows.

        Producers that write them pass ``x_quantized`` and ``routing_staged``
        to ``forward``. None when the kernel stages its inputs itself.
        """
        if not self._weights_processed:
            raise RuntimeError("Process the MoE weights before staging their inputs")
        return kernel_moe_prepare_mega_moe_staging_buffers(self.plan, self, num_tokens)

    @property
    def support_routing(self) -> bool:
        return self.plan["support_routing"]

    @property
    def supports_precomputed_topk(self) -> bool:
        # The fallback keeps lightweight out-of-tree/mock plans compatible.
        return self.plan.get("supports_precomputed_topk", not self.support_routing)

    @property
    def topk_weights_dtype(self) -> torch.dtype:
        """Preferred route-weight storage at the selected expert boundary."""
        return self.plan["topk_weights_dtype"]

    @property
    def topk_output_format(self):
        if self.support_routing:
            return TopKOutputFormat.BYPASSED
        return TopKOutputFormat.STANDARD

    @property
    def supports_deferred_finalize(self) -> bool:
        return self.plan["supports_deferred_finalize"]

    @property
    def deferred_finalize_is_slot_sum(self) -> bool:
        """Whether a deferred call's routes finalize to the kernel's own result
        under ``moe_finalize_gate_add``'s arithmetic (FP32 slot-order sum of
        BF16 route rows times weights, one BF16 rounding)."""
        return (
            self.supports_deferred_finalize
            and self.plan["deferred_finalize_is_slot_sum"]
        )

    @property
    def deferred_output_is_token_order(self) -> bool:
        """Whether deferred row ``token * topk + slot`` holds that route.

        Only owned routes are written; with EP > 1 the other rows are stale.
        """
        return self.plan["deferred_output_is_token_order"]

    @property
    def supports_deferred_out(self) -> bool:
        """Whether the kernel accepts a caller-owned deferred destination."""
        return self.plan["supports_deferred_out"]

    @property
    def supports_out(self) -> bool:
        """Whether ``forward`` takes a destination for the finalized rows."""
        return self.plan["supports_out"]

    @property
    def supports_out_addend(self) -> bool:
        """Whether ``forward`` adds an ``out_addend`` onto its ``out``."""
        return self.plan["supports_out_addend"]

    @property
    def supports_defer_topk_reduce(self) -> bool:
        """Whether ``forward`` can leave the top-k slot rows to the caller."""
        return self.plan["supports_defer_topk_reduce"]

    @property
    def overlaps_shared_experts(self) -> bool:
        """Whether a shared expert issued on an auxiliary stream before
        ``forward`` runs hidden behind it, in every forward and graph."""
        return self.plan["overlaps_shared_experts"]

    @property
    def supports_deferred_cuda_finalize(self) -> bool:
        """Whether callers can defer to ``moe_finalize_fuse_shared``.

        That fused finalizer is a CUDA library, so other platforms keep the
        kernel's own finalize even when the kernel can defer it.
        """
        return current_platform().is_nvidia and self.supports_deferred_finalize

    @property
    def supports_prequantized_input(self) -> bool:
        return self.plan["supports_prequantized_input"]

    @property
    def sorted_route_rows(self) -> frozenset[int]:
        """Row counts at which the apply takes routes already sorted by expert."""
        return self.plan["sorted_route_rows"]

    @property
    def sorted_route_block_size(self) -> int | None:
        """Expert padding block of the sort those rows take."""
        return self.plan["sorted_route_block_size"]

    @property
    def supports_all_to_all_ep(self) -> bool:
        """Whether the kernel owns all-to-all dispatch, so each rank routes only
        its own tokens. Otherwise every rank routes every token and an expert
        placement must pick the same replica for a route on every rank."""
        return self.plan["supports_all_to_all_ep"]

    def _apply_weights(self, hidden_states, router_logits, **kwargs):
        reader = (
            self.peer_weights.read(self.layer_index)
            if self.peer_weights is not None
            else nullcontext()
        )
        with reader:
            return kernel_moe_apply(
                self.plan, hidden_states, self, router_logits, **kwargs
            )

    def prepare_routing(self, num_tokens: int) -> object | None:
        """Routing buffers a fused router can fill for this call's kernel.

        Passed to the router (``moe_topk(prepared_routing=...)``) and then to
        this layer's forward as ``routing_prepared``, so the kernel skips its
        own routing launch. None when the kernel has no such buffers or the
        batch is too large for them.
        """
        hook = self.plan.get("prepare_routing")
        if hook is None:
            return None
        return hook(self.plan, self, num_tokens, self.top_k)

    def fuse_shared_expert(
        self,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
    ) -> bool:
        """Have the planned kernel run a shared expert in the routed launch.

        On success the given tensors are re-laid out for the kernel and the
        routed output includes the shared expert, so the caller stops running
        it. Call once, after ``process_weights_after_loading``.

        Returns:
            Whether the kernel took the shared expert. Kernels without the
            capability, or shapes they do not take, leave the tensors as they
            were.
        """
        hook = self.plan.get("fuse_shared_expert")
        if hook is None:
            return False
        if not self._weights_processed:
            raise RuntimeError("Process the routed weights before fusing")
        return hook(
            self.plan, self, gate_up_weight, gate_up_scale, down_weight, down_scale
        )

    @profile_function(
        "moe",
        "experts",
        implementation="moe_experts_api",
        profile=OpProfile(
            "grouped_experts.v2",
            scalar_args=(
                "self.hidden_size",
                "self.profile_useful_intermediate_size",
                "self.num_experts",
                "self.num_local_experts",
                "self.top_k",
                "self.ep_rank",
                "self.ep_size",
                "self.tp_size",
                "self.zero_expert_num",
                "self.ep_num_redundant_experts",
                "self.profile_scale_block_shape",
                "self._quant_kind",
                "self.plan.supports_all_to_all_ep",
                "do_finalize",
            ),
            tensor_args=(
                "self.w13_weight",
                "self.w2_weight",
                "self.w13_weight_scale_inv",
                "self.w2_weight_scale_inv",
                "topk_output.topk_weights",
            ),
            integer_tensor_args=("topk_output.topk_ids",),
            metadata_preparer=_prepare_moe_profile_metadata,
            integer_tensor_max_elements=8192,
        ),
    )
    def forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_output: TopKOutput,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool = True,
        low_latency: bool | None = None,
        overlap_fn: Callable[[], None] | None = None,
        shared_input: torch.Tensor | None = None,
        shared_weight: torch.Tensor | None = None,
        shared_out: torch.Tensor | None = None,
        x_quantized: tuple[torch.Tensor, ...] | None = None,
        routing_prepared: object | None = None,
        deferred_out: torch.Tensor | None = None,
        valid_token_mask: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        defer_topk_reduce: bool = False,
        out_addend: Callable[[torch.Tensor | None], torch.Tensor] | None = None,
        *,
        routing_staged: bool,
    ):
        """Run the planned MoE kernel over this layer's weights.

        Args:
            hidden_states: ``[tokens, hidden]`` local hidden states, or a
                ``(packed_fp4, block_scales)`` pair for kernels accepting
                prequantized input. NVFP4 scales use linear per-token layout;
                gfx950 MXFP4 scales use the CDNA4 swizzle.
            topk_output: Routing result, or the raw logits when the kernel
                routes itself.
            num_global_tokens: Token count summed over the attention DP ranks.
            max_num_tokens_per_gpu: Largest per-GPU token count this forward.
            do_finalize: Whether the kernel must produce the finalized output.
            low_latency: For all-to-all EP plans, whether to take the
                latency-optimized dispatch/combine legs. Must be identical on
                every rank of the EP group; see
                ``moe.utils.use_deepep_low_latency``.
            overlap_fn: Optional work to run inside an all-to-all EP dispatch
                window; ignored by plans that own no dispatch legs.
            shared_input: Optional activated shared-expert input shaped
                ``[tokens, shared_size]``; must be supplied together with
                ``shared_weight`` and ``shared_out``.
            shared_weight: Optional shared-expert down-projection weight shaped
                ``[output_size, shared_size]``; must be supplied together with
                ``shared_input`` and ``shared_out``.
            shared_out: Optional destination for the shared-expert down
                projection shaped ``[tokens, output_size]``; must be supplied
                together with ``shared_input`` and ``shared_weight``.
            x_quantized: ``hidden_states`` already quantized in the kernel's
                activation format (for NVFP4: packed E2M1 rows and linear E4M3
                block scales; for DeepGEMM MegaMoE its staging buffers'
                ``x_quantized``); the kernel then skips its own quantize.
                Only kernels advertising the format accept it.
            routing_prepared: Routing metadata for the selected apply kernel,
                such as MegaMoE's EPLB tables and live-row mask.
            deferred_out: Optional caller-owned route destination for
                ``do_finalize=False``; requires ``supports_deferred_out``.
            valid_token_mask: Optional live-row mask for a kernel that declares
                ``valid_token_mask`` support. It is never silently discarded.
            out: Optional caller-owned destination for the finalized rows;
                requires ``supports_out``. The kernel returns its own tensor
                when the destination's shape or layout does not fit.
            defer_topk_reduce: Return the ``[tokens * top_k, hidden]`` top-k
                slot rows for the caller to reduce; requires
                ``supports_defer_topk_reduce``.
            out_addend: Optional producer of rows added to the finalized
                rows; requires ``out`` and ``supports_out_addend``. See
                ``moe_apply``.
            routing_staged: Whether the top-k tensors are the staging buffers'
                routing views filled by a fused router
                (``mega_moe_staging_buffers``); requires ``x_quantized`` when
                True.

        Returns:
            Finalized ``[tokens, hidden]`` hidden states, the
            ``[tokens * top_k, hidden]`` slot rows with ``defer_topk_reduce``,
            or with ``do_finalize=False`` ``(route_outputs, route_weights,
            expanded_idx)`` for the caller's finalize. Precomputed routes
            always come with their weights. ``expanded_idx`` is None when the
            routes are in token order and every row is defined. A shared
            expert run in the routed launch (``fuse_shared_expert``) adds one
            row per token after the ``tokens * top_k`` routed rows, which the
            finalize adds to the rounded routed sum.
        """
        if not do_finalize and not self.supports_deferred_finalize:
            raise AssertionError("MoELayer does not support do_finalize=False")

        shared_tensors = (shared_input, shared_weight, shared_out)
        if any(value is not None for value in shared_tensors) and not all(
            value is not None for value in shared_tensors
        ):
            raise ValueError(
                "joint shared projection requires input, weight, and output"
            )
        shared_kwargs = (
            {
                "shared_input": shared_input,
                "shared_weight": shared_weight,
                "shared_out": shared_out,
            }
            if all(value is not None for value in shared_tensors)
            else {}
        )

        use_kernel_routing = topk_output.format.is_bypassed() or (
            self.support_routing and not self.supports_precomputed_topk
        )
        if use_kernel_routing:
            if topk_output.router_logits is None:
                raise ValueError("in-kernel MoE routing requires router logits")
            if not self.support_routing:
                raise ValueError(
                    "selected MoE kernel does not support in-kernel routing"
                )
            output = self._apply_weights(
                hidden_states,
                topk_output.router_logits,
                num_tokens_global=num_global_tokens,
                max_num_tokens_per_gpu=max_num_tokens_per_gpu,
                do_finalize=do_finalize,
                low_latency=low_latency,
                overlap_fn=overlap_fn,
                **shared_kwargs,
                x_quantized=x_quantized,
                routing_prepared=routing_prepared,
                deferred_out=deferred_out,
                valid_token_mask=valid_token_mask,
                out=out,
                defer_topk_reduce=defer_topk_reduce,
                out_addend=out_addend,
                routing_staged=routing_staged,
            )
            output_scale = topk_output.output_scale
            if isinstance(output_scale, torch.Tensor):
                output_scale = output_scale.to(output.dtype)
            if isinstance(output_scale, torch.Tensor) or output_scale != 1.0:
                output = output * output_scale
            return output
        if not self.supports_precomputed_topk:
            raise ValueError(
                "selected MoE kernel does not support precomputed top-k routing"
            )
        output = self._apply_weights(
            hidden_states,
            topk_output.router_logits,
            topk_weights=topk_output.topk_weights,
            topk_ids=topk_output.topk_ids,
            num_tokens_global=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=do_finalize,
            low_latency=low_latency,
            overlap_fn=overlap_fn,
            **shared_kwargs,
            x_quantized=x_quantized,
            routing_prepared=routing_prepared,
            deferred_out=deferred_out,
            valid_token_mask=valid_token_mask,
            out=out,
            defer_topk_reduce=defer_topk_reduce,
            out_addend=out_addend,
            routing_staged=routing_staged,
        )
        if not do_finalize and output[1] is None:
            # Some precomputed-route kernels (Triton MXFP4) return no route
            # weights; finalize with the ones they were given.
            output = (output[0], topk_output.topk_weights, output[2])
        return output
