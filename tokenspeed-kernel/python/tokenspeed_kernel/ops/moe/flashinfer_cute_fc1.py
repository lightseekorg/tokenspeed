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

"""SM107 NVFP4 MoE with a CuTe FC1 and the native TRT-LLM FC2."""

from __future__ import annotations

import dataclasses

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import persistent_workspace_region

platform = current_platform()


if platform.is_nvidia:
    from tokenspeed_kernel.ops.communication.peer_weights import ExpertWeightShard
    from tokenspeed_kernel.ops.moe._triton.sigmoid_topk_routing import (
        MAX_TOKENS as FUSED_ROUTING_MAX_TOKENS,
    )
    from tokenspeed_kernel.ops.moe.flashinfer import (
        TRTLLM_NVFP4_HIDDEN_ALIGNMENT,
        flashinfer_trtllm_nvfp4_moe_apply,
        flashinfer_trtllm_nvfp4_moe_weights,
    )
    from tokenspeed_kernel.ops.moe.routed_norm import moe_finalize_add_shared
    from tokenspeed_kernel.thirdparty.flashinfer.cute_dsl_trtllm_fc1 import (
        TILE,
        Fc1Routing,
        TrtllmFc1Weights,
        allocate_fc1_output,
        launch_trtllm_fc1,
        route_from_logits,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_block_scaled_bmm import (
        allocate_native_fc2_operand,
        launch_native_fc2,
        native_routing_row_capacity,
        prepare_native_fc2,
    )

    def _shared_fc1_norm(gate_scale, up_scale, down_input_scale):
        # FC1 uses the gate alpha for both projections. The single output
        # normalizer can also carry the up/gate ratio because up is linear.
        # A zero gate makes this expert's SwiGLU zero for every finite up scale.
        down_quant = down_input_scale.reciprocal()
        if not torch.all(torch.isfinite(down_quant) & (down_quant > 0)):
            raise ValueError("CuTe FC1 needs finite positive FC2-input scales")
        active = gate_scale != 0
        norms = torch.where(active, (up_scale / gate_scale) * down_quant, down_quant)
        # Choose an active expert if there is one. An all-zero gate can use
        # any finite positive scale, including the first expert's down scale.
        shared = norms.gather(0, gate_scale.abs().argmax().reshape(1))
        if not torch.all(torch.isfinite(shared) & (shared > 0)) or not torch.all(
            ~active | (norms == shared)
        ):
            raise ValueError("CuTe FC1 needs one effective up/gate/FC2-input scale")
        return shared

    def flashinfer_cutedsl_trtllm_nvfp4_moe_weights(plan: dict, w: torch.nn.Module):
        """Pack local NVFP4 expert weights for CuTe FC1 and native FC2.

        Args:
            plan: Selected MoE plan passed to the native weight preprocessor.
            w: Layer whose W13 and W2 weights and block scales are replaced by
                their native shuffled layouts. Preparation reshapes the input
                scales, installs the per-expert FC1 alpha and shared output
                normalization, and initializes the layer's routing cache.

        Returns:
            Prepared expert weights with the CuTe layout tag and FC1 alpha shard.
        """
        experts, gate_up_rows, packed_width = w.w13_weight.shape
        if (
            gate_up_rows % 256
            or packed_width * 2 != w._spec.hidden_size
            or w._spec.hidden_size % 256
        ):
            raise ValueError(
                "CuTe FC1 requires a 256-aligned hidden width and a 128-aligned expert intermediate width"
            )
        # CuTe's R128c4 scale layout computes the per-expert byte stride in
        # int32. The TMA descriptor indexes experts separately.
        if gate_up_rows * (w._spec.hidden_size // 16) >= 2**31:
            raise ValueError("CuTe FC1 exceeds the int32 expert scale stride limit")
        swiglu = w.swiglu_arg
        if (
            w.activation not in ("silu", "swiglu")
            or (
                swiglu is not None
                and (swiglu.alpha not in (None, 1.0) or swiglu.limit is not None)
            )
            or w.swiglu_beta not in (None, 0.0)
        ):
            raise ValueError("CuTe FC1 requires standard unclamped SwiGLU")
        scale_2 = w.w13_weight_scale_2.detach().float()
        if scale_2.shape == (experts, 2):
            gate_scale, up_scale = scale_2.unbind(dim=1)
        elif scale_2.shape[:1] == (experts,) and scale_2.numel() == experts:
            gate_scale = up_scale = scale_2.reshape(experts)
        else:
            raise ValueError("CuTe FC1 needs one or two gate/up scales per expert")
        if swiglu is not None and not torch.equal(gate_scale, up_scale):
            # Native packing folds an explicit SwiGLU alpha into both halves.
            raise ValueError("Explicit SwiGLU parameters need equal gate/up scales")
        down_input = w.w2_input_scale.detach().reshape(-1)
        if down_input.numel() not in (1, experts) or w.w13_input_scale.numel() != 1:
            raise ValueError(
                "CuTe FC1 needs one FC1-input and one or per-expert FC2-input scale"
            )
        # Match the quantizer's rounded FP32 reciprocal, including when it was
        # loaded as a singleton with an extra dimension.
        fc1_input = w.w13_input_scale.detach().reshape(1)
        input_quant = fc1_input.float().reciprocal()
        fc1_alpha = (gate_scale / input_quant).contiguous()
        if not (
            torch.isfinite(scale_2).all()
            and torch.all(torch.isfinite(input_quant) & (input_quant > 0))
            and torch.isfinite(fc1_alpha).all()
        ):
            raise ValueError("CuTe FC1 requires finite quantization scales")
        fc1_norm = _shared_fc1_norm(gate_scale, up_scale, down_input.float())
        # Native preprocessing broadcasts these against [experts] weight scales.
        w.w13_input_scale.data = fc1_input
        w.w2_input_scale.data = down_input
        prepared = flashinfer_trtllm_nvfp4_moe_weights(plan, w)
        w.cutedsl_fc1_alpha = torch.nn.Parameter(fc1_alpha, requires_grad=False)
        w.cutedsl_fc1_norm = torch.nn.Parameter(fc1_norm, requires_grad=False)
        # Only the fused router's 1..4-token slots survive an invocation.
        w._moe_backend_state = {}
        shards = (ExpertWeightShard("cutedsl_fc1_alpha", w.cutedsl_fc1_alpha, True),)
        return dataclasses.replace(
            prepared,
            layout=f"{prepared.layout}+cutedsl-trtllm-fc1-v1",
            shards=(*prepared.shards, *shards),
        )

    @dataclasses.dataclass(frozen=True)
    class _FusedRouterSlot:
        """Buffers written by moe_sigmoid_bias_topk_routing on its router stream."""

        total_num_padded_tokens: torch.Tensor
        expanded_idx_to_permuted_idx: torch.Tensor
        permuted_idx_to_token_idx: torch.Tensor
        num_tokens_per_expert: torch.Tensor
        cta_idx_xy_to_batch_idx: torch.Tensor
        cta_idx_xy_to_mn_limit: torch.Tensor
        num_non_exiting_ctas: torch.Tensor
        tile_n = TILE

    @dataclasses.dataclass(frozen=True)
    class PreparedCuteFc1Routing:
        """Layer-owned workspace shared by the fused router and the routed MoE.

        Attributes:
            routing: Permutation and tile buffers the router fills for this
                token count, reused across calls and CUDA graph replays.
        """

        routing: _FusedRouterSlot

    def prepare_flashinfer_cutedsl_trtllm_nvfp4_routing(
        plan: dict, w: torch.nn.Module, num_tokens: int, top_k: int
    ) -> PreparedCuteFc1Routing | None:
        """Reserve the fused-router buffers for one layer and token count.

        Args:
            plan: Selected MoE plan from the routing hook interface.
            w: Prepared layer that owns the buffers.
            num_tokens: Number of input rows. The fused router supports 1 to 4.
            top_k: Experts per token. Must match the layer's configured top-k.

        Returns:
            The cached slot, or None for unsupported token counts or a top-k
            outside the powers of two through 32. Warm each slot before CUDA
            graph capture, which can reuse only previously allocated buffers.
        """
        if top_k != w._spec.top_k:
            raise ValueError("Prepared routing top-k must match the model")
        if (
            not 0 < num_tokens <= FUSED_ROUTING_MAX_TOKENS
            or top_k & (top_k - 1)
            or top_k > 32
        ):
            return None
        slots = w._moe_backend_state
        if num_tokens in slots:
            return slots[num_tokens]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm the fused router before graph capture")
        device = w.gemm1_weights_fp4_shuffled.device

        def ints(*shape: int) -> torch.Tensor:
            return torch.empty(shape, dtype=torch.int32, device=device)

        # Each token selects distinct experts. At most four tokens reach each
        # local expert, so one tile per reachable expert covers this router.
        tiles = min(num_tokens * top_k, w._spec.num_local_experts)
        with persistent_workspace_region():
            routing = _FusedRouterSlot(
                total_num_padded_tokens=ints(1),
                expanded_idx_to_permuted_idx=ints(num_tokens, top_k),
                permuted_idx_to_token_idx=ints(tiles * TILE),
                num_tokens_per_expert=ints(w._spec.num_experts),
                cta_idx_xy_to_batch_idx=ints(tiles),
                cta_idx_xy_to_mn_limit=ints(tiles),
                num_non_exiting_ctas=ints(1),
            )
        slots[num_tokens] = PreparedCuteFc1Routing(routing)
        return slots[num_tokens]

    def quantize_cute_fc1_input(w, x, x_quantized, enable_pdl):
        """Use the same linear NVFP4 input representation for both routing modes."""
        if isinstance(x, tuple):
            if x_quantized is not None:
                raise ValueError("Specify prequantized input only once")
            x_quantized = x
            data = x[0]
        else:
            data = x
            if (
                x.ndim != 2
                or x.dtype != torch.bfloat16
                or x.shape[1] != w._spec.hidden_size
            ):
                raise ValueError("CuTe FC1 requires BF16 [tokens, hidden] input")
            if x_quantized is None:
                from flashinfer import fp4_quantize

                x_quantized = fp4_quantize(
                    x,
                    w.w13_input_scale_quant,
                    is_sf_swizzled_layout=False,
                    enable_pdl=enable_pdl,
                )
        codes, scales = x_quantized
        if (
            codes.dtype != torch.uint8
            or scales.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or codes.shape != (data.shape[0], w._spec.hidden_size // 2)
            or scales.shape != (data.shape[0], w._spec.hidden_size // 16)
            or not codes.is_contiguous()
            or not scales.is_contiguous()
            or codes.device != data.device
            or scales.device != data.device
        ):
            raise ValueError(
                "CuTe FC1 requires contiguous packed codes and linear E4M3 scales on the input device"
            )
        return codes, scales

    def empty_cute_fc1_output(w, data, top_k, weight_dtype, do_finalize):
        """Return the chosen output representation for a rank with zero rows."""
        output = data.new_empty((0, w._spec.hidden_size), dtype=torch.bfloat16)
        if do_finalize:
            return output
        return (
            output,
            data.new_empty((0, top_k), dtype=weight_dtype),
            data.new_empty((0,), dtype=torch.int32),
        )

    def apply_cute_fc1_routes(
        w, x_quantized, routing: Fc1Routing, *, enable_pdl: bool, do_finalize: bool
    ):
        """Compute the local experts for one route table on the calling stream."""
        num_tokens, top_k = routing.route_weights.shape
        device = x_quantized[0].device
        hidden = w._spec.hidden_size
        intermediate = w.intermediate_size_per_partition
        rows = routing.source_indices.numel()
        plan = prepare_native_fc2(
            num_tokens,
            top_k,
            w._spec.num_local_experts,
            hidden,
            intermediate,
            device=device,
        )
        fc1_output = allocate_fc1_output(rows, intermediate, device)
        launch_trtllm_fc1(
            activation=x_quantized,
            weights=TrtllmFc1Weights(
                w.gemm1_weights_fp4_shuffled,
                w.gemm1_scales_fp4_shuffled,
                w.cutedsl_fc1_alpha,
                w.cutedsl_fc1_norm,
            ),
            routing=routing,
            output=fc1_output,
            enable_pdl=enable_pdl,
        )
        # Scratch dies with this invocation. During capture the graph allocator
        # preserves the addresses and can reuse them across successive layers.
        output = allocate_native_fc2_operand(rows, hidden, torch.bfloat16, device)[
            :rows
        ]
        scratch = torch.empty(plan.workspace_bytes, dtype=torch.uint8, device=device)
        launch_native_fc2(
            plan,
            activation=fc1_output,
            weights=w.gemm2_weights_fp4_shuffled,
            weight_scales=w.gemm2_scales_fp4_shuffled,
            alpha=w.g2_alphas,
            output=output,
            scratch=scratch,
            routing=routing,
            num_tokens=num_tokens,
            top_k=top_k,
            enable_pdl=enable_pdl,
        )
        row_map = routing.expanded_idx_to_permuted_idx.view(-1)
        if do_finalize:
            return moe_finalize_add_shared(
                output, row_map, routing.route_weights, None, hidden
            )
        return output, routing.route_weights, row_map

    CUTE_FC1_CAPABILITY = CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(10, 7),
        max_arch_version=ArchVersion(10, 7),
    )
    CUTE_FC1_TRAITS = {
        "weight_dtype": frozenset({"nvfp4"}),
        "activation": frozenset({"silu", "swiglu"}),
        "swiglu_form": frozenset({"standard"}),
        "activation_clamped": frozenset({False}),
        "supports_deferred_finalize": frozenset({True}),
        "deferred_finalize_is_slot_sum": frozenset({True}),
        "supports_ep": frozenset({True}),
        "supports_all_to_all_ep": frozenset({False}),
        "supports_mixed_tp_ep": frozenset({True}),
        "ispp_alignment": frozenset({128}),
        "hidden_alignment": frozenset({256}),
        "internal_activation_dtype": frozenset({"input"}),
        "supports_bias": frozenset({False}),
        "linear_nvfp4_input_alignment": frozenset({TRTLLM_NVFP4_HIDDEN_ALIGNMENT}),
    }

    @register_kernel(
        "moe",
        "apply",
        name="flashinfer_cutedsl_trtllm_nvfp4_routed_moe_apply",
        solution="flashinfer_cutedsl",
        weight_preprocessor=flashinfer_cutedsl_trtllm_nvfp4_moe_weights,
        capability=CUTE_FC1_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16, torch.uint8}),
        traits={
            **CUTE_FC1_TRAITS,
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_prequantized_input": frozenset({True}),
            "topk_weights_dtype": frozenset({torch.float32}),
        },
        priority=Priority.PERFORMANT + 2,
    )
    def flashinfer_cutedsl_trtllm_nvfp4_routed_moe_apply(
        plan: dict,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        w: torch.nn.Module,
        router_logits: torch.Tensor | None,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        num_tokens_global: int | None = None,
        max_num_tokens_per_gpu: int | None = None,
        *,
        do_finalize: bool,
        enable_pdl: bool,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        routing_prepared: PreparedCuteFc1Routing | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply local NVFP4 experts to precomputed top-k routes.

        Args:
            plan: Selected MoE plan.
            x: BF16 [tokens, hidden] input or the packed pair described below.
            w: Layer with prepared CuTe FC1 and native FC2 weights.
            router_logits: Unused when the caller supplies top-k routes.
            topk_weights: BF16 or FP32 [tokens, top_k] weights on the input device.
            topk_ids: Int32 global expert IDs with the same shape and device.
            num_tokens_global: Distributed token-count hint, unused by local experts.
            max_num_tokens_per_gpu: Per-GPU capacity hint, unused by local experts.
            do_finalize: Whether to weight and sum expert rows for each token.
            enable_pdl: Whether to use programmatic dependent launch.
            x_quantized: Optional prequantized form of BF16 ``x``. The pair
                contains contiguous uint8 codes [tokens, hidden/2] and linear
                E4M3 block scales [tokens, hidden/16] as uint8 or float8_e4m3fn
                on the input device.
            routing_prepared: Optional slot for this layer and token count,
                filled by the fused router for the supplied routes.

        Returns:
            BF16 [tokens, hidden] output when finalized. Otherwise returns BF16
            expert rows, the supplied route weights, and the flat int32 map
            from expanded top-k slots to expert rows.
        """
        if topk_ids is None or topk_weights is None:
            raise ValueError("CuTe FC1 requires precomputed top-k")
        if topk_ids.dtype != torch.int32 or topk_weights.dtype not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise TypeError(
                "CuTe FC1 requires int32 IDs and BF16 or FP32 route weights"
            )
        data = x[0] if isinstance(x, tuple) else x
        spec = w._spec
        if (
            topk_ids.shape != (data.shape[0], spec.top_k)
            or topk_ids.shape != topk_weights.shape
            or topk_ids.device != data.device
            or topk_weights.device != data.device
        ):
            raise ValueError(
                "CuTe FC1 requires [tokens, top_k] IDs and weights on the input device"
            )
        if not data.shape[0]:
            if routing_prepared is not None:
                raise ValueError("Zero-token CuTe FC1 does not take prepared routing")
            return empty_cute_fc1_output(
                w, data, spec.top_k, topk_weights.dtype, do_finalize
            )
        # The general sort allocates tiles only for experts on this rank.
        native_routing_row_capacity(
            data.shape[0], spec.top_k, spec.num_local_experts, TILE
        )
        quantized = quantize_cute_fc1_input(w, x, x_quantized, enable_pdl)
        if routing_prepared is None:
            from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort

            tile_experts, tile_limits, row_map, source, padded, tiles = moe_sort(
                token_selected_experts=topk_ids,
                token_final_scales=topk_weights,
                num_experts=spec.num_experts,
                top_k=spec.top_k,
                local_expert_offset=spec.ep_rank * spec.num_local_experts,
                num_local_experts=spec.num_local_experts,
                tile_tokens_dim=TILE,
                enable_pdl=enable_pdl,
            )
            divisor = spec.top_k
        else:
            if not isinstance(
                routing_prepared, PreparedCuteFc1Routing
            ) or routing_prepared is not w._moe_backend_state.get(data.shape[0]):
                raise ValueError(
                    "Prepared routing must belong to this layer and token count"
                )
            slot = routing_prepared.routing
            tile_experts, tile_limits = (
                slot.cta_idx_xy_to_batch_idx,
                slot.cta_idx_xy_to_mn_limit,
            )
            row_map = slot.expanded_idx_to_permuted_idx
            source = slot.permuted_idx_to_token_idx
            padded, tiles = slot.total_num_padded_tokens, slot.num_non_exiting_ctas
            divisor = 1
        routing = Fc1Routing(
            total_num_padded_tokens=padded,
            cta_idx_xy_to_batch_idx=tile_experts,
            cta_idx_xy_to_mn_limit=tile_limits,
            num_non_exiting_ctas=tiles,
            expanded_idx_to_permuted_idx=row_map,
            source_indices=source,
            source_divisor=divisor,
            route_weights=topk_weights,
        )
        return apply_cute_fc1_routes(
            w, quantized, routing, enable_pdl=enable_pdl, do_finalize=do_finalize
        )

    flashinfer_cutedsl_trtllm_nvfp4_routed_moe_apply._tokenspeed_prepare_routing = (
        prepare_flashinfer_cutedsl_trtllm_nvfp4_routing
    )

    CUTE_FC1_LOGITS_TRAITS = {
        **CUTE_FC1_TRAITS,
        "routing_mode": frozenset({"kernel_routing"}),
        "topk_weights_dtype": frozenset({torch.bfloat16}),
    }

    @register_kernel(
        "moe",
        "apply",
        name="flashinfer_cutedsl_trtllm_nvfp4_moe_apply",
        solution="flashinfer_cutedsl",
        weight_preprocessor=flashinfer_cutedsl_trtllm_nvfp4_moe_weights,
        capability=CUTE_FC1_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits=CUTE_FC1_LOGITS_TRAITS,
        priority=Priority.PERFORMANT + 3,
    )
    def flashinfer_cutedsl_trtllm_nvfp4_moe_apply(
        plan: dict,
        x: torch.Tensor,
        w: torch.nn.Module,
        router_logits: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        num_tokens_global: int | None = None,
        max_num_tokens_per_gpu: int | None = None,
        *,
        do_finalize: bool,
        enable_pdl: bool,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route BF16 token rows with the native router and apply local experts.

        Args:
            plan: Selected MoE plan.
            x: BF16 [tokens, hidden] input.
            w: Layer with prepared weights and its native router configuration.
            router_logits: [tokens, num_experts] scores across all global experts,
                converted to the layer's routing dtype.
            topk_weights: Must be None because the router computes the weights.
            topk_ids: Must be None because the router selects the experts.
            num_tokens_global: Distributed token-count hint, unused by local experts.
            max_num_tokens_per_gpu: Per-GPU capacity hint, unused by local experts.
            do_finalize: Whether to weight and sum expert rows for each token.
            enable_pdl: Whether to use programmatic dependent launch.
            x_quantized: Optional contiguous uint8 codes [tokens, hidden/2] and
                linear E4M3 block scales [tokens, hidden/16] as uint8 or
                float8_e4m3fn, for the same BF16 input on the same device.

        Returns:
            BF16 [tokens, hidden] output when finalized. Otherwise returns BF16
            expert rows, BF16 route weights, and the flat int32 map from
            expanded top-k slots to expert rows.
        """
        if topk_weights is not None or topk_ids is not None:
            raise ValueError(
                "The logits-based CuTe FC1 entry takes no precomputed routes"
            )
        if x.shape[0] == 0:
            return empty_cute_fc1_output(
                w, x, w._spec.top_k, torch.bfloat16, do_finalize
            )
        routing = route_from_logits(w, x, router_logits, enable_pdl)
        quantized = quantize_cute_fc1_input(w, x, x_quantized, enable_pdl)
        return apply_cute_fc1_routes(
            w, quantized, routing, enable_pdl=enable_pdl, do_finalize=do_finalize
        )

    def _localize_nvfp4_weights(plan, w):
        """Prepare unsharded standard NVFP4 experts for BF16 renormalized routing.

        Rebind the shuffled expert parameters to verified domain-local halves
        and return their storage owner for weight release and resume.
        """
        from flashinfer.locality_domain import get_localized_domains
        from flashinfer.tllm_enums import RoutingMethodType
        from tokenspeed_kernel.thirdparty.cuda.locality_weights import (
            LocalizedExperts,
            LocalizedWeight,
        )
        from tokenspeed_kernel.thirdparty.flashinfer import uses_default_nvfp4_recipe

        if w.peer_weights is not None or w.tp_size != 1 or w.ep_size != 1:
            raise ValueError("Locality-domain experts require unsharded local weights")
        if not uses_default_nvfp4_recipe():
            raise ValueError(
                "Locality-domain routing requires the standard NVFP4 recipe"
            )
        domains = get_localized_domains(w.w13_weight.device)
        prepared = flashinfer_cutedsl_trtllm_nvfp4_moe_weights(plan, w)
        if (
            w._routing_method_type != RoutingMethodType.RenormalizeNaive
            or w._routing_logits_dtype != torch.bfloat16
            or not w._normalize_topk_weights
            or w._correction_bias is not None
            or w._n_group
            or w._topk_group
            or w._routed_scaling_factor != 1.0
        ):
            raise ValueError(
                "Locality-domain experts require BF16 renormalized top-k logits"
            )
        weights = []
        for shard in prepared.shards:
            if shard.replicate:
                continue
            parameter = w.get_parameter(shard.name)
            weight = LocalizedWeight(parameter.detach())
            view = weight.view()
            if tuple(domains.pointer_domain(v) for v in view.chunk(2)) != (0, 1):
                raise RuntimeError("Expert storage does not match its compute domains")
            parameter.data = view
            weights.append(weight)
        return dataclasses.replace(prepared, storage=LocalizedExperts(tuple(weights)))

    # At low token counts the native runner can choose smaller expert tiles.
    # On SM107 with 512 experts and top-10 routing, CuTe first won at 1,024 rows.
    _CUTE_FC1_MIN_ROWS = 1024

    @register_kernel(
        "moe",
        "apply",
        name="flashinfer_dual_domain_nvfp4_moe_apply",
        solution="flashinfer_dual_domain",
        weight_preprocessor=_localize_nvfp4_weights,
        capability=CUTE_FC1_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            **CUTE_FC1_LOGITS_TRAITS,
            "locality_domain_weights": frozenset({True}),
            "num_experts": frozenset({512}),
            "top_k": frozenset({10}),
            "hidden": frozenset({2560}),
            "ispp": frozenset({640}),
            "supports_ep": frozenset({False}),
            "supports_mixed_tp_ep": frozenset({False}),
        },
        priority=Priority.PERFORMANT,
    )
    @register_kernel(
        "moe",
        "apply",
        name="flashinfer_hybrid_nvfp4_moe_apply",
        solution="flashinfer_hybrid",
        weight_preprocessor=flashinfer_cutedsl_trtllm_nvfp4_moe_weights,
        capability=CUTE_FC1_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits=CUTE_FC1_LOGITS_TRAITS,
        priority=Priority.PERFORMANT,
    )
    def flashinfer_hybrid_nvfp4_moe_apply(
        plan: dict,
        x: torch.Tensor,
        w: torch.nn.Module,
        router_logits: torch.Tensor,
        topk_weights: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        num_tokens_global: int | None,
        max_num_tokens_per_gpu: int | None,
        do_finalize: bool,
        enable_pdl: bool,
        x_quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch hybrid MoE by physical row count and prepared weight placement.

        The dual-domain provider runs its two localized halves for 33–512
        contiguous BF16 rows with BF16 logits and deferred finalization when
        it owns activation quantization. Other calls use native TRT-LLM or
        the large-row CuTe FC1 path.

        Args:
            plan: Hybrid execution plan returned by `moe_plan`.
            x: BF16 token rows [tokens, hidden], including any graph padding.
            w: Expert layer with shuffled NVFP4 weights, scales and router settings.
            router_logits: Router scores [tokens, num_experts].
            topk_weights: Must be None because this provider routes from logits.
            topk_ids: Must be None for the same reason.
            num_tokens_global: Optional global token count from the dispatcher.
            max_num_tokens_per_gpu: Optional per-GPU capacity from the dispatcher.
            do_finalize: Whether to combine the routed expert rows for each token.
            enable_pdl: Whether to enable programmatic dependent launch.
            x_quantized: Optional linear NVFP4 codes [tokens, hidden // 2] and
                block scales [tokens, hidden // 16] for the same rows as x.

        Returns:
            Finalized BF16 rows [tokens, hidden] when do_finalize is true.
            Otherwise returns expert rows, BF16 weights [tokens, top_k] and a
            flat int32 map from each token/expert slot to its permuted row.
        """
        if topk_weights is not None or topk_ids is not None:
            raise ValueError("The logits-based hybrid MoE takes no precomputed routes")
        if (
            plan["apply_kernel_name"] == "flashinfer_dual_domain_nvfp4_moe_apply"
            and 33 <= x.shape[0] <= 512
            and not do_finalize
            and x_quantized is None
            and x.is_contiguous()
            and router_logits.is_contiguous()
            and router_logits.dtype == x.dtype == torch.bfloat16
        ):
            from flashinfer import ActivationType
            from tokenspeed_kernel.ops.moe._flashinfer.dual_domain import (
                dual_domain_apply,
            )
            from tokenspeed_kernel.ops.moe.flashinfer import _nvfp4_runner_kwargs

            with torch.cuda.device(x.device):
                kwargs = _nvfp4_runner_kwargs(
                    w, w._spec, ActivationType.Swiglu.value, enable_pdl
                )
                return dual_domain_apply(x, w, router_logits, kwargs)
        apply = (
            flashinfer_cutedsl_trtllm_nvfp4_moe_apply
            if x.shape[0] >= _CUTE_FC1_MIN_ROWS
            else flashinfer_trtllm_nvfp4_moe_apply
        )
        return apply(
            plan,
            x,
            w,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            num_tokens_global=num_tokens_global,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=do_finalize,
            enable_pdl=enable_pdl,
            x_quantized=x_quantized,
        )
