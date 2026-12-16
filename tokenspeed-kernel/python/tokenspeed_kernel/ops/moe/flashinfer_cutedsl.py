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

"""FlashInfer CuTe DSL NVFP4 routed MoE with the SiTU activation (precomputed top-k).

The preprocessor turns NVFP4 checkpoint experts (``[gate | up]`` W13 rows,
linear E4M3 block scales) into the CuTe DSL layout: W13 rows become
``[up | gate]`` interleaved in 64-row groups and every block-scale matrix is
swizzled. The kernels read the scales through an MMA-layout view of that
expert-major storage, so the peer-weight store can stream experts as it does
the TRT-LLM layout.

The file also registers FlashInfer's Kimi K3 MegaMoE for MXFP4 experts, which
fuses the expert-parallel dispatch and combine with the routed GEMMs.
"""

from __future__ import annotations

from functools import partial

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import format_signatures

platform = current_platform()

_SF_VEC = 16
_W13_ROW_GROUP = 64
# One fixed tactic for both GEMMs (256-row routing tiles, 2-CTA clusters), so
# each kernel compiles once, during the startup forward, for any row count.
# It is in FlashInfer's Blackwell format, which builds the SM100 kernels; SM107
# runs separate kernels that take Rubin-format tactics.
_TACTIC = (256, ((256, 256), (2, 1), False), ((256, 256), (2, 1), False))

_STREAMED = (
    "cutedsl_w1_weight",
    "cutedsl_w1_weight_sf",
    "cutedsl_w2_weight",
    "cutedsl_w2_weight_sf",
)
_REPLICATED = ("cutedsl_w1_alpha", "cutedsl_w2_alpha")


if platform.is_nvidia:
    from tokenspeed_kernel.ops.moe.flashinfer import _positive_situ_value
    from tokenspeed_kernel.thirdparty.flashinfer.kimi_onesided_mega_moe import (
        CONCURRENT_SHARED_MAX_TOKENS,
    )

    def _w13_to_cute_rows(t: torch.Tensor) -> torch.Tensor:
        """``[E, 2I, X]`` rows ``[gate | up]`` -> ``[up | gate]`` interleaved by 64 rows."""
        experts, rows, cols = t.shape
        halves = t.view(experts, 2, rows // (2 * _W13_ROW_GROUP), _W13_ROW_GROUP, cols)
        return halves.flip(1).transpose(1, 2).reshape(experts, rows, cols).contiguous()

    def _swizzle_block_scales(linear: torch.Tensor) -> torch.Tensor:
        """Per-expert 128x4 swizzle of ``[E, rows, cols]`` E4M3 block scales (bytes)."""
        from flashinfer import nvfp4_block_scale_interleave

        experts, rows, cols = linear.shape
        return torch.stack(
            [
                nvfp4_block_scale_interleave(linear[e].contiguous()).view(rows, cols)
                for e in range(experts)
            ]
        )

    def flashinfer_cutedsl_nvfp4_situ_moe_weights(plan: dict, w: torch.nn.Module):
        """Convert NVFP4 checkpoint experts to the CuTe DSL layout.

        Args:
            plan: The selected MoE plan.
            w: Expert module holding ``w13_*`` / ``w2_*`` NVFP4 parameters.

        Returns:
            The expert-major processed weights for the peer-weight store.
        """
        from tokenspeed_kernel.ops.communication.peer_weights import (
            ExpertWeightShard,
            PreparedExpertWeights,
        )

        gate_ws2, up_ws2 = w.w13_weight_scale_2.unbind(1)
        if not torch.equal(gate_ws2, up_ws2):
            raise RuntimeError(
                "NVFP4 SiTU requires equal gate/up weight_scale_2 per expert."
            )
        w2_input_scale = w.w2_input_scale.to(torch.float32)
        if not torch.all(w2_input_scale == w2_input_scale[0]):
            raise RuntimeError(
                "CuTe DSL NVFP4 MoE quantizes the GEMM2 input with one global "
                "scale; the checkpoint has per-expert values."
            )
        w13_input_scale = w.w13_input_scale.to(torch.float32)

        w1 = _w13_to_cute_rows(w.w13_weight.data)
        w1_sf = _swizzle_block_scales(
            _w13_to_cute_rows(w.w13_weight_scale.data.view(torch.uint8))
        )
        w2 = w.w2_weight.data.contiguous()
        w2_sf = _swizzle_block_scales(w.w2_weight_scale.data.view(torch.uint8))

        def param(t: torch.Tensor) -> torch.nn.Parameter:
            return torch.nn.Parameter(t, requires_grad=False)

        w.cutedsl_w1_weight = param(w1)
        w.cutedsl_w1_weight_sf = param(w1_sf)
        w.cutedsl_w2_weight = param(w2)
        w.cutedsl_w2_weight_sf = param(w2_sf)
        w.cutedsl_w1_alpha = param((w13_input_scale * gate_ws2).contiguous())
        w.cutedsl_w2_alpha = param(
            (w2_input_scale * w.w2_weight_scale_2.to(torch.float32)).contiguous()
        )
        w.cutedsl_fc2_input_scale = param((1.0 / w2_input_scale[:1]).contiguous())
        w.w13_input_scale_quant = param((1.0 / w13_input_scale).contiguous())
        w.cutedsl_situ_beta = _positive_situ_value(
            w, "activation_situ_beta", "situ_beta"
        )
        w.cutedsl_situ_linear_beta = _positive_situ_value(
            w, "activation_situ_linear_beta", "situ_linear_beta"
        )

        for name in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
            "w13_input_scale",
            "w2_input_scale",
        ):
            delattr(w, name)

        parameters = dict(w.named_parameters(recurse=False))
        return PreparedExpertWeights(
            layout="flashinfer-cutedsl-nvfp4-situ-v1",
            shards=tuple(
                ExpertWeightShard(name, parameters[name], name in _REPLICATED)
                for name in (*_STREAMED, *_REPLICATED)
            ),
        )

    @register_kernel(
        "moe",
        "apply",
        name="flashinfer_cutedsl_nvfp4_situ_routed_moe_apply",
        solution="flashinfer_cutedsl",
        weight_preprocessor=flashinfer_cutedsl_nvfp4_situ_moe_weights,
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 3),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16, torch.uint8}),
        traits={
            "weight_dtype": frozenset({"nvfp4"}),
            "activation": frozenset({"situ"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "topk_weights_dtype": frozenset({torch.float32}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({128}),
            "internal_activation_dtype": frozenset({"input"}),
            "supports_bias": frozenset({False}),
        },
        priority=Priority.SPECIALIZED - 1,
    )
    def flashinfer_cutedsl_nvfp4_situ_routed_moe_apply(
        plan: dict,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        w: torch.nn.Module,
        router_logits: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        num_tokens_global: int | None = None,
        max_num_tokens_per_gpu: int | None = None,
        do_finalize: bool = True,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """Routed NVFP4 SiTU experts on precomputed top-k, finalized in the kernel.

        Args:
            plan: The selected MoE plan.
            x: BF16 ``[tokens, hidden]`` activations, or an NVFP4 pair of packed
                ``[tokens, hidden / 2]`` codes and linear ``[tokens, hidden / 16]``
                block scales quantized with ``w.w13_input_scale_quant``.
            w: Expert module prepared by the preprocessor.
            router_logits: Unused; routing is precomputed.
            topk_weights: ``[tokens, top_k]`` FP32 route weights.
            topk_ids: ``[tokens, top_k]`` global expert ids.
            num_tokens_global: Unused.
            max_num_tokens_per_gpu: Unused.
            do_finalize: Must be True.
            enable_pdl: Whether the kernels use programmatic dependent launch.

        Returns:
            The BF16 ``[tokens, hidden]`` weighted sum over this rank's local
            experts. The caller combines contributions across EP ranks.
        """
        from flashinfer import fp4_quantize
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
        from flashinfer.fused_moe.cute_dsl.fused_moe import cute_dsl_fused_moe
        from flashinfer.tllm_enums import ActivationType

        if topk_weights is None or topk_ids is None:
            raise ValueError("precomputed_topk plan requires topk_weights and topk_ids")
        if not do_finalize:
            raise ValueError("CuTe DSL NVFP4 SiTU MoE always finalizes")
        # Idle attention-DP ranks route no tokens, which FlashInfer's routing rejects.
        if topk_ids.shape[0] == 0:
            hidden = w.cutedsl_w2_weight.shape[1]
            return topk_weights.new_empty((0, hidden), dtype=torch.bfloat16)
        if isinstance(x, tuple):
            x_fp4, x_sf = x
        else:
            x_fp4, x_sf = fp4_quantize(
                x,
                w.w13_input_scale_quant,
                sf_vec_size=_SF_VEC,
                is_sf_swizzled_layout=False,
                enable_pdl=enable_pdl,
            )
        num_local_experts, w13_rows, half_hidden = w.cutedsl_w1_weight.shape
        hidden = half_hidden * 2
        w1_sf = convert_sf_to_mma_layout(
            w.cutedsl_w1_weight_sf.view(num_local_experts * w13_rows, -1),
            m=w13_rows,
            k=hidden,
            num_groups=num_local_experts,
            sf_vec_size=_SF_VEC,
        )
        w2_sf = convert_sf_to_mma_layout(
            w.cutedsl_w2_weight_sf.view(num_local_experts * hidden, -1),
            m=hidden,
            k=w13_rows // 2,
            num_groups=num_local_experts,
            sf_vec_size=_SF_VEC,
        )
        return cute_dsl_fused_moe(
            x_fp4,
            x_sf.view(torch.uint8).unsqueeze(-1),
            topk_ids.to(torch.int32),
            topk_weights,
            w.cutedsl_w1_weight,
            w1_sf,
            w.cutedsl_w1_alpha,
            w.cutedsl_fc2_input_scale,
            w.cutedsl_w2_weight,
            w2_sf,
            w.cutedsl_w2_alpha,
            num_experts=w._spec.num_experts,
            top_k=topk_ids.shape[1],
            num_local_experts=num_local_experts,
            local_expert_offset=w._spec.ep_rank * num_local_experts,
            use_fused_finalize=True,
            enable_pdl=enable_pdl,
            activation_type=ActivationType.Swiglu.value,
            situ_beta=w.cutedsl_situ_beta,
            situ_linear_beta=w.cutedsl_situ_linear_beta,
            tactic=_TACTIC,
        )

    # ===-------------------------------------------------------------------===#
    # MXFP4 MegaMoE: FlashInfer Kimi K3 (NVIDIA SM100)
    # ===-------------------------------------------------------------------===#

    def flashinfer_mxfp4_situ_mega_moe_weights(plan: dict, w: torch.nn.Module) -> None:
        """Rewrite the checkpoint's MXFP4 experts into the MegaMoE layout in place."""
        from tokenspeed_kernel.thirdparty.flashinfer.kimi_mega_moe import (
            prepare_kimi_mega_moe_weights,
        )

        del plan
        if w.tp_size != 1:
            raise ValueError("MXFP4 MegaMoE requires MoE TP=1")
        w._moe_backend_state = prepare_kimi_mega_moe_weights(
            w.w13_weight.data,
            w.w13_weight_scale.data,
            w.w2_weight.data,
            w.w2_weight_scale.data,
        )

    @register_kernel(
        "moe",
        "apply",
        name="flashinfer_mxfp4_situ_mega_moe_apply",
        solution="mega_moe",
        weight_preprocessor=flashinfer_mxfp4_situ_mega_moe_weights,
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 3),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"mxfp4"}),
            "activation": frozenset({"situ"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "topk_weights_dtype": frozenset({torch.float32}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            # The kernel quantizes its BF16 input to MXFP8.
            "internal_activation_dtype": frozenset({"fp8"}),
            "supports_bias": frozenset({False}),
        },
        # Below every non-fused kernel: only --moe-backend mega_moe selects it.
        priority=Priority.PORTABLE - 1,
    )
    def flashinfer_mxfp4_situ_mega_moe_apply(
        plan: dict,
        x: torch.Tensor,
        w: torch.nn.Module,
        router_logits: torch.Tensor | None,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_tokens_global: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """Run fused dispatch/MXFP4 SiTU experts and reduce the returned outputs.

        No other stream may run on the device during the launch. The first call
        creates the shared workspaces, so it must be eager and reached by every
        EP rank together.

        Args:
            plan: The selected MoE plan; ``process_group`` is the EP group.
            x: BF16 ``[local_tokens, hidden]`` activations of this rank's rows.
            w: Expert module prepared by the preprocessor.
            router_logits: Unused; routing is precomputed.
            topk_weights: ``[local_tokens, top_k]`` FP32 route weights.
            topk_ids: ``[local_tokens, top_k]`` int32 global expert ids.
            num_tokens_global: Unused.
            max_num_tokens_per_gpu: Largest local token count over the EP ranks
                this step, the same on every rank.
            do_finalize: Must be True.
            enable_pdl: Unused; the kernel sets its own launch attributes.

        Returns:
            BF16 ``[local_tokens, hidden]`` over every rank's experts, a view of
            the shared workspace valid until its next launch.
        """
        from tokenspeed_kernel.thirdparty.flashinfer.kimi_mega_moe import (
            get_kimi_mega_moe_runner,
        )

        del router_logits, num_tokens_global, enable_pdl
        if not do_finalize:
            raise ValueError("MXFP4 MegaMoE requires complete finalization")
        from tokenspeed_kernel.ops.moe.deep_gemm import current_mega_moe_live_requests

        runner = get_kimi_mega_moe_runner(plan, w)
        return runner.run(
            x,
            topk_ids,
            topk_weights,
            w._moe_backend_state,
            max_num_tokens_per_gpu,
            live_requests=current_mega_moe_live_requests(),
        )

    def _prepare_kimi_mega_moe_input_buffers(plan: dict, w: torch.nn.Module):
        from tokenspeed_kernel.thirdparty.flashinfer.kimi_mega_moe import (
            get_kimi_mega_moe_runner,
        )

        runner = get_kimi_mega_moe_runner(plan, w)
        return runner.input_buffers

    flashinfer_mxfp4_situ_mega_moe_apply._tokenspeed_prepare_input_buffers = (  # type: ignore[attr-defined]
        _prepare_kimi_mega_moe_input_buffers
    )

    # ===-------------------------------------------------------------------===#
    # MXFP4 MegaMoE: One-Sided GenPhase (NVIDIA SM100/SM103, multi-rank EP)
    # ===-------------------------------------------------------------------===#

    def onesided_mxfp4_situ_mega_moe_weights(plan: dict, w: torch.nn.Module) -> None:
        """Convert this rank's MXFP4 experts into block-major GenPhase layout.

        Rebinds the module's four weight parameters to the transformed tensors
        so the original checkpoint storage is released immediately and remains
        tracked by the memory saver's ``weights`` region.
        """
        from tokenspeed_kernel.thirdparty.flashinfer.kimi_onesided_mega_moe import (
            KimiOneSidedWeights,
            load_kimi_onesided_shard,
            prepare_kimi_onesided_mega_moe_weights,
        )

        del plan
        if w.tp_size != 1:
            raise ValueError("OneSided MXFP4 MegaMoE requires MoE TP=1")
        prepared = prepare_kimi_onesided_mega_moe_weights(
            w.w13_weight.data,
            w.w13_weight_scale.data,
            w.w2_weight.data,
            w.w2_weight_scale.data,
        )

        def rebind(original, transformed, *, is_scale, is_fc1):
            param = torch.nn.Parameter(transformed, requires_grad=False)
            param.weight_loader = partial(
                load_kimi_onesided_shard,
                rows=original.shape[1],
                columns=original.shape[2],
                is_scale=is_scale,
                is_fc1=is_fc1,
            )
            return param

        w.w13_weight = rebind(
            w.w13_weight, prepared.fc1[0], is_scale=False, is_fc1=True
        )
        w.w13_weight_scale = rebind(
            w.w13_weight_scale, prepared.fc1[1], is_scale=True, is_fc1=True
        )
        w.w2_weight = rebind(w.w2_weight, prepared.fc2[0], is_scale=False, is_fc1=False)
        w.w2_weight_scale = rebind(
            w.w2_weight_scale, prepared.fc2[1], is_scale=True, is_fc1=False
        )
        w._moe_backend_state = KimiOneSidedWeights(
            fc1=(w.w13_weight.data, w.w13_weight_scale.data),
            fc2=(w.w2_weight.data, w.w2_weight_scale.data),
        )

    def _onesided_mega_moe_supports(
        ep_size: int, num_experts: int, top_k: int, hidden: int
    ) -> bool:
        return (
            ep_size > 1
            and 0 < num_experts <= 16384
            and num_experts % ep_size == 0
            and 0 < top_k <= min(num_experts, 32)
            and 0 < hidden <= 16384
        )

    @register_kernel(
        "moe",
        "apply",
        name="onesided_mxfp4_situ_mega_moe_apply",
        solution="mega_moe",
        weight_preprocessor=onesided_mxfp4_situ_mega_moe_weights,
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 3),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"mxfp4"}),
            "activation": frozenset({"situ"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "topk_weights_dtype": frozenset({torch.float32}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "hidden_alignment": frozenset({512}),
            "ispp_alignment": frozenset({128}),
            "internal_activation_dtype": frozenset({"fp8"}),
            "supports_bias": frozenset({False}),
            "concurrent_shared_max_tokens": frozenset({CONCURRENT_SHARED_MAX_TOKENS}),
            "supports_k3_joint_projection": frozenset({True}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        _onesided_mega_moe_supports,
                        "ep_size",
                        "num_experts",
                        "top_k",
                        "hidden",
                    )
                }
            ),
        },
        # Preferred over flashinfer_mxfp4_situ_mega_moe_apply (PORTABLE - 1) on
        # multi-rank aligned MXFP4 SiTU under --moe-backend mega_moe.
        priority=Priority.PORTABLE,
    )
    def onesided_mxfp4_situ_mega_moe_apply(
        plan: dict,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        w: torch.nn.Module,
        router_logits: torch.Tensor | None,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_tokens_global: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """Run one-sided GenPhase dispatch, MXFP4 SiTU experts, and combine."""
        from tokenspeed_kernel.ops.moe.deep_gemm import current_mega_moe_live_requests
        from tokenspeed_kernel.thirdparty.flashinfer.kimi_onesided_mega_moe import (
            get_kimi_onesided_mega_moe_runner,
        )

        del router_logits, num_tokens_global, enable_pdl
        if not do_finalize:
            raise ValueError("OneSided MXFP4 MegaMoE requires complete finalization")
        runner = get_kimi_onesided_mega_moe_runner(plan, w)
        return runner.run(
            x,
            topk_ids,
            topk_weights,
            w._moe_backend_state,
            max_num_tokens_per_gpu,
            live_requests=current_mega_moe_live_requests(),
        )

    def _prepare_kimi_onesided_mega_moe_input_buffers(plan: dict, w: torch.nn.Module):
        from tokenspeed_kernel.thirdparty.flashinfer.kimi_onesided_mega_moe import (
            get_kimi_onesided_mega_moe_runner,
        )

        runner = get_kimi_onesided_mega_moe_runner(plan, w)
        return runner

    onesided_mxfp4_situ_mega_moe_apply._tokenspeed_prepare_input_buffers = (  # type: ignore[attr-defined]
        _prepare_kimi_onesided_mega_moe_input_buffers
    )


def cute_dsl_mxfp4_situ_moe_weights(plan: dict, w: torch.nn.Module):
    """Prepare expert-major MXFP4 weights and E8M0 scales for both grouped GEMMs.

    Args:
        plan: Selected registry plan.
        w: Module with packed E2M1 W13 [gate|up] and W2, and group-32 E8M0 scales.

    Returns:
        The four expert-major weight shards for the peer-weight store.
    """
    from tokenspeed_kernel.ops.communication.peer_weights import (
        ExpertWeightShard,
        PreparedExpertWeights,
    )
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        Mxfp4SiTUState,
        swizzle_scales,
    )
    from tokenspeed_kernel.ops.moe.flashinfer import _positive_situ_value

    experts, hidden, half_intermediate = w.w2_weight.shape
    intermediate = 2 * half_intermediate
    if hidden % 128 or intermediate % 128:
        raise ValueError("CuTe DSL MXFP4 SiTU requires 128-aligned hidden/intermediate")
    expected = (
        (w.w13_weight, (experts, 2 * intermediate, hidden // 2)),
        (w.w13_weight_scale, (experts, 2 * intermediate, hidden // 32)),
        (w.w2_weight, (experts, hidden, half_intermediate)),
        (w.w2_weight_scale, (experts, hidden, intermediate // 32)),
    )
    for tensor, shape in expected:
        if tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise ValueError(
                f"expected contiguous MXFP4 parameter with shape {shape}, got {tuple(tensor.shape)}"
            )
    if w.w13_input_layout != "concatenated":
        raise ValueError("CuTe DSL MXFP4 SiTU requires [gate | up] W13 rows")

    def interleave(t):
        # Each fused epilogue loads one group-32 up tile and its gate tile.
        return (
            t.view(experts, 2, intermediate // 32, 32, t.shape[-1])
            .flip(1)
            .transpose(1, 2)
            .contiguous()
            .view_as(t)
        )

    w.w13_weight.data = interleave(w.w13_weight.data)
    w.w13_weight_scale.data = interleave(w.w13_weight_scale.data.view(torch.uint8))
    w.w13_weight_scale.data = swizzle_scales(w.w13_weight_scale.data.view(torch.uint8))
    w.w2_weight_scale.data = swizzle_scales(w.w2_weight_scale.data.view(torch.uint8))
    w._moe_backend_state = Mxfp4SiTUState(
        hidden,
        intermediate,
        _positive_situ_value(w, "activation_situ_beta", "situ_beta"),
        _positive_situ_value(w, "activation_situ_linear_beta", "situ_linear_beta"),
    )
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    parameters = dict(w.named_parameters(recurse=False))
    return PreparedExpertWeights(
        layout="cute-dsl-mxfp4-mxfp8-situ-v3",
        shards=tuple(
            ExpertWeightShard(name, parameters[name], False) for name in names
        ),
    )


@register_kernel(
    "moe",
    "apply",
    name="cute_dsl_mxfp4_situ_routed_moe_apply",
    solution="flashinfer_cutedsl",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 3),
    ),
    signatures=format_signatures("x", "dense", {torch.bfloat16}),
    traits={
        "weight_dtype": frozenset({"mxfp4"}),
        "activation": frozenset({"situ"}),
        "routing_mode": frozenset({"precomputed_topk"}),
        "topk_weights_dtype": frozenset({torch.bfloat16}),
        "supports_deferred_finalize": frozenset({False}),
        "supports_ep": frozenset({False}),
        "supports_all_to_all_ep": frozenset({False}),
        "ispp_alignment": frozenset({128}),
        "hidden_alignment": frozenset({128}),
        "internal_activation_dtype": frozenset({"fp8"}),
        "supports_bias": frozenset({False}),
        "supports_peer_weights": frozenset({True}),
    },
    weight_preprocessor=cute_dsl_mxfp4_situ_moe_weights,
    priority=Priority.SPECIALIZED - 1,
)
def cute_dsl_mxfp4_situ_routed_moe_apply(
    plan: dict,
    x: torch.Tensor,
    w: torch.nn.Module,
    router_logits: torch.Tensor | None,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor | None,
    num_tokens_global: int | None,
    max_num_tokens_per_gpu: int | None,
    do_finalize: bool,
    enable_pdl: bool,
) -> torch.Tensor:
    """MXFP4 SiTU experts using the in-repo TensorRT-LLM CuTe DSL port.

    Args:
        plan: Registry plan, selected with precomputed routing and FP8 activation.
        x: Contiguous BF16 [tokens, hidden] input.
        w: Expert module prepared by ``cute_dsl_mxfp4_situ_moe_weights``.
        router_logits: Unused with precomputed routing.
        topk_weights: Contiguous [tokens, top_k] route weights.
        topk_ids: [tokens, top_k] global expert ids, with -1 for masked slots.
        num_tokens_global: Distributed token count; local execution needs no bound.
        max_num_tokens_per_gpu: Distributed capacity; scratch is sized from x.
        do_finalize: Must be True; routes are summed in FP32.
        enable_pdl: Whether the grouped GEMMs use programmatic dependent launch.

    Returns:
        BF16 [tokens, hidden] weighted expert outputs.
    """
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import apply_mxfp4_situ

    if not do_finalize:
        raise ValueError("CuTe DSL MXFP4 SiTU requires do_finalize=True")
    if topk_ids is None or topk_weights is None:
        raise ValueError("CuTe DSL MXFP4 SiTU requires precomputed top-k")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("CuTe DSL MXFP4 SiTU requires contiguous BF16 input")
    if w.w13_weight.shape[0] != w.num_experts:
        raise ValueError("CuTe DSL MXFP4 SiTU execution requires full expert views")
    if x.shape[1] != w._moe_backend_state.hidden:
        raise ValueError("CuTe DSL MXFP4 SiTU input hidden size differs from weights")
    if (
        topk_ids.ndim != 2
        or topk_weights.shape != topk_ids.shape
        or topk_ids.shape[0] != x.shape[0]
    ):
        raise ValueError("top-k tensors must have matching [tokens, top_k] shapes")
    if not 0 < topk_ids.shape[1] <= w.num_experts:
        raise ValueError("top-k width must be in [1, num_experts]")
    if not topk_weights.is_contiguous():
        raise ValueError("top-k weights must be contiguous")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("top-k ids must use int32 or int64")
    if topk_weights.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("top-k weights must use BF16 or FP32")
    if not (x.device == w.w13_weight.device == topk_ids.device == topk_weights.device):
        raise ValueError("MoE inputs, weights and routes must share one device")
    # Match the existing TRT-LLM precomputed-routing wrapper's BF16 scores.
    return apply_mxfp4_situ(
        x,
        w,
        topk_weights.to(torch.bfloat16),
        topk_ids,
        output=None,
        enable_pdl=enable_pdl,
    )
