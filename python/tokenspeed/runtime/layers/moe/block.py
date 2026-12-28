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

"""MoE block shared by models whose shared expert reads the routed experts' input."""

from __future__ import annotations

import enum
from collections.abc import Sequence

import torch
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
from tokenspeed_kernel.selection import NoKernelFoundError
from torch import nn

from tokenspeed.runtime.execution.forward_step import (
    get_is_capture_mode,
    get_is_cuda_graph_phase,
)
from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows
from tokenspeed.runtime.layers.dense.mxfp4 import Mxfp4LinearMethod
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.topk import (
    StandardTopKOutput,
    TopK,
    TopKOutput,
    TopKOutputFormat,
)
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.env import global_server_args_dict

# Largest batch whose weighted slot rows go to the fused all-reduce: one launch
# of its row-owned kernel. Larger batches keep the experts' own fold.
_SLOT_ROWS_MAX_TOKENS = 128


class MoEBlockFusion(enum.Enum):
    """A kernel that fuses steps of the MoE block."""

    # One epilogue reduces the routed rows and adds the shared output.
    FINALIZE_ADD_SHARED = "finalize_add_shared"
    # One kernel computes the router logits and selects the experts (biased
    # sigmoid routing over a plain linear router).
    ROUTER_TOPK = "router_topk"
    # The routed experts' launch runs the MXFP4 shared expert as one more
    # expert and adds its output (``MoELayer.fuse_shared_expert``).
    SHARED_EXPERT_IN_ROUTED = "shared_expert_in_routed"
    # The fused all-reduce + residual + RMSNorm after the block finalizes the
    # routed experts' deferred per-route outputs as it reads them
    # (``MoEBlock.forward_deferred_combine``).
    COMBINE_IN_ALLREDUCE = "combine_in_allreduce"
    # The fused all-reduce + residual + RMSNorm after the block adds the
    # separate shared expert's rows to the routed experts' finalized output,
    # read as one route of weight 1 (``MoEBlock.forward_deferred_combine``):
    # bitwise the block's own add.
    SHARED_ADD_IN_ALLREDUCE = "shared_add_in_allreduce"


class MoEBlock(nn.Module):
    """``experts(topk(router_logits(x))) + shared_experts(x)``.

    The caller builds the router, top-k, routed experts and optional shared
    expert, which fixes their parallel layout and quantization; the routed
    and shared outputs are partial sums the caller reduces. Under CUDA graphs
    the shared expert runs on ``alt_stream`` beside the router and routed
    experts (on HIP after them, see ``StreamFork``). ``fusions`` lists the
    fused kernels validated for the model, since each rounds differently from
    the separate kernels. A shared expert the routed launch takes after
    loading (``SHARED_EXPERT_IN_ROUTED``) leaves the block: ``shared_experts``
    is then None and ``shared_expert_fused`` True.
    """

    def __init__(
        self,
        gate: nn.Module,
        topk: TopK,
        experts: MoELayer,
        shared_experts: nn.Module | None,
        alt_stream: torch.cuda.Stream | None,
        fusions: Sequence[MoEBlockFusion],
    ) -> None:
        super().__init__()
        self.gate = gate
        self.shared_experts = shared_experts
        self.experts = experts
        self.topk = topk
        self.stream_fork = StreamFork(alt_stream)
        self.finalize_add_shared = MoEBlockFusion.FINALIZE_ADD_SHARED in fusions
        config = topk.topk_config
        # Per call a fused router kernel must still serve the batch shape.
        self.router_topk_fused = (
            MoEBlockFusion.ROUTER_TOPK in fusions
            and config.uses_sigmoid_bias_topk
            and config.router_bias_space == "score"
            and config.custom_routing_function is None
            and (config.output_format or TopKOutputFormat.STANDARD)
            == TopKOutputFormat.STANDARD
            and not topk.simulate_routing
            and experts.supports_precomputed_topk
        )
        self.fuse_shared_expert_in_routed = (
            MoEBlockFusion.SHARED_EXPERT_IN_ROUTED in fusions
            and shared_experts is not None
        )
        # Set once the routed launch took the shared expert after loading,
        # which also drops ``shared_experts``.
        self.shared_expert_fused = False
        self.combine_in_allreduce = MoEBlockFusion.COMBINE_IN_ALLREDUCE in fusions
        # Whether the experts leave their weighted slot rows to that kernel.
        self.defers_slot_rows = (
            self.combine_in_allreduce and experts.supports_defer_topk_reduce
        )
        # The unit weights of a combine whose routes already carry theirs, for
        # the rows it takes: the experts' slot rows, or their finalized output
        # as one route beside a separate shared expert (the rows of
        # ``--comm-fusion-max-num-tokens``). None without either.
        unit_shape = (0, 1)
        if self.defers_slot_rows:
            unit_shape = (_SLOT_ROWS_MAX_TOKENS, experts.top_k)
        elif (
            MoEBlockFusion.SHARED_ADD_IN_ALLREDUCE in fusions
            and shared_experts is not None
        ):
            unit_shape = (global_server_args_dict["comm_fusion_max_num_tokens"], 1)
        self.register_buffer(
            "unit_route_weights",
            torch.ones(unit_shape, dtype=torch.float32) if unit_shape[0] > 0 else None,
            persistent=False,
        )

    def router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The ``[tokens, experts]`` router logits for ``hidden_states``."""
        return self.gate(hidden_states)

    def fused_router_topk_output(
        self, hidden_states: torch.Tensor, prepared_routing: object | None
    ) -> StandardTopKOutput | None:
        """Top-k from one router GEMM and top-k kernel, when one serves the batch.

        The kernel rounds the logits to the router weight's dtype like the
        separate GEMM, and fills ``prepared_routing`` (the experts' routing
        buffers, or None) in the same launch; None leaves routing to the
        router and top-k modules.
        """
        config = self.topk.topk_config
        try:
            topk_weights, topk_ids = moe_topk(
                None,
                config.top_k,
                "sigmoid",
                "topk",
                config.renormalize,
                config.routed_scaling_factor,
                correction_bias=config.correction_bias,
                topk_indices_dtype=config.topk_indices_dtype,
                topk_weights_dtype=config.topk_weights_dtype,
                hidden_states=hidden_states,
                gate_weight=self.gate.weight,
                prepared_routing=prepared_routing,
                bias_space=config.router_bias_space,
            )
        except NoKernelFoundError:
            return None
        return StandardTopKOutput(topk_weights, topk_ids, None)

    def process_weights_after_loading(self, module: nn.Module) -> None:
        """Hand an MXFP4 shared expert to the routed launch when it can run it.

        Loaders visit this block before its children (``run_post_load_hooks``),
        so the shared expert's weights are still in checkpoint order; the
        routed kernel re-lays them out in place and owns them from then on.
        The block then drops the shared expert, so the loader never reaches
        its linears: their own hooks would prepare a second copy of the
        re-laid-out weights for a forward that no longer runs. Its
        checkpoint-order scales, which the kernel replaced, go with it.
        (``post_load_transformed_modules`` then lists the block, so in-place
        checkpoint reloads are refused.)
        """
        if (
            not self.fuse_shared_expert_in_routed
            or self.shared_expert_fused
            or self.experts.plan.get("fuse_shared_expert") is None
        ):
            return
        gate_up = self.shared_experts.gate_up_proj
        down = self.shared_experts.down_proj
        if (
            not isinstance(gate_up.quant_method, Mxfp4LinearMethod)
            or not isinstance(down.quant_method, Mxfp4LinearMethod)
            or gate_up.mxfp4_linear_weight is not None
            or down.mxfp4_linear_weight is not None
        ):
            return
        self.experts.process_weights_after_loading(self.experts)
        self.shared_expert_fused = self.experts.fuse_shared_expert(
            gate_up.weight.data,
            gate_up.weight_scale.data,
            down.weight.data,
            down.weight_scale.data,
        )
        if self.shared_expert_fused:
            self.shared_experts = None
            # No separate shared expert left to add in the all-reduce.
            self.unit_route_weights = None

    def get_moe_routed_weights(self) -> list[torch.Tensor]:
        """The routed experts' slot tensors, ``[num_local, ...]`` each."""
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"] and "shared_experts" not in name
        ]

    def route(self, hidden_states: torch.Tensor) -> tuple[TopKOutput, object | None]:
        """The top-k of ``hidden_states`` and the experts' prepared routing.

        The fused router also does the experts' routing launch when the
        experts take prepared routing for this batch; otherwise the prepared
        routing is None.
        """
        num_tokens = hidden_states.shape[0]
        if self.router_topk_fused and num_tokens > 0:
            routing_prepared = self.experts.prepare_routing(num_tokens)
            topk_output = self.fused_router_topk_output(hidden_states, routing_prepared)
            if topk_output is not None:
                return topk_output, routing_prepared
        router_logits = self.router_logits(hidden_states)
        if num_tokens > 0:
            return self.topk(hidden_states, router_logits), None
        empty = self.topk.empty_topk_output(
            hidden_states.device,
            hidden_states=hidden_states,
            router_logits=router_logits,
        )
        return empty, None

    def defers_combine(self, num_tokens: int) -> bool:
        """Whether ``forward_deferred_combine`` serves a batch of this size.

        The fused all-reduce computes the experts' own finalize only for
        token-order deferred routes whose finalize is the slot-order sum
        (``MoELayer.deferred_finalize_is_slot_sum``), and needs the shared
        expert, if any, inside the routed launch. A separate shared expert's
        add runs there instead (``SHARED_ADD_IN_ALLREDUCE``) where the block
        adds it to the routed output itself, not in a fused finalize. Experts
        that leave weighted slot rows (``MoELayer.supports_defer_topk_reduce``)
        defer with or without a separate shared expert, at decode batch sizes.
        """
        if num_tokens <= 0:
            return False
        if self.defers_slot_rows or self.shared_experts is not None:
            return (
                self.unit_route_weights is not None
                and num_tokens <= self.unit_route_weights.shape[0]
                and not self._finalize_adds_shared()
            )
        return (
            self.combine_in_allreduce
            and self.experts.deferred_finalize_is_slot_sum
            and self.experts.deferred_output_is_token_order
        )

    def _finalize_adds_shared(self) -> bool:
        """Whether ``forward`` defers the routed finalize to the fused
        finalize that adds the shared expert (``FINALIZE_ADD_SHARED``)."""
        return (
            self.finalize_add_shared
            and self.experts.supports_deferred_cuda_finalize
            and not self.shared_expert_fused
        )

    def forward_deferred_combine(
        self,
        hidden_states: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        shared_input_fp8: GroupFp8Rows | None = None,
    ) -> DeferredMoECombine:
        """``forward``, leaving the finalize to the fused all-reduce after it.

        For a caller whose next step is a fused all-reduce + residual +
        RMSNorm (``CommManager.input_reduce_norm`` / ``final_norm``), which
        finalizes the experts' deferred routes as it reads them. Requires
        ``defers_combine``. ``shared_input_fp8`` is ``forward``'s.
        """
        self._require_reader(shared_input_fp8)
        if self.unit_route_weights is not None:
            # Rows that need no weight: ``BF16(row * 1)`` is the row. The slot
            # rows sum to the experts' own fold, rounded once before the shared
            # row; the finalized output is one route. Adding the shared row in
            # FP32 and rounding once is the block's own BF16 add.
            routed_output, shared_output = self._routed_and_shared(
                hidden_states,
                num_global_tokens,
                max_num_tokens_per_gpu,
                shared_input_fp8,
                do_finalize=True,
                out=None,
                defer_topk_reduce=self.defers_slot_rows,
            )
            return DeferredMoECombine(
                route_outputs=routed_output,
                route_weights=self.unit_route_weights[: hidden_states.shape[0]],
                shared_outputs=shared_output,
            )
        topk_output, routing_prepared = self.route(hidden_states)
        route_outputs, route_weights, row_map = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=False,
            routing_prepared=routing_prepared,
            routing_staged=False,
        )
        if row_map is not None:
            raise RuntimeError(
                "a deferred MoE finalize needs token-order routes with every row "
                "defined"
            )
        # A shared expert in the routed launch adds its rows after the routes.
        num_routes = hidden_states.shape[0] * self.experts.top_k
        return DeferredMoECombine(
            route_outputs=route_outputs[:num_routes],
            route_weights=route_weights,
            shared_outputs=(
                route_outputs[num_routes:] if self.shared_expert_fused else None
            ),
        )

    def _require_reader(self, shared_input_fp8: GroupFp8Rows | None) -> None:
        """Refuse quantized rows that no separate shared expert reads."""
        if shared_input_fp8 is not None and self.shared_experts is None:
            raise ValueError(
                "block-FP8 shared-expert rows need the separate shared expert"
            )

    def _routed_and_shared(
        self,
        hidden_states: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        shared_input_fp8: GroupFp8Rows | None,
        *,
        do_finalize: bool,
        out: torch.Tensor | None,
        defer_topk_reduce: bool,
    ) -> tuple[object, torch.Tensor | None]:
        """The routed experts' output (``MoELayer.forward``'s options) and the
        separate shared expert's rows, or None."""
        # Warm the shared-expert branch serially on its capture stream, then
        # overlap it with routed experts during capture.
        with self.stream_fork.scope(
            enable=get_is_cuda_graph_phase(), overlap=get_is_capture_mode()
        ) as fork:
            topk_output, routing_prepared = self.route(hidden_states)

            routed_output = self.experts(
                hidden_states=hidden_states,
                topk_output=topk_output,
                num_global_tokens=num_global_tokens,
                max_num_tokens_per_gpu=max_num_tokens_per_gpu,
                do_finalize=do_finalize,
                routing_prepared=routing_prepared,
                out=out,
                defer_topk_reduce=defer_topk_reduce,
                routing_staged=False,
            )

            shared_output = None
            with fork.branch():
                if self.shared_experts is not None and hidden_states.shape[0] > 0:
                    # Only callers that quantized the input pass FP8 rows;
                    # other models' shared experts keep their plain call.
                    shared_output = (
                        self.shared_experts(hidden_states)
                        if shared_input_fp8 is None
                        else self.shared_experts(hidden_states, x_fp8=shared_input_fp8)
                    )
        return routed_output, shared_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        shared_input_fp8: GroupFp8Rows | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``shared_input_fp8``: ``hidden_states`` as its producer quantized
        them for the shared expert's gate/up projection
        (``takes_group_fp8_rows``), or None. ``out``: optional contiguous
        ``[tokens, hidden]`` destination of the block output, such as
        producer-direct all-reduce memory; the routed and shared outputs are
        summed into it, or a routed launch that also runs the shared expert
        writes it there (``MoELayer.supports_out``)."""
        self._require_reader(shared_input_fp8)
        # Checked per call: a model may disable deferral after construction.
        # A routed launch that took the shared expert finalizes its rows itself.
        deferred = self._finalize_adds_shared()
        # Without a separate shared expert to add, the routed launch's output
        # is the block's: a kernel that takes a destination writes it there.
        routed_out = (
            out
            if out is not None
            and not deferred
            and (self.shared_experts is None or self.shared_expert_fused)
            and self.experts.supports_out
            else None
        )

        routed_output, shared_output = self._routed_and_shared(
            hidden_states,
            num_global_tokens,
            max_num_tokens_per_gpu,
            shared_input_fp8,
            do_finalize=not deferred,
            out=routed_out,
            defer_topk_reduce=False,
        )

        if deferred:
            gemm2_out, expert_weights, expanded_idx = routed_output
            output = moe_finalize_fuse_shared(
                gemm2_out,
                expanded_idx,
                expert_weights,
                shared_output,
                top_k=self.topk.topk_config.top_k,
                hidden_dim=hidden_states.shape[-1],
            )
        elif shared_output is not None:
            return torch.add(routed_output, shared_output, out=out)
        else:
            output = routed_output
        if out is None or output is out:
            return output
        out.copy_(output)
        return out
