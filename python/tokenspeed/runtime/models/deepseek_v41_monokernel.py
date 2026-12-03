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

"""The decode monokernel seam of a DeepSeek V4.1 target
(``docs/design/monokernel.md``).

With ``--decode-monokernel``, every decoder layer of a decode step of at most
``MAX_ROWS`` token rows runs its FFN half as one persistent launch a TP rank
(``tokenspeed_kernel.ops.model.deepseek_v41.monokernel``): the attention
output's all-reduce, the attention sublayer's mHC post, the FFN sublayer's
mixes and norm, the router, the shared and routed experts and the MoE
output's all-reduce. The layer's attention sublayer keeps the regular code
and hands the launch its unreduced ``wo_b`` output. Every other forward runs
the regular layers.

A launch takes the regular layer's boundary and returns it: the residual
streams after the attention post, the FFN mixes, and the MoE output as the
next layer's pending post (with no deferred reduction), so launched and
regular layers follow each other freely. Within a forward, every layer
launches or none does: whether a forward launches depends on it alone
(its mode and rows), so every rank decides the same.

After loading, :meth:`DeepseekV41Monokernel.pack` packs the layers;
``prepare_communication_runtime`` allocates the launches' mailbox on the
attention TP group's Iris heap and compiles every served row count
(:meth:`DeepseekV41Monokernel.prepare`).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import (
    FusedFfnLayer,
    deepseek_v41_ffn_compile,
    deepseek_v41_ffn_decode,
    prepare_deepseek_v41_ffn,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.models.monokernel import (
    NO_KERNEL,
    MonokernelState,
    unserved_error,
)

# Iris uses Gluon dtypes unavailable on Ascend. Model discovery imports this
# module even when the serving model does not use decode monokernels.
if not current_platform().is_npu:
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_heap,
        iris_heap_bytes,
        iris_symmetric_heap,
        reserve_iris_heap,
    )

# Token rows of a launch at most. The kernel takes up to 48, but past 2
# requests' DSpark verify blocks of 6 its routed experts (one weight stream
# a row's pick) fall behind the regular path's sorted MoE (8k / 1k decode,
# synthetic acceptance, MI350X TP4: 12.6% and 9.1% lower TPOT at 6 and 12
# rows, 11.7% higher at 24).
MAX_ROWS = 12


def served_rows(tokens_per_request: int) -> tuple[int, ...]:
    """The row counts the launches serve: whole requests of
    ``tokens_per_request`` tokens (a decode step's rows), up to ``MAX_ROWS``."""
    return tuple(range(tokens_per_request, MAX_ROWS + 1, tokens_per_request))


class DeepseekV41Monokernel:
    """The packed FFN launches of one DeepSeek V4.1 target and the state they
    share.

    Args:
        model: The ``DeepseekV41Model``.
        mapping: The parallel mapping: attention TP and MoE TP must be one
            group, with MoE EP 1 and no attention DP.
        tokens_per_request: A decode step's tokens a request (the DSpark
            draft width plus one, or 1).
    """

    def __init__(self, model, mapping, tokens_per_request: int) -> None:
        reasons = []
        if not (
            mapping.attn.tp_size == mapping.moe.tp_size
            and mapping.attn.tp_size > 1
            and mapping.moe.ep_size == 1
            and not mapping.attn.has_dp
            and mapping.attn.tp_group == mapping.moe.tp_ep_group
            and mapping.pp_size == 1
        ):
            reasons.append("attention TP and MoE TP are not one group with MoE EP 1")
        if reasons:
            raise RuntimeError(f"--decode-monokernel: {'; '.join(reasons)}")
        self.model = model
        self.mapping = mapping
        self.rank = mapping.attn.tp_rank
        self.world = mapping.attn.tp_size
        self.rows = served_rows(tokens_per_request)
        self.layers: dict[int, FusedFfnLayer] = {}
        self.state: MonokernelState | None = None
        self.bases: torch.Tensor | None = None
        # Each layer's outputs (a launch of r rows writes the first r rows):
        # the residual, the FFN pre / post / comb mixes and the MoE output.
        self.outputs: dict[int, tuple[torch.Tensor, ...]] = {}
        # This step's launches so far (their count alternates the peer copies).
        self.launches = 0

    def pack(self) -> None:
        """Pack every layer (after loading; again after a weight update).
        Raises, naming each layer and why, when one cannot be packed."""
        config = self.model.config
        unserved: dict[int, list[str]] = {}
        for i, layer in enumerate(self.model.layers):
            ffn = layer.ffn
            shared = ffn.shared_experts
            experts = ffn.experts
            swiglu = experts.swiglu_arg
            tensors = {
                "hc_fn": layer.hc_ffn_fn,
                "hc_scale": layer.hc_ffn_scale,
                "hc_base": layer.hc_ffn_base,
                "norm": layer.ffn_norm.weight,
                "gate": ffn.gate.weight,
                "bias": ffn.gate.e_score_correction_bias,
                "shared": (
                    shared.gate_up_proj.weight,
                    shared.gate_up_proj.weight_scale_inv,
                    shared.down_proj.weight,
                    shared.down_proj.weight_scale_inv,
                ),
                "experts": experts,
                "constants": {
                    "rms_eps": layer.ffn_norm.variance_epsilon,
                    "hc_eps": config.hc_eps,
                    "sinkhorn_iters": config.hc_sinkhorn_iters,
                    "routed_scale": ffn.routed_scaling_factor,
                    "swiglu": (
                        1.0 if swiglu is None or swiglu.alpha is None else swiglu.alpha,
                        0.0 if swiglu is None or swiglu.limit is None else swiglu.limit,
                        0.0 if experts.swiglu_beta is None else experts.swiglu_beta,
                    ),
                    "top_k": config.num_experts_per_tok,
                },
            }
            if shared.act_fn.swiglu_limit != tensors["constants"]["swiglu"][1]:
                unserved[i] = ["the shared expert's SwiGLU limit differs"]
                continue
            if ffn.gate.tid2eid is not None:
                unserved[i] = ["a hash-routed MoE layer"]
                continue
            try:
                packed = prepare_deepseek_v41_ffn(
                    max_rows=MAX_ROWS, tensors=tensors, world=self.world
                )
            except ValueError as exc:
                unserved[i] = [f"the packer refused it ({exc})"]
                continue
            if packed is None:
                unserved[i] = [NO_KERNEL]
                continue
            self.layers[i] = packed
            layer.monokernel = self
        if unserved:
            raise RuntimeError(unserved_error("DeepSeek V4.1", unserved))

    def reserve(self) -> None:
        """Reserve the mailbox on the Iris heap (before the heap exists)."""
        pairs = max(packed.scratch_pairs for packed in self.layers.values())
        reserve_iris_heap(
            "deepseek-v41-monokernel", iris_heap_bytes((pairs,), torch.int64)
        )

    def prepare(self, device: torch.device) -> None:
        """Create the heap, allocate the mailbox and the outputs, and compile
        every served row count on every rank (eager, before graph capture)."""
        create_iris_heap()
        group = pg_manager.get_process_group("nccl", self.mapping.attn.tp_group)
        context, iris_group = iris_symmetric_heap(group, self.rank, device)
        pairs = max(packed.scratch_pairs for packed in self.layers.values())
        self.state = MonokernelState(context.zeros((pairs,), dtype=torch.int64))
        iris_group.finish_prepare()
        self.bases = iris_group.bases
        hidden = self.model.config.hidden_size
        rows = max(self.rows)
        self.outputs = {
            i: (
                torch.zeros(rows, 4, hidden, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, 4, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
            )
            for i in self.layers
        }
        # A launch waits on its peers, and a cold compile can take longer on
        # one rank than the poll bound: every rank compiles every binary
        # first, then the ranks meet.
        first = next(iter(self.layers.values()))
        for r in self.rows:
            deepseek_v41_ffn_compile(first, r, device, self.rank)
        dist.barrier(
            group=pg_manager.get_process_group("gloo", self.mapping.attn.tp_group)
        )

    def start_step(self) -> None:
        """Before the layers of a forward."""
        self.launches = 0
        if self.state is not None:
            self.state.start_step()

    def finish_step(self) -> None:
        """After the layers: a new tag for the next forward's launches."""
        if self.state is not None:
            self.state.finish_step()

    def serves(
        self, ctx: ForwardContext, rows: int, image_mask: torch.Tensor | None
    ) -> bool:
        """Whether this forward launches its layers' FFN halves. It depends
        only on the forward, so every rank decides the same."""
        return (
            self.state is not None
            and ctx.forward_mode is not None
            and ctx.forward_mode.is_decode()
            and ctx.query_shard is None
            and image_mask is None
            and rows in self.rows
        )

    def run(
        self,
        layer_id: int,
        residual: torch.Tensor,
        attn_part: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Launch layer ``layer_id``'s FFN half. Returns the residual after
        the attention post, the FFN pre, post and comb mixes, and the MoE
        output (all-reduced)."""
        rows = attn_part.shape[0]
        outputs = tuple(t[:rows] for t in self.outputs[layer_id])
        residual_out, pre_out, post_out, comb_out, out = outputs
        deepseek_v41_ffn_decode(
            self.layers[layer_id],
            attn_part=attn_part,
            residual=residual,
            post=post,
            comb=comb,
            pre=pre,
            residual_out=residual_out,
            pre_out=pre_out,
            post_out=post_out,
            comb_out=comb_out,
            out=out,
            scratch=self.state.scratch,
            step=self.state.step,
            layer_index=layer_id,
            # Launches alternate the peer copies. A forward launches every
            # layer (an even count), so the alternation runs on across steps.
            parity=self.launches % 2,
            bases=self.bases,
            rank=self.rank,
        )
        self.launches += 1
        self.state.launched = True
        return outputs
