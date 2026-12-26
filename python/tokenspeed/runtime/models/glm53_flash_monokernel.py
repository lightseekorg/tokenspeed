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

"""The decode monokernel seam of a GLM-5.3-Flash target
(``docs/design/monokernel.md``).

With ``--decode-monokernel``, every layer of a decode step of at most
``MAX_ROWS`` token rows runs its FFN half as one persistent launch a TP rank
(``tokenspeed_kernel.ops.model.glm53_flash.monokernel``): the attention
output's all-reduce, the attention post, the FFN mixes and norm, a MoE
layer's (3-44) router and routed and shared MXFP4 experts or a dense layer's
(0-2) block-FP8 MLP, the FFN all-reduce and the FFN post. The attention
sublayer keeps the regular code and hands the launch its unreduced
``o_proj`` output. A launch before another layer also computes that layer's
attention mixes and input (its tail), so the next layer skips its mHC
pre-mapping; before a DSA layer the tail also runs that layer's attention
front (projections, norms, indexer query and key, the MLA cache and KPool
writes), and the layer runs only its top-k selection, sparse core and
``o_proj``. Layer 0's attention starts from the regular pre-mapping, and the
last layer's launch returns the streams that the model's final norm reads.
Larger steps, where the regular kernels' expert scheduling wins, keep the
regular path; so does every forward that is not a decode step. Whether a
forward launches depends only on the forward, so every rank decides the
same.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.model.glm53_flash.monokernel import (
    Glm53FlashDsaFront,
    Glm53FlashFfnLayer,
    Glm53FlashFfnOutputs,
    glm53_flash_ffn_compile,
    glm53_flash_ffn_decode,
    glm53_flash_ffn_outputs,
    prepare_glm53_flash_ffn,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows, takes_group_fp8_rows
from tokenspeed.runtime.layers.mlp import GatedMLPFusion
from tokenspeed.runtime.models.monokernel import (
    MonokernelLayer,
    MonokernelState,
    unserved_error,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

# Iris uses Gluon dtypes unavailable on Ascend. Model discovery imports this
# module even when the serving model does not use decode monokernels.
if not current_platform().is_npu:
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_heap,
        iris_heap_bytes,
        iris_symmetric_heap,
        reserve_iris_heap,
    )

logger = logging.getLogger(__name__)

# The most token rows a step launches: one or two requests' MTP verifies
# (6 rows each with 5 draft tokens). Past them the regular kernels win (the
# launch's expert phase streams slower at 24 rows, see the kernel's README).
MAX_ROWS = 12


def served_rows(tokens_per_request: int) -> tuple[int, ...]:
    """The row counts of the steps the launches serve: whole requests of
    ``tokens_per_request`` tokens each (a decode token, or a verify's draft
    tokens plus one), up to ``MAX_ROWS``."""
    return tuple(range(tokens_per_request, MAX_ROWS + 1, tokens_per_request))


def takes_monokernel(rows: int, ctx: ForwardContext, served: tuple[int, ...]) -> bool:
    """Whether a forward of ``rows`` token rows (padded graph rows included)
    runs its MoE layers' FFN halves as launches: a decode step (one token a
    request, or a target verify) of ``served`` rows that keeps every row."""
    return (
        ctx.forward_mode.is_decode() and ctx.draft_narrowing is None and rows in served
    )


def monokernel_layer_ids(config) -> tuple[int, ...]:
    """The layers that run as launches: every layer, the dense layers and
    the MoE layers after them."""
    return tuple(
        i
        for i in range(config.num_hidden_layers)
        if config.mlp_layer_types[i] in ("dense", "sparse")
    )


class Glm53FlashMonokernel:
    """The packed FFN launches of one GLM-5.3-Flash target and the state
    they share.

    Args:
        model: The ``Glm53FlashModel``, its layers built from the monokernel
            layer class.
        mapping: The parallel mapping: attention TP, MoE TP and dense TP
            must be one group, with MoE EP 1, no attention DP and one
            pipeline stage.
        tokens_per_request: A decode step's tokens a request: the text
            config's ``decode_tokens_per_request`` (a speculative verify's
            draft tokens, or 1).
    """

    def __init__(self, model, mapping, tokens_per_request: int) -> None:
        if not (
            mapping.attn.tp_size == mapping.moe.tp_size > 1
            and mapping.moe.ep_size == 1
            and not mapping.attn.has_dp
            and mapping.attn.tp_group == mapping.moe.tp_ep_group
            and mapping.attn.tp_group == mapping.dense.tp_group
            and mapping.pp_size == 1
        ):
            raise RuntimeError(
                "--decode-monokernel needs attention TP, MoE TP and dense TP as "
                "one group with MoE EP 1, no attention DP and one pipeline stage"
            )
        self.model = model
        self.mapping = mapping
        self.rank = mapping.attn.tp_rank
        self.world = mapping.attn.tp_size
        self.tokens_per_request = tokens_per_request
        # The whole-request row counts; pack() drops those a launch refuses.
        self.rows = served_rows(tokens_per_request)
        if not self.rows:
            raise RuntimeError(
                f"--decode-monokernel serves at most {MAX_ROWS} rows a step; a "
                f"request's {tokens_per_request} tokens a step exceed it"
            )
        self.layer_ids = monokernel_layer_ids(model.config)
        # Packed layers by layer id (pack()).
        self.layers: dict[int, Glm53FlashFfnLayer] = {}
        # The layer after each launch layer that launches too (its tail's).
        self.next_layer: dict[int, int] = dict(
            zip(self.layer_ids[:-1], self.layer_ids[1:])
        )
        # Set by prepare_communication(): the mailbox and the group's heap
        # bases.
        self.scratch: torch.Tensor | None = None
        self.bases: torch.Tensor | None = None
        # Set by prepare_launches().
        self.state: MonokernelState | None = None
        # Two sets of outputs: a launch reads the previous launch's tail
        # (the next attention mixes) while it writes its own.
        self.outputs: tuple[Glm53FlashFfnOutputs, ...] = ()
        # This step's launches so far (the peer copies alternate by them).
        self.launches = 0
        # The next layer's attention input that the last launch's tail
        # computed (x, post, comb, E4M3 codes, scales, and before a DSA
        # layer its attention front or else None), until that layer takes
        # it.
        self.pending: tuple | None = None

    def _ffn_tensors(self, layer) -> dict:
        """A layer's FFN half as ``prepare_glm53_flash_ffn`` takes it: a MoE
        layer's router and experts, or a dense layer's MLP.

        Raises:
            ValueError: The layer's FFN does not run in a launch.
        """
        config = self.model.config
        constants = {
            "rms_eps": config.rms_norm_eps,
            "hc_eps": config.hc_eps,
            "norm_eps": layer.post_attention_layernorm.variance_epsilon,
            "sinkhorn_iters": config.hc_sinkhorn_iters,
            "swiglu_limit": config.swiglu_limit,
        }
        tensors = {
            "hc_fn": layer.hc_ffn_fn,
            "hc_scale": layer.hc_ffn_scale,
            "hc_base": layer.hc_ffn_base,
            "norm": layer.post_attention_layernorm.weight,
            "constants": constants,
        }
        mlp = layer.mlp
        if not layer.is_moe_layer:
            return {**tensors, "dense": self._dense_tensors(mlp)}
        if not mlp.shared_expert_fused:
            raise ValueError("the shared expert does not run in the routed launch")
        constants.update(
            routed_scale=config.routed_scaling_factor,
            top_k=config.num_experts_per_tok,
            n_group=config.n_group,
            topk_group=config.topk_group,
            norm_topk_prob=config.norm_topk_prob,
            scoring_func=config.scoring_func,
        )
        return {
            **tensors,
            "gate": mlp.gate.weight,
            "bias": mlp.gate.e_score_correction_bias,
            "experts": mlp.experts,
        }

    def _dense_tensors(self, mlp) -> dict:
        """A dense layer's MLP (``prepare_glm53_flash_ffn``'s ``dense``): its
        block-FP8 projections, read in place, and the row counts at which
        the regular path's producers quantize their inputs.

        Raises:
            ValueError: The MLP runs another activation or fusion, or its
                projections take their producers' rows at different counts.
        """
        config = self.model.config
        gate_up, down = mlp.gate_up_proj, mlp.down_proj
        if (
            mlp.fusion != GatedMLPFusion.NONE
            or not isinstance(mlp.act_fn, SiluAndMul)
            or mlp.act_fn.swiglu_limit != config.swiglu_limit
        ):
            raise ValueError("the dense MLP is not the unfused clamped SwiGLU")
        rows = range(1, MAX_ROWS + 1)
        fp8_rows = tuple(r for r in rows if takes_group_fp8_rows(gate_up, r))
        if fp8_rows != tuple(r for r in rows if takes_group_fp8_rows(down, r)):
            raise ValueError("the dense MLP's projections quantize their inputs apart")
        return {
            "w13": gate_up.weight,
            "s13": gate_up.weight_scale_inv,
            "w2": down.weight,
            "s2": down.weight_scale_inv,
            "expert_inter": config.moe_intermediate_size // self.world,
            "fp8_rows": fp8_rows,
        }

    def pack(self) -> None:
        """Pack every layer from the loaded weights and keep the row counts
        every layer's launch serves: a step launches every layer or none, so
        a row count one launch refuses keeps the regular path.

        Raises:
            ValueError: A layer cannot be packed; the error names every such
                layer with its reasons.
            RuntimeError: The launches refuse every whole-request row count.
        """
        layers = self.model.layers
        request_rows = served_rows(self.tokens_per_request)
        unserved: dict[int, list[str]] = {}
        self.layers = {}
        for position, i in enumerate(self.layer_ids):
            try:
                tensors = self._ffn_tensors(layers[i])
                if position + 1 < len(self.layer_ids):
                    # The next layer is a launch too: this launch ends with
                    # its attention boundary, and before a DSA layer with its
                    # attention front.
                    following = layers[self.layer_ids[position + 1]]
                    tensors["tail"] = {
                        "hc_fn": following.hc_attn_fn,
                        "hc_scale": following.hc_attn_scale,
                        "hc_base": following.hc_attn_base,
                        "norm": following.input_layernorm.weight,
                        "norm_eps": following.input_layernorm.variance_epsilon,
                    }
                    if not following.is_kda_layer:
                        tensors["dsa"] = following.self_attn.monokernel_front_tensors(
                            self.tokens_per_request
                        )
                self.layers[i] = prepare_glm53_flash_ffn(
                    max(request_rows), tensors, self.world
                )
            except (NoKernelFoundError, ValueError) as error:
                unserved[i] = [str(error)]
        if unserved:
            raise ValueError(unserved_error(type(self.model).__name__, unserved))
        refused = {
            rows: reason
            for packed in self.layers.values()
            for rows, reason in packed.refusals.items()
            if rows in request_rows
        }
        for rows, reason in sorted(refused.items()):
            logger.info(
                f"Decode monokernel: steps of {rows} rows keep the regular path "
                f"({reason})"
            )
        self.rows = tuple(rows for rows in request_rows if rows not in refused)
        if not self.rows:
            raise RuntimeError(
                "--decode-monokernel: the launches serve no decode step of "
                f"requests of {self.tokens_per_request} tokens"
            )

    def prepare_communication(self, device: torch.device) -> None:
        """Allocate the launches' mailbox on the attention TP group's Iris heap
        (reserved before the heap exists). It follows the communication
        lifecycle: a ``weights`` release keeps it mapped."""
        pairs = max(packed.scratch_pairs for packed in self.layers.values())
        reserve_iris_heap(
            "glm53-flash-monokernel", iris_heap_bytes((pairs,), torch.int64)
        )
        create_iris_heap()
        group = pg_manager.get_process_group("nccl", self.mapping.attn.tp_group)
        context, iris_group = iris_symmetric_heap(group, self.rank, device)
        self.scratch = context.zeros((pairs,), dtype=torch.int64)
        iris_group.finish_prepare()
        self.bases = iris_group.bases

    def prepare_launches(self, device: torch.device) -> None:
        """Allocate the step counter and the launches' outputs in the memory
        saver's ``runtime_states`` region (a ``weights`` release unmaps them
        and resume restores their contents and addresses), compile every
        served row count on every rank, then attach to the model's layers.
        Needs :meth:`prepare_communication` first."""
        saver = TorchMemorySaverAdapter.create(
            enable=device.type == "cuda"
            and global_server_args_dict["enable_memory_saver"],
            device=device.type,
        )
        first = self.layers[self.layer_ids[0]]
        # A layer packed with a DSA front allocates the front's outputs too;
        # every launch shares the two output sets.
        front = next((p for p in self.layers.values() if p.dsa), None)
        with saver.named_region("runtime_states"):
            self.state = MonokernelState(self.scratch)
            self.outputs = tuple(
                glm53_flash_ffn_outputs(front or first, device) for _ in range(2)
            )
        # A launch waits on its peers and a cold compile can outlast the
        # poll bound: every rank compiles every binary (one layer of each
        # kind: dense or MoE, with or without a tail and a DSA front), then
        # the ranks meet.
        kinds = {}
        for packed in self.layers.values():
            kinds.setdefault((packed.dense, packed.tail, packed.dsa), packed)
        for rows in self.rows:
            for packed in kinds.values():
                glm53_flash_ffn_compile(packed, rows, device, self.rank, packed.tail)
        dist.barrier(
            group=pg_manager.get_process_group("gloo", self.mapping.attn.tp_group)
        )
        for i in self.layer_ids:
            layer = self.model.layers[i]
            layer.monokernel = self
            layer.monokernel_state = self.state
        self.model.monokernel = self
        logger.info(
            f"Decode monokernel: GLM-5.3-Flash layers {self.layer_ids[0]}-"
            f"{self.layer_ids[-1]}, steps of {', '.join(map(str, self.rows))} rows "
            f"of {self.tokens_per_request}-token requests"
        )

    def start_step(self) -> None:
        """Reset the step's launch values (the model calls it before its
        layers)."""
        self.launches = 0
        self.pending = None
        self.state.start_step()

    def finish_step(self) -> None:
        """Move the step counter after a step that launched (the model calls
        it after its layers)."""
        if self.pending is not None:
            raise RuntimeError("a launch's tail found no next layer to take it")
        self.state.finish_step()

    def serves(self, ctx: ForwardContext, rows: int) -> bool:
        return takes_monokernel(rows, ctx, self.rows)

    def take_attention_input(self, rows: int, fp8_consumer: torch.nn.Module | None) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            GroupFp8Rows | None,
            Glm53FlashDsaFront | None,
        ]
        | None
    ):
        """The attention input that the previous launch's tail computed for
        the calling layer: ``(x, post [rows, 4], comb, fp8 rows, front)``,
        the fp8 rows when ``fp8_consumer`` takes them
        (``takes_group_fp8_rows``), the DSA layer's attention front when the
        tail ran it; None when the layer starts from its streams (layer
        0)."""
        if self.pending is None:
            return None
        x, post, comb, codes, scales, front = self.pending
        self.pending = None
        if x.shape[0] != rows:
            raise RuntimeError("a launch's tail served another row count")
        fp8 = None
        if fp8_consumer is not None and takes_group_fp8_rows(fp8_consumer, rows):
            fp8 = GroupFp8Rows(codes, scales)
        return x, post, comb, fp8, front

    def run(
        self,
        layer_id: int,
        attn_part: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        ctx: ForwardContext | None,
    ) -> torch.Tensor:
        """Launch layer ``layer_id``'s FFN half from this rank's attention
        output partial ``attn_part`` ``[rows, H]``, the streams entering the
        layer ``residual`` and the attention mixes ``post`` ``[rows, 4]`` and
        ``comb``. Returns the layer's output streams; with a tail it also
        leaves the next layer's attention input (:meth:`take_attention_input`),
        and before a DSA layer that layer's attention front, writing the
        layer's caches of the step ``ctx`` (None only for a launch without a
        front)."""
        packed = self.layers[layer_id]
        rows = attn_part.shape[0]
        outputs = self.outputs[self.launches % 2]
        caches = None
        if packed.dsa and packed.tail:
            following = self.model.layers[self.next_layer[layer_id]]
            caches = following.self_attn.decode_front_caches(ctx, rows)
        glm53_flash_ffn_decode(
            packed,
            attn_part=attn_part,
            residual=residual,
            post=post,
            comb=comb,
            outputs=outputs,
            tail=packed.tail,
            scratch=self.state.scratch,
            step=self.state.step,
            layer_index=layer_id,
            # The peer copies alternate launch by launch within a step. A
            # served step launches every layer (45, an odd count): the
            # step's last launch and the next step's first take the same
            # copy, and the regular collectives between them (the
            # embedding's and the logits' among them) keep the ranks within
            # one launch (docs/design/monokernel.md).
            parity=self.launches % 2,
            bases=self.bases,
            rank=self.rank,
            dsa=caches,
        )
        self.launches += 1
        self.state.launched = True
        if packed.tail:
            front = None
            if caches is not None:
                f = outputs.dsa
                front = Glm53FlashDsaFront(
                    query=f.query[:rows],
                    index_query=f.index_query[:rows],
                    index_kwg=f.index_kwg[:rows],
                    workspace=(),
                )
            self.pending = (
                outputs.x[:rows],
                outputs.post[:rows],
                outputs.comb[:rows],
                outputs.codes[:rows],
                outputs.scales[:rows],
                front,
            )
        return outputs.residual[:rows]


class Glm53FlashFfnMonokernelLayer(MonokernelLayer):
    """A GLM-5.3-Flash decoder layer (dense or MoE) whose served decode steps
    run the regular attention sublayer, then the FFN half as one launch. Put
    it before ``Glm53FlashDecoderLayer`` in the bases."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Set when the model's seam prepared the launches.
        self.monokernel: Glm53FlashMonokernel | None = None

    def launch_chain(self, rows: int, ctx: ForwardContext) -> int | None:
        # The launch keeps no per-request state: a verify's rows are plain
        # rows (chain 1).
        if self.monokernel is None or not self.monokernel.serves(ctx, rows):
            return None
        return 1

    def _decode(
        self,
        chain: int,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None]:
        """The attention sublayer (from the previous launch's tail, or from
        the streams' pre-mapping), then the launch. Returns the regular
        layer's ``(streams, None)``."""
        del chain
        if residual is not None or not self.mhc:
            raise RuntimeError("a GLM-5.3-Flash launch serves mHC layers only")
        if self.comm_manager.post_attn_all_reduce_group(ctx) is None:
            raise RuntimeError("the launch reduces a TP attention output")
        rows = hidden_states.shape[0]
        fp8_consumer = self._attn_fp8_consumer()
        handed = self.monokernel.take_attention_input(rows, fp8_consumer)
        if handed is None:
            x, post, comb, x_fp8 = self._mhc_input(
                hidden_states,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.input_layernorm,
                fp8_consumer,
            )
            post = post.reshape(rows, post.shape[1])
            front = None
        else:
            x, post, comb, x_fp8, front = handed
        if front is None:
            attn_part = self._attention(positions, x, x_fp8, ctx, out=None)
        else:
            # The previous launch ran this layer's attention front.
            attn_part = self.self_attn.forward_decode_from_front(front, ctx, out=None)
        return (
            self.monokernel.run(
                self.layer_id, attn_part, hidden_states, post, comb, ctx
            ),
            None,
        )


__all__ = [
    "MAX_ROWS",
    "Glm53FlashFfnMonokernelLayer",
    "Glm53FlashMonokernel",
    "monokernel_layer_ids",
    "served_rows",
    "takes_monokernel",
]
