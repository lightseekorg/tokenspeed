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
48 token rows (32 at TP2, 12 at TP4) runs its FFN half as one persistent launch a TP rank
(``tokenspeed_kernel.ops.model.deepseek_v41.monokernel``). The attention
sublayer keeps the regular code and hands the launch its unreduced ``wo_b``
output. The launch returns the regular layer boundary (the residual after the
attention post, the FFN mixes and the MoE output as the next layer's pending
post), so launched and regular layers interleave. Whether a forward launches
depends only on the forward, so every rank decides the same.

A launch whose next layer takes its input fused (no Engram write or stage
end between them) also computes that layer's attention boundary: the HC
post of its own MoE output, the next attention mixes and the next attention
input, so the next layer starts at its attention projections.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.model.deepseek_v41.monokernel import (
    CompressorWrite,
    FusedFfnLayer,
    IndexSelection,
    deepseek_v41_ffn_compile,
    deepseek_v41_ffn_decode,
    deepseek_v41_front_compile,
    deepseek_v41_front_decode,
    prepare_deepseek_v41_ffn,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.models.monokernel import MonokernelState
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
        if not (
            mapping.attn.tp_size == mapping.moe.tp_size > 1
            and mapping.moe.ep_size == 1
            and not mapping.attn.has_dp
            and mapping.attn.tp_group == mapping.moe.tp_ep_group
            and mapping.pp_size == 1
        ):
            raise RuntimeError(
                "--decode-monokernel needs attention TP and MoE TP as one group "
                "with MoE EP 1"
            )
        self.model = model
        self.mapping = mapping
        self.rank = mapping.attn.tp_rank
        self.world = mapping.attn.tp_size
        # The top-k global rows a decode query attends (the attention core's).
        self.index_topk = int(model.config.index_topk)
        # Up to 8 requests' DSpark verify blocks. At TP2 the output
        # projection's woa runs one round of 128 tasks a 16-row tile: up to
        # 32 rows. At TP4 the regular decode path is faster from 3 requests'
        # verify blocks (18 rows) on.
        max_rows = {2: 32, 4: 12}.get(self.world, 48)
        self.rows = tuple(range(tokens_per_request, max_rows + 1, tokens_per_request))
        if not self.rows:
            raise RuntimeError(
                f"--decode-monokernel serves at most {max_rows} rows a step at "
                f"TP{self.world}; a request's {tokens_per_request} tokens a step "
                "exceed it"
            )
        self.layers: list[FusedFfnLayer] = []
        # The layers packed with the next layer's attention boundary.
        self._joining: set[int] = set()
        # The layers packed with the attention front and output projections.
        self._fronted: set[int] = set()
        self._window_only: set[int] = set()
        self._entered: set[int] = set()
        self._front_mixes: set[int] = set()
        self._engram_joining: set[int] = set()
        # The next layer's Engram hash ids and row mask of an engram-joining
        # launch: the model sets them before the layer runs (run reads them).
        self.engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None
        self.launches = 0
        # Set by prepare().
        self.state: MonokernelState | None = None
        self.bases: torch.Tensor | None = None
        self.outputs: list[tuple[torch.Tensor, ...]] = []
        self.front_scratch: torch.Tensor | None = None
        # The joins' partial sums of the next attention mixes (front_mixes).
        self.mix_part: torch.Tensor | None = None
        self.front_outputs: tuple[torch.Tensor, ...] = ()
        # A window-only layer's attention core operands for the global rows.
        self._no_global: tuple[torch.Tensor, ...] = ()
        self.index_outputs: tuple[torch.Tensor, ...] = ()
        self.entry_outputs: tuple[torch.Tensor, ...] = ()
        # The fronted index sources' selection kinds (the front projects the
        # indexer's query and selects the layer's top-k rows).
        self._indexed: dict[int, str] = {}
        # The index geometry builds a step's index fronts wait for: the
        # model's forward sets them each step, and a fronted index source's
        # layer waits on them before it builds its selection (run_front's
        # select).
        self.geometry_events: list = []

    def pack(self) -> None:
        """Pack every layer from the loaded weights."""
        config = self.model.config
        self.layers = []
        layers = self.model.layers
        # Layers whose attention runs as the front launch and the FFN launch
        # from the rotated query: a BF16 wo_a, and an indexer that reads the
        # front's q latent codes. The attention core reads a whole local KV
        # cache (no KV parallelism).
        self._fronted = {
            i
            for i, layer in enumerate(layers)
            if self.mapping.attn.kvp_size == 1
            and not layer.attn.wo_a_fp8
            and layer.attn.indexer_reads_fp8
        }
        self._indexed = {
            i: (
                "reindex"
                if not layers[i].attn.is_kv_source
                else ("produce" if i == config.candidate_source_layer_id else "full")
            )
            for i in self._fronted
            if layers[i].attn.indexer is not None
        }
        # A fronted launch before an Engram layer writes its Engram first (the
        # TP-sharded table's rows, all-reduced through the mailbox). Before
        # any other Engram layer, and for a table in host memory or sharded
        # over an Engram group, the model applies the Engram itself.
        self._engram_joining = {
            i
            for i in self._fronted
            if i + 1 < len(layers)
            and layers[i + 1].engram is not None
            and layers[i + 1].engram.embed.needs_tp_reduce
            and not layers[i + 1].engram.embed.host_backed
        }
        # A launch ends with the next boundary only before a fronted layer
        # (whose front computes the boundary's mixes) that no model-side
        # Engram precedes, or as the last (with the model's final norm, its
        # x the model's output).
        self._joining = {
            i
            for i in range(len(layers))
            if i + 1 == len(layers)
            or (
                i + 1 in self._fronted
                and (layers[i + 1].engram is None or i in self._engram_joining)
            )
        }
        # Fronted layers no launch computes the input of (the first layer, a
        # layer after a launch that does not end with its boundary): their
        # front starts from the residual.
        self._entered = {
            i for i in self._fronted if i == 0 or i - 1 not in self._joining
        }
        # Fronts that compute their attention mixes from the previous
        # launch's join partials (an Engram tail computes them itself).
        self._front_mixes = {
            i
            for i in self._fronted
            if i not in self._entered and i - 1 not in self._engram_joining
        }
        # Fronted layers that attend only their SWA window (no global cache).
        self._window_only = {
            i for i in self._fronted if layers[i].attn.compress_ratio == 0
        }
        for i, layer in enumerate(layers):
            ffn = layer.ffn
            shared = ffn.shared_experts
            experts = ffn.experts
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
                        experts.swiglu_arg.alpha,
                        experts.swiglu_arg.limit,
                        experts.swiglu_beta,
                    ),
                    "top_k": config.num_experts_per_tok,
                    "hash_routing": ffn.gate.tid2eid is not None,
                },
            }
            if i in self._engram_joining:
                engram = self.model.layers[i + 1].engram
                embed = engram.embed
                tensors["engram"] = {
                    "table": embed.weight,
                    "table_s": embed.scale,
                    "start": embed.row_start,
                    "end": embed.row_end,
                    "total": embed.num_embeddings,
                    "wkv": engram.wkv.weight,
                    "wkv_s": engram.wkv.weight_scale_inv,
                    "qw": engram.q_weight,
                    "kw": engram.k_weight,
                    "eps": engram.eps,
                }
            if i in self._joining:
                # The last launch's mixes are unread: any layer's weights.
                following = self.model.layers[min(i + 1, len(layers) - 1)]
                norm = following.attn_norm if i + 1 < len(layers) else self.model.norm
                tensors["tail"] = {
                    "hc_fn": following.hc_attn_fn,
                    "hc_scale": following.hc_attn_scale,
                    "hc_base": following.hc_attn_base,
                    "norm": norm.weight,
                    "rms_eps": norm.variance_epsilon,
                }
            if i in self._fronted:
                attn = layer.attn
                attn.rotary_emb._prepare_cache(attn.wq_b.weight.device)
                tensors["front"] = {
                    "wqkv": attn.wq_a_wkv.weight,
                    "wqkv_s": attn.wq_a_wkv.weight_scale_inv,
                    "q_norm": attn.q_norm.weight,
                    "kv_norm": attn.kv_norm.weight,
                    "q_eps": attn.q_norm.variance_epsilon,
                    "kv_eps": attn.kv_norm.variance_epsilon,
                    "wqb": attn.wq_b.weight,
                    "wqb_s": attn.wq_b.weight_scale_inv,
                    "cos_sin": attn.rotary_emb.cos_sin_cache,
                }
                compressor = attn.compressor
                if compressor is not None:
                    tensors["front"]["compress"] = {
                        "w": (
                            compressor.wkv_wgate.weight
                            if compressor.ratio == 2
                            else compressor.wkv.weight
                        ),
                        "ratio": compressor.ratio,
                        "norm": compressor.norm.weight,
                        "eps": compressor.norm.variance_epsilon,
                        "wk": attn.indexer.wk.weight,
                        "k_norm": attn.indexer.k_norm.weight,
                        "k_eps": attn.indexer.k_norm.variance_epsilon,
                    }
                if attn.indexer is not None:
                    tensors["front"]["index"] = {
                        "wqb": attn.indexer.wq_b.weight,
                        "wqb_s": attn.indexer.wq_b.weight_scale_inv,
                        "wp": attn.indexer.weights_proj.weight,
                        "scale": attn.indexer.scale,
                    }
                if i in self._entered:
                    tensors["front"]["entry"] = {
                        "hc_fn": layer.hc_attn_fn,
                        "hc_scale": layer.hc_attn_scale,
                        "hc_base": layer.hc_attn_base,
                        "norm": layer.attn_norm.weight,
                    }
                tensors["head"] = {
                    "woa": attn.wo_a.weight.view(attn.n_local_groups, 1024, -1),
                    "wob": attn.wo_b.weight,
                    "wob_s": attn.wo_b.weight_scale_inv,
                }
            self.layers.append(
                prepare_deepseek_v41_ffn(max(self.rows), tensors, self.world)
            )

    def enters(self, layer_id: int) -> bool:
        """Whether a layer's front starts from its residual streams.

        Whether layer ``layer_id``'s front starts from its residual
        streams (no launch computes its input).
        """
        return layer_id in self._entered

    def fronts(self, layer_id: int) -> bool:
        """Whether a layer runs as the front and FFN launches.

        Whether layer ``layer_id`` runs as the front launch and the FFN
        launch from the attention output (it was packed with them).
        """
        return layer_id in self._fronted

    def no_global(self, rows: int) -> tuple[torch.Tensor, ...]:
        """Return a window-only layer's global core operands.

        The attention core's global cache, slots and lengths for a
        window-only layer: a placeholder page and no rows.
        """
        glb, slots, lens = self._no_global
        return glb, slots[:rows], lens[:rows]

    def front_mixes(self, layer_id: int) -> bool:
        """Whether a layer's front computes the boundary's attention mixes.

        Whether layer ``layer_id``'s front computes the attention mixes of
        the boundary the previous launch ended with (:meth:`run_front`).
        """
        return layer_id in self._front_mixes

    def engram_joins(self, layer_id: int, rows: int) -> bool:
        """Whether a layer's launch can end with the next Engram write.

        Whether layer ``layer_id``'s launch of ``rows`` rows can end with
        the next layer's Engram write and its attention boundary
        (:attr:`engram_inputs`): the write serves up to the packed layer's
        ``engram_max_rows``.
        """
        return (
            layer_id in self._engram_joining
            and rows <= self.layers[layer_id].engram_max_rows
        )

    def joins(self, layer_id: int) -> bool:
        """Whether layer ``layer_id``'s launch can end with the next layer's
        attention boundary (it was packed with it)."""
        return layer_id in self._joining

    def prepare(self, device: torch.device) -> None:
        """Allocate the mailbox on the attention TP group's Iris heap and the
        outputs, compile every served row count on every rank, then attach to
        the model's layers."""
        pairs = max(packed.scratch_pairs for packed in self.layers)
        reserve_iris_heap(
            "deepseek-v41-monokernel", iris_heap_bytes((pairs,), torch.int64)
        )
        create_iris_heap()
        group = pg_manager.get_process_group("nccl", self.mapping.attn.tp_group)
        context, iris_group = iris_symmetric_heap(group, self.rank, device)
        self.state = MonokernelState(context.zeros((pairs,), dtype=torch.int64))
        iris_group.finish_prepare()
        self.bases = iris_group.bases
        hidden = self.model.config.hidden_size
        rows = max(self.rows)
        saver = TorchMemorySaverAdapter.create(
            enable=device.type == "cuda"
            and global_server_args_dict["enable_memory_saver"],
            device=device.type,
        )

        def boundary():
            # The residual, the pre, post and comb mixes, the input or output.
            return (
                torch.zeros(rows, 4, hidden, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, 4, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
            )

        def codes():
            # The attention input's group-32 E4M3 codes and UE8M0 scales, and
            # the streams' mean (a DSpark input tap).
            return (
                torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(rows, hidden // 32, dtype=torch.uint8, device=device),
                torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
            )

        heads = self.model.layers[0].attn.n_local_heads
        with saver.named_region("runtime_states"):
            # A layer packed with the next boundary also holds that boundary's.
            self.outputs = [
                boundary() + (boundary() + codes() if i in self._joining else ())
                for i in range(len(self.layers))
            ]
            # The fronts run one layer at a time: one scratch and one set of
            # outputs (the query, its latent's codes and exponents) serve all.
            front_pairs = max(packed.front_pairs for packed in self.layers)
            # The join's partial sums, for the next front's mixes:
            # FP32 [rows, H / 32 seam tasks, 26].
            self.mix_part = torch.zeros(
                rows * (hidden // 32) * 26, dtype=torch.float32, device=device
            )
            self.front_scratch = torch.zeros(
                max(front_pairs, 1), dtype=torch.int64, device=device
            )
            self.front_outputs = (
                torch.zeros(rows, heads, 512, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, 1280, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(rows, 40, dtype=torch.uint8, device=device),
            )
            # A front's entry: the attention mixes (pre, post, comb), the
            # input and its codes and exponents.
            self.entry_outputs = (
                torch.zeros(rows, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, 4, 4, dtype=torch.float32, device=device),
                torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
                torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn, device=device),
                torch.zeros(rows, hidden // 32, dtype=torch.uint8, device=device),
            )
            # An index source's indexer query: the packed E2M1 codes, their
            # exponent words and the scaled head weights.
            self.index_outputs = (
                torch.zeros(rows, 32, 64, dtype=torch.uint8, device=device),
                torch.zeros(rows, 32, dtype=torch.int32, device=device),
                torch.zeros(rows, 32, dtype=torch.float32, device=device),
            )
            self._no_global = (
                torch.zeros(1, 64, 288, dtype=torch.uint8, device=device),
                torch.zeros(rows, 0, dtype=torch.int32, device=device),
                torch.zeros(rows, dtype=torch.int32, device=device),
            )
        # A launch waits on its peers and a cold compile can outlast the
        # poll bound: every rank compiles every binary, then the ranks meet.
        fronted = [self.layers[i] for i in sorted(self._fronted)]
        # The attention core's (window, global) widths: window-only layers
        # attend no global rows.
        widths = {
            (128, 0 if i in self._window_only else self.index_topk)
            for i in self._fronted
        }
        for r in self.rows:
            for join in (False, True) if self._joining else (False,):
                deepseek_v41_ffn_compile(
                    self.layers[0], r, device, self.rank, join, False, None, False
                )
                for core_widths in sorted(widths):
                    deepseek_v41_ffn_compile(
                        fronted[0],
                        r,
                        device,
                        self.rank,
                        join,
                        proj=True,
                        core_widths=core_widths,
                        engram_tail=False,
                    )
            # The launches before an Engram layer: their own core widths (the
            # Engram write serves up to engram_max_rows).
            for i in sorted(self._engram_joining):
                if r > self.layers[i].engram_max_rows:
                    continue
                deepseek_v41_ffn_compile(
                    self.layers[i],
                    r,
                    device,
                    self.rank,
                    True,
                    proj=True,
                    core_widths=(
                        128,
                        0 if i in self._window_only else self.index_topk,
                    ),
                    engram_tail=True,
                )
            config = self.model.config
            # One binary a (selection kind, compressor ratio, entry) the
            # layers use: the ratio is a constant of the binary.
            variants = {}
            for i in self._fronted:
                attn = self.model.layers[i].attn
                ratio = attn.compress_ratio if attn.compressor is not None else None
                key = (
                    self._indexed.get(i),
                    ratio,
                    i in self._entered,
                    i in self._front_mixes,
                )
                variants[key] = i
            for (kind, _, entered, mixes), i in variants.items():
                shapes = ()
                if kind is not None:
                    owner = i if kind != "reindex" else config.candidate_source_layer_id
                    shapes = (
                        4096,
                        config.candidate_topk_blocks,
                        config.candidate_topk_blocks,
                        config.compress_ratios[owner],
                        self.rows[0],
                    )
                deepseek_v41_front_compile(
                    self.layers[i], r, device, kind, shapes, entered, mixes
                )
        dist.barrier(
            group=pg_manager.get_process_group("gloo", self.mapping.attn.tp_group)
        )
        self.model.monokernel = self
        for layer in self.model.layers:
            layer.monokernel = self

    def start_step(self) -> None:
        self.launches = 0
        self.state.start_step()

    def finish_step(self) -> None:
        self.state.finish_step()

    def serves(
        self, ctx: ForwardContext, rows: int, image_mask: torch.Tensor | None
    ) -> bool:
        return (
            ctx.forward_mode.is_decode()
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
        join: bool,
        proj: bool,
        core: tuple | None,
    ) -> tuple[torch.Tensor, ...]:
        """Launch a layer's FFN half.

        Launch layer ``layer_id``'s FFN half (from the attention output,
        ``attn_part`` ``[rows, heads, 512]``, with ``proj``: a layer that
        :meth:`fronts`; from the rotated query with ``core``, the attention
        core's operands). Returns the residual after
        the attention post, the FFN pre, post and comb mixes, and the
        all-reduced MoE output; with ``join`` (a layer that :meth:`joins`)
        the MoE output is not written and the next layer's attention
        boundary follows: the residual after the FFN post, the attention
        pre, post and comb mixes, the attention input, its E4M3 codes
        and scales, and the streams' mean. A join of a layer that
        :meth:`engram_joins` also writes the next layer's Engram from
        :attr:`engram_inputs`, which the caller sets before the call.
        """
        rows = attn_part.shape[0]
        outputs = tuple(t[:rows] for t in self.outputs[layer_id])
        residual_out, pre_out, post_out, comb_out, out = outputs[:5]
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
            # The peer copies alternate launch by launch. A forward launches
            # every layer (an even count), so the alternation spans steps.
            parity=self.launches % 2,
            bases=self.bases,
            rank=self.rank,
            tail_outputs=(*outputs[5:], self.mix_part) if join else None,
            engram=(
                self.engram_inputs
                if join and self.engram_joins(layer_id, rows)
                else None
            ),
            proj=proj,
            core=core,
        )
        self.launches += 1
        self.state.launched = True
        return outputs if join else outputs[:5]

    def run_front(
        self,
        layer_id: int,
        codes: torch.Tensor | None,
        scales: torch.Tensor | None,
        positions: torch.Tensor,
        slots: torch.Tensor,
        swa: torch.Tensor,
        x: torch.Tensor | None,
        select: IndexSelection | None,
        compress: CompressorWrite | None,
        entry: tuple[torch.Tensor, torch.Tensor] | None,
        mixes: tuple[torch.Tensor, ...] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Launch a layer's attention front.

        Launch layer ``layer_id``'s attention front (a layer that
        :meth:`fronts`) from its input's E4M3 codes and scales, or with
        ``entry`` (a layer that :meth:`enters`; ``codes``, ``scales`` and
        ``x`` then None) from its residual streams and incoming pre mix: it
        writes the rows' SWA records into ``swa`` at ``slots``; an index
        source's front also projects the indexer's query from the BF16
        input ``x`` and fills its top-k ``select``, after a KV source's
        ``compress``; ``select``'s geometry must be built (the caller waits
        on :attr:`geometry_events`). Returns the rotated query ``[rows,
        heads, 512]`` and, with ``entry``, the attention mixes (pre, post,
        comb), the input and its codes and exponents. With ``mixes`` (the
        boundary's pre, post and comb outputs of a layer that
        :meth:`front_mixes`) it computes them first from the previous
        launch's join partials.
        """
        entered = None
        if entry is not None:
            rows = entry[0].shape[0]
            entered = tuple(t[:rows] for t in self.entry_outputs)
            x, codes, scales = entered[3:]
        if codes is None or scales is None:
            raise ValueError("a front without entry takes its input's codes")
        rows = codes.shape[0]
        # The q latent's codes and exponents feed no later stage (wqb and iqb
        # read them from the front's mailbox): they are the q norm's only
        # observable output, which the front's kernel test checks.
        q, qc, qs = (t[:rows] for t in self.front_outputs)
        index = None
        if layer_id in self._indexed:
            index = tuple(t[:rows] for t in self.index_outputs)
        deepseek_v41_front_decode(
            self.layers[layer_id],
            x8=codes,
            x8s=scales,
            positions=positions,
            slots=slots,
            swa=swa,
            q_out=q,
            qc_out=qc,
            qs_out=qs,
            scratch=self.front_scratch,
            step=self.state.step,
            layer_index=layer_id,
            x=x if index is not None else None,
            index_out=index,
            select=select,
            compress=compress,
            entry=None if entry is None else (*entry, *entered[:4]),
            mixes=(
                None
                if mixes is None
                else (
                    self.model.layers[layer_id].hc_attn_scale,
                    self.model.layers[layer_id].hc_attn_base,
                    *mixes,
                    self.mix_part,
                )
            ),
        )
        return q, entered
