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
48 token rows (32 at TP2) runs as one persistent launch a TP rank
(``tokenspeed_kernel.ops.model.deepseek_v41.monokernel``): the attention
front, the attention core, the output projections and the FFN half. A layer
the launch cannot front keeps the regular attention sublayer and hands an
FFN launch its unreduced ``wo_b`` output. A launch returns the regular layer
boundary (the residual after the attention post, the FFN mixes and the MoE
output as the next layer's pending post), so launched and regular layers
interleave. Whether a forward launches depends only on the forward, so every
rank decides the same.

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
    DraftContext,
    DraftWalk,
    FusedFfnLayer,
    IndexSelection,
    deepseek_v41_draft_context,
    deepseek_v41_draft_walk,
    deepseek_v41_ffn_compile,
    deepseek_v41_ffn_decode,
    deepseek_v41_layer_compile,
    deepseek_v41_layer_decode,
    deepseek_v41_peer_embed,
    deepseek_v41_woa_codes,
    prepare_deepseek_v41_draft_context,
    prepare_deepseek_v41_draft_walk,
    prepare_deepseek_v41_ffn,
    prepare_deepseek_v41_peer_embed,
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
        uncached_symmetric_zeros,
    )


def _woa(attn) -> torch.Tensor:
    # wo_a as the layer launch's groups: BF16 [groups, 1024, 4096].
    return attn.wo_a.weight.view(attn.n_local_groups, 1024, -1)


class DeepseekV41Monokernel:
    """The packed layer launches of one DeepSeek V4.1 target and the state
    they share.

    Args:
        model: The ``DeepseekV41Model``.
        mapping: The parallel mapping: attention TP and MoE TP must be one
            group, with MoE EP 1 and no attention DP.
        tokens_per_request: A decode step's tokens a request (the DSpark
            draft width plus one, or 1; a DSpark draft's block rows).
        draft_block: For a DSpark draft model, its block rows a request: its
            layers attend each row's 128-row history window and its
            request's block rows (the draft windows hold FP8 SWA records,
            the block rows sit on their null page), and its last layer
            leaves its boundary to the model. 0 for a target.
    """

    def __init__(
        self, model, mapping, tokens_per_request: int, draft_block: int = 0
    ) -> None:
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
        self.draft_block = draft_block
        # The attention core's window width: a draft row also attends its
        # request's block rows.
        self.window = 128 + draft_block
        self.rank = mapping.attn.tp_rank
        self.world = mapping.attn.tp_size
        # The top-k global rows a decode query attends (the attention core's).
        self.index_topk = int(model.config.index_topk)
        # Up to 8 requests' DSpark verify blocks. At TP2 the output
        # projection's woa runs one round of 128 tasks a 16-row tile: up to
        # 32 rows.
        max_rows = 32 if self.world == 2 else 48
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
        # The layers that run as one launch (packed with the attention front
        # and the output projections).
        self._fronted: set[int] = set()
        self._window_only: set[int] = set()
        self._entered: set[int] = set()
        self._front_mixes: set[int] = set()
        self._engram_joining: set[int] = set()
        self._folded: set[int] = set()
        # Whether a draft captures the confidence features (adaptive DSpark):
        # its last launch may then end without the join, so it does not run
        # token parallel.
        self._capture = False
        # The fronted layers' wo_a E4M3 codes and exponents.
        self._woa: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # The next layer's Engram hash ids and row mask of an engram-joining
        # launch: the model sets them before the layer runs (run reads them).
        self.engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None
        self.launches = 0
        # Whether this step's last launch moved the step counter on.
        self._advanced = False
        # Set by prepare().
        self.state: MonokernelState | None = None
        self.bases: torch.Tensor | None = None
        # The mailbox and peer bases of the launches that _small takes.
        self.small_mailbox: tuple[torch.Tensor, torch.Tensor] | None = None
        self.outputs: list[tuple[torch.Tensor, ...]] = []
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
        # layer waits on them before it builds its selection (run_layer's
        # select).
        self.geometry_events: list = []
        # A draft's fixed geometry (set by prepare): row r's int64 write
        # slot r (the window's null page), the int32 slots of its request's
        # block rows and its int32 read count.
        self.draft_geometry: tuple[torch.Tensor, ...] = ()
        # A draft's greedy block walk (draft_walk), its mailbox pairs past the
        # layers' and its launch counter.
        self.walk: DraftWalk | None = None
        self.walk_scratch: torch.Tensor | None = None
        self.walk_counter: torch.Tensor | None = None
        # A draft's context KV write (draft_context), the row counts it
        # serves, its own mailbox and its launch counter.
        self.context: DraftContext | None = None
        self.context_rows: frozenset[int] = frozenset()
        self.context_scratch: torch.Tensor | None = None
        self.context_counter: torch.Tensor | None = None
        # The embedding lookup from the owner's shard (embed), the shard
        # copied onto the symmetric heap by prepare, and the streams' first
        # pre mix (entry).
        self.embedding = None
        self.embedding_table = None
        self.entry_pre: torch.Tensor | None = None
        # The index sources' selection outputs (rows, lengths, slots) on the
        # symmetric heap, by layer: the ranks split a selection's requests
        # (IndexSelection.split).
        self.selections: dict[int, tuple[torch.Tensor, ...]] = {}
        self.small_selections: dict[int, tuple[torch.Tensor, ...]] = {}

    def pack(self) -> None:
        """Pack every layer from the loaded weights."""
        config = self.model.config
        self.layers = []
        layers = self.model.layers
        # Layers that run as one launch from the attention front: a BF16 wo_a
        # that its E4M3 codes hold exactly on every rank (the launch reads
        # the codes), and an indexer that reads the front's q latent codes.
        # The attention core reads a whole local KV cache (no KV
        # parallelism).
        eligible = [
            i
            for i, layer in enumerate(layers)
            if self.mapping.attn.kvp_size == 1
            and not layer.attn.wo_a_fp8
            and layer.attn.indexer_reads_fp8
        ]
        codes = [deepseek_v41_woa_codes(_woa(layers[i].attn)) for i in eligible]
        exact = self._on_every_rank([c is not None for c in codes])
        self._woa = {i: c for i, c, ok in zip(eligible, codes, exact) if ok}
        self._fronted = set(self._woa)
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
        # x the model's output; a draft's too, unless it captures the
        # confidence features).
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
        # front can start from the residual (:meth:`enters`).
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
        # Launches that compute their front's mixes and end with the next
        # boundary (no entry or Engram write) followed by one: they fold the
        # attention norm across the boundary (no xa; the next front applies
        # the rsqrt).
        foldable = {
            i
            for i in self._front_mixes
            if i in self._joining and i not in self._engram_joining
        }
        # A draft's last launch joins only without the confidence capture
        # (adaptive DSpark): then the launch before it does not fold.
        capture = self.draft_block and global_server_args_dict.get(
            "enable_dsv41_adaptive_dspark", False
        )
        self._capture = bool(capture)
        # A launch folds out when it ends with the next boundary (no Engram
        # write) and the next launch folds in (an entered front or one past
        # an Engram tail folds out too).
        self._folded = {
            i
            for i in self._joining
            if i not in self._engram_joining
            and i + 1 in foldable
            and not (capture and i + 2 == len(layers))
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
                    "woa": self._woa[i][0],
                    "woa_s": self._woa[i][1],
                    "wob": attn.wo_b.weight,
                    "wob_s": attn.wo_b.weight_scale_inv,
                }
            self.layers.append(
                prepare_deepseek_v41_ffn(max(self.rows), tensors, self.world)
            )
        if self.draft_block:
            projection = self.model.markov_projection
            self.walk = prepare_deepseek_v41_draft_walk(
                min(16, max(self.rows) // self.draft_block),
                int(projection.num_embeddings_per_partition),
                self.draft_block,
                self.world,
            )
            model = self.model
            # The context write's rows: the target's verify rows.
            width = global_server_args_dict["speculative_num_draft_tokens"] or 1
            rows = list(range(width, 49, width))
            if (
                rows
                and len(model.layers) == 3
                and model.main_proj.weight.dtype == torch.float8_e4m3fn
                and model.context_wkv.weight.dtype == torch.float8_e4m3fn
            ):
                self.context = prepare_deepseek_v41_draft_context(
                    rows[-1],
                    config.hidden_size,
                    len(model.target_layer_ids),
                    self.world,
                )
                self.context_rows = frozenset(rows)
        embed = self.model.embed_tokens
        if (
            embed.weight.dtype == torch.bfloat16
            and embed.shard_indices.num_added_elements == 0
            and embed.tp_size == self.world
        ):
            self.embedding = prepare_deepseek_v41_peer_embed(max(self.rows))
        if self.state is None:
            # Reserved before any heap exists: the first prepare (a target's
            # or its draft's) creates it. A repack keeps the mailbox.
            reserve_iris_heap(
                self._heap_owner(),
                iris_heap_bytes((self._scratch_pairs()[1],), torch.int64),
            )
            if self._split_selections():
                reserve_iris_heap(
                    self._heap_owner() + "-selection",
                    iris_heap_bytes(self._selection_shape(), torch.int32),
                )
            if self._token_parallel():
                reserve_iris_heap(
                    self._heap_owner() + "-boundary",
                    sum(
                        iris_heap_bytes(shape, dtype)
                        for shape, dtype in self._boundary_shapes()
                    ),
                )
            if self.embedding is not None:
                reserve_iris_heap(
                    self._heap_owner() + "-embedding",
                    iris_heap_bytes(
                        tuple(self.model.embed_tokens.weight.shape), torch.bfloat16
                    ),
                )

    def _on_every_rank(self, flags: list[bool]) -> list[bool]:
        # Each flag ANDed over the attention TP group: the ranks pack and
        # launch alike.
        if not flags or self.world == 1:
            return flags
        mask = torch.tensor(flags, dtype=torch.int32)
        dist.all_reduce(
            mask,
            op=dist.ReduceOp.MIN,
            group=pg_manager.get_process_group("gloo", self.mapping.attn.tp_group),
        )
        return [bool(flag) for flag in mask.tolist()]

    def refresh(self) -> None:
        # After a weight update: the copies the launches read, in place
        # (captured graphs hold them). Every rank checks its shards first,
        # then each layer encodes and copies alone (one temporary at a time).
        layers = sorted(self._woa)
        exact = self._on_every_rank(
            [
                deepseek_v41_woa_codes(_woa(self.model.layers[i].attn)) is not None
                for i in layers
            ]
        )
        if not all(exact):
            raise ValueError(
                "--decode-monokernel: the updated wo_a of layers "
                f"{[i for i, ok in zip(layers, exact) if not ok]} is not E4M3 "
                "codes of group-32 power-of-two scales, which their launches read"
            )
        for i in layers:
            codes, scales = deepseek_v41_woa_codes(_woa(self.model.layers[i].attn))
            self._woa[i][0].copy_(codes)
            self._woa[i][1].copy_(scales)
        self.refresh_embedding()

    def refresh_embedding(self) -> None:
        # The heap copy of the embedding shard, after the shard changed (a
        # DSpark draft shares its target's).
        if self.embedding_table is not None:
            self.embedding_table.copy_(self.model.embed_tokens.weight.data)

    def _scratch_pairs(self) -> tuple[int, int]:
        """The layers' mailbox pairs (rounded to a 256-byte line: the walk's
        offset) and the whole mailbox's (the walk's, then past a 256-byte line
        the context write's)."""
        layers = -(-max(packed.scratch_pairs for packed in self.layers) // 32) * 32
        walk = -(-(self.walk.scratch_pairs if self.walk else 0) // 32) * 32
        context = self.context.scratch_pairs if self.context else 0
        return layers, layers + walk + context

    def _split_selections(self) -> bool:
        """Whether the index sources split their selections over the ranks
        (heap outputs): a target's from TP2."""
        return bool(self._indexed) and self.world > 1

    def _small(self, rows: int) -> bool:
        """Whether a launch of ``rows`` rows uses :attr:`small_mailbox`: up
        to 8 rows and fewer requests than ranks, so it runs no token-parallel
        boundary (on the peers it addresses the mailbox and its selections
        alone)."""
        return rows <= 8 and rows // self.rows[0] < self.world

    def _mailbox(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The mailbox and peer bases of a launch of ``rows`` rows."""
        if self.small_mailbox is not None and self._small(rows):
            return self.small_mailbox
        return self.state.scratch, self.bases

    def _token_parallel(self) -> bool:
        """Whether launches of 12 rows or more may run token parallel (from
        TP2; a DSpark draft's too: its block rows' records reach every rank's
        null page through kvc): their boundaries then sit on the symmetric
        heap, where a launch's exit copies the peers' rows."""
        return self.world > 1 and max(self.rows) >= 12

    def _boundary_shapes(self) -> list[tuple[tuple[int, ...], torch.dtype]]:
        """The heap tensors of the joining layers' next boundaries (the
        residual, pre, post, comb, input, codes, scales and tap a layer) and
        the join's partials."""
        rows, hidden = max(self.rows), self.model.config.hidden_size
        one = [
            ((rows, 4, hidden), torch.bfloat16),
            ((rows, 4), torch.float32),
            ((rows, 4), torch.float32),
            ((rows, 4, 4), torch.float32),
            ((rows, hidden), torch.bfloat16),
            ((rows, hidden), torch.float8_e4m3fn),
            ((rows, hidden // 32), torch.uint8),
            ((rows, hidden), torch.bfloat16),
        ]
        joining = sum(1 for i in range(len(self.layers)) if i in self._joining)
        return one * joining + [((rows * (hidden // 32) * 26,), torch.float32)]

    def _token(self, layer_id: int, rows: int) -> bool:
        """Whether layer ``layer_id``'s launch of ``rows`` rows runs token
        parallel: a fronted launch that ends with the next boundary (no
        model-side Engram before the next layer), of rows a multiple of the
        ranks up to 24 a rank. An entered launch's front runs on every row
        (its entry), its FFN half on the rank's rows."""
        layers = len(self.layers)
        following = layer_id + 1
        # The last layer's join is the final norm (the LM head's input),
        # which a draft's confidence capture skips. A decode step's launches
        # join across the CED stages (the decoder view is every row), so they
        # run token parallel on both sides.
        last = following == layers
        return (
            self._token_parallel()
            and not (last and self._capture)
            and rows >= 12
            and rows % self.world == 0
            and rows // self.world <= 24
            and 0 <= layer_id < layers
            and layer_id in self._fronted
            and layer_id in self._joining
            and (
                last
                or self.model.layers[following].engram is None
                or self.engram_joins(layer_id, rows)
            )
        )

    def token_mode(self, layer_id: int, rows: int) -> tuple[bool, bool, int]:
        """Layer ``layer_id``'s launch of ``rows`` rows: whether it runs token
        parallel, takes its input from the last launch's owners (that launch
        ran token parallel), and ends with an exit: every row of its boundary
        (2: the next launch does not run token parallel), of its tap (1: the
        next layer's input is a DSpark tap) or of its input (3: the last
        layer's final norm output)."""
        if not self._token(layer_id, rows):
            return False, False, 0
        exit_ = 0
        if layer_id + 1 == len(self.layers):
            # The final norm's output alone (the LM head reads it).
            exit_ = 3
        elif not self._token(layer_id + 1, rows):
            exit_ = 2
        elif layer_id + 1 in getattr(self.model, "dspark_capture_layers", ()):
            exit_ = 1
        return True, self._token(layer_id - 1, rows), exit_

    def _selection_shape(self, rows: int | None = None) -> tuple[int, int]:
        """An index source's selection outputs a row: its rows, its length and
        its slots."""
        return len(self._indexed), (rows or max(self.rows)) * (2 * self.index_topk + 1)

    def _selection_views(
        self, buf: torch.Tensor, rows: int
    ) -> dict[int, tuple[torch.Tensor, ...]]:
        k = self.index_topk
        return {
            i: (
                b[: rows * k].view(rows, k),
                b[rows * k : rows * k + rows],
                b[rows * k + rows :].view(rows, k),
            )
            for i, b in zip(sorted(self._indexed), buf)
        }

    def selection_outputs(
        self, layer_id: int, rows: int
    ) -> tuple[torch.Tensor, ...] | None:
        """Index source ``layer_id``'s selection outputs on the symmetric heap
        for ``rows`` rows (its rows, lengths and slots), or None."""
        small = self.small_mailbox is not None and self._small(rows)
        out = (self.small_selections if small else self.selections).get(layer_id)
        return None if out is None else tuple(t[:rows] for t in out)

    def _heap_owner(self) -> str:
        return (
            "deepseek-v41-draft-monokernel"
            if self.draft_block
            else "deepseek-v41-monokernel"
        )

    def enters(self, layer_id: int, rows: int) -> bool:
        """Whether a layer's front starts from its residual streams.

        Whether layer ``layer_id``'s launch of ``rows`` rows starts its
        front from the residual streams (no launch computes its input). A
        launch that also writes the next Engram (:meth:`engram_joins`) runs
        that boundary's entry under the tail's stage names.
        """
        return layer_id in self._entered

    def fronts(self, layer_id: int) -> bool:
        """Whether a layer runs as one launch from its attention front.

        Whether layer ``layer_id`` runs as one launch from its attention
        front (it was packed with it and the output projections).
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
        the boundary the previous launch ended with (:meth:`run_layer`).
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
        layer_pairs, pairs = self._scratch_pairs()
        create_iris_heap()
        group = pg_manager.get_process_group("nccl", self.mapping.attn.tp_group)
        context, iris_group = iris_symmetric_heap(group, self.rank, device)
        scratch = context.zeros((pairs,), dtype=torch.int64)
        if self.embedding is not None:
            # A copy of the shard at one heap offset on every rank: a row's
            # owner shard is a heap-base delta away. The model keeps its own
            # weight. Before cache sizing and capture.
            weight = self.model.embed_tokens.weight
            self.embedding_table = context.zeros(
                tuple(weight.shape), dtype=torch.bfloat16
            )
            self.embedding_table.copy_(weight.data)
        if self._split_selections():
            buf = context.zeros(self._selection_shape(), dtype=torch.int32)
            self.selections = self._selection_views(buf, max(self.rows))
        self.walk_scratch = scratch[layer_pairs:]
        if self.context is not None:
            # On the heap past the walk's: the ranks put main_proj's columns
            # to each other.
            walk = -(-(self.walk.scratch_pairs if self.walk else 0) // 32) * 32
            self.context_scratch = scratch[layer_pairs + walk :]
        if any(self._small(rows) for rows in self.rows):
            # In uncached memory: a peer's stores and a poll skip the L2,
            # which shortens every hand-off of these latency-bound launches.
            small = max(rows for rows in self.rows if self._small(rows))
            shape = self._selection_shape(small) if self._split_selections() else (0, 0)
            words = -(-shape[0] * shape[1] // 2)
            buf, bases = uncached_symmetric_zeros(
                pairs + words, torch.int64, group, self.rank, device
            )
            self.small_mailbox = (buf[:pairs], bases)
            if words:
                selections = buf[pairs:].view(torch.int32)
                self.small_selections = self._selection_views(
                    selections[: shape[0] * shape[1]].view(shape), small
                )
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
            self.state = MonokernelState(scratch)
            self.walk_counter = torch.zeros(1, dtype=torch.int32, device=device)
            if self.context is not None:
                self.context_counter = torch.zeros(2, dtype=torch.int32, device=device)
            if self.embedding is not None:
                self.entry_pre = torch.zeros(
                    rows, self.model.config.hc_mult, dtype=torch.float32, device=device
                )
                self.entry_pre[:, 0] = 1
            # A layer packed with the next boundary also holds that boundary's.
            if self._token_parallel():
                # On the symmetric heap: a token-parallel launch's exit copies
                # the peers' rows of its boundary.
                heap = iter(
                    context.zeros(shape, dtype=dtype)
                    for shape, dtype in self._boundary_shapes()
                )
                self.outputs = [
                    boundary()
                    + (
                        tuple(next(heap) for _ in range(8))
                        if i in self._joining
                        else ()
                    )
                    for i in range(len(self.layers))
                ]
                self.mix_part = next(heap)
            else:
                self.outputs = [
                    boundary() + (boundary() + codes() if i in self._joining else ())
                    for i in range(len(self.layers))
                ]
                # The join's partial sums, for the next front's mixes:
                # FP32 [rows, H / 32 seam tasks, 26].
                self.mix_part = torch.zeros(
                    rows * (hidden // 32) * 26, dtype=torch.float32, device=device
                )
            # The launches run one layer at a time: one set of front outputs
            # (the query, its latent's codes and exponents) serves all.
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
            if self.draft_block:
                block = self.draft_block
                slot = torch.arange(rows, dtype=torch.int64, device=device)
                first = slot // block * block
                self.draft_geometry = (
                    slot,
                    (first[:, None] + torch.arange(block, device=device)).to(
                        torch.int32
                    ),
                    torch.full((rows,), self.window, dtype=torch.int32, device=device),
                )
        # A launch waits on its peers and a cold compile can outlast the
        # poll bound: every rank compiles every binary, then the ranks meet.
        config = self.model.config
        # The FFN launches of the layers not fronted (with and without the
        # next boundary).
        plain = [i for i in range(len(self.layers)) if i not in self._fronted]
        joining = [i for i in plain if i in self._joining]
        for r in self.rows:
            if plain:
                deepseek_v41_ffn_compile(
                    self.layers[plain[0]], r, device, self.rank, False, False
                )
            if joining:
                deepseek_v41_ffn_compile(
                    self.layers[joining[0]], r, device, self.rank, True, False
                )
            # One binary a variant the fronted layers launch with.
            variants = {}
            for i in sorted(self._fronted):
                attn = self.model.layers[i].attn
                kind = self._indexed.get(i)
                last = i == len(self.layers) - 1
                tails = [
                    i in self._joining
                    and not (
                        i in self._engram_joining and r > self.layers[i].engram_max_rows
                    )
                ]
                if last and self._capture:
                    # A confidence-capturing draft's last launch ends
                    # without its join.
                    tails.append(False)
                for tail in tails:
                    key = (
                        kind,
                        attn.compress_ratio if attn.compressor is not None else None,
                        # Only the first layer starts without a boundary.
                        i == 0 and self.enters(i, r),
                        # The previous launch ended with this layer's boundary.
                        i in self._front_mixes and i - 1 in self._joining,
                        tail,
                        (
                            self.window,
                            0 if i in self._window_only else self.index_topk,
                        ),
                        tail and i in self._engram_joining,
                        (i - 1 in self._folded, i in self._folded),
                        self.token_mode(i, r),
                        # The forward's last launch moves the step counter on.
                        last,
                    )
                    variants.setdefault(key, i)
            for key, i in variants.items():
                (
                    kind,
                    _,
                    entered,
                    mixes,
                    tail,
                    widths,
                    engram_tail,
                    fold,
                    token,
                    advance,
                ) = key
                shapes = ()
                if kind is not None:
                    owner = i if kind != "reindex" else config.candidate_source_layer_id
                    shapes = (
                        4096,
                        config.candidate_topk_blocks,
                        config.candidate_topk_blocks,
                        config.compress_ratios[owner],
                        self.rows[0],
                        bool(self.selections),
                    )
                deepseek_v41_layer_compile(
                    self.layers[i],
                    r,
                    device,
                    self.rank,
                    kind,
                    shapes,
                    entered,
                    mixes,
                    tail,
                    widths,
                    engram_tail,
                    fold,
                    token,
                    advance,
                )
        if self.walk is not None:
            # The drafter's token table: anchors in column 0, the block after.
            tokens = torch.zeros(
                self.walk.max_requests,
                self.draft_block + 1,
                dtype=torch.int32,
                device=device,
            )
            local = int(self.model.markov_projection.num_embeddings_per_partition)
            for n in range(1, self.walk.max_requests + 1):
                self._walk(
                    torch.empty(
                        n, self.draft_block, local, dtype=torch.float32, device=device
                    ),
                    tokens[:n, 0],
                    tokens[:n, 1:],
                    warmup=True,
                )
        if self.embedding is not None:
            out = torch.empty(1, self.model.config.hc_mult, hidden, device=device)
            for dtype in (torch.int32, torch.int64):
                self._embed(
                    torch.zeros(1, dtype=dtype, device=device),
                    out.bfloat16(),
                    warmup=True,
                )
        if self.context is not None:
            window = torch.zeros(1, 64, 528, dtype=torch.uint8, device=device)
            taps = len(self.model.target_layer_ids) * hidden
            for n in sorted(self.context_rows):
                self._context(
                    torch.zeros(n, taps, dtype=torch.bfloat16, device=device),
                    torch.zeros(n, dtype=torch.int64, device=device),
                    torch.full((n,), -1, dtype=torch.int64, device=device),
                    (window,) * 3,
                    warmup=True,
                )
        dist.barrier(
            group=pg_manager.get_process_group("gloo", self.mapping.attn.tp_group)
        )
        self.model.monokernel = self
        for layer in self.model.layers:
            layer.monokernel = self

    def draft_walk(
        self, logits: torch.Tensor, anchors: torch.Tensor, out: torch.Tensor
    ) -> bool:
        """Sample a DSpark block greedily in one launch on every rank.

        Args:
            logits: ``[requests, block, local_vocab]`` FP32 base logits of
                this rank's head shard.
            anchors: ``[requests]`` int32 tokens before the block.
            out: ``[requests, block]`` int32 destination, unit column stride.

        Returns:
            Whether the walk ran; False when it does not serve the batch (the
            caller samples it).
        """
        shard = self.model.markov_projection.shard_indices
        if (
            self.walk is None
            or not 0 < logits.shape[0] <= self.walk.max_requests
            or shard.num_added_elements != 0
        ):
            return False
        # The walk reads FP32 logits; the BF16 head GEMM emits BF16.
        self._walk(logits.float(), anchors, out)
        return True

    def draft_context(
        self,
        taps: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        windows: tuple[torch.Tensor, ...],
    ) -> bool:
        """Write the DSpark stages' context KV records of the captured rows
        in one launch.

        Args:
            taps: ``[rows, taps x hidden]`` BF16 captured states.
            positions: ``[rows]`` positions.
            slots: ``[rows]`` SWA slots.
            windows: Each stage's uint8 ``[pages, 64, 528]`` SWA-record view.

        Returns:
            Whether the launch ran; False when it does not serve the rows
            (the caller writes them).
        """
        if self.context is None or taps.shape[0] not in self.context_rows:
            return False
        self._context(taps, positions, slots, windows)
        return True

    def embed(self, ids: torch.Tensor, copies: int) -> torch.Tensor | None:
        """The embedding of ``ids`` as ``[rows, copies, hidden]`` (each row
        repeated), read from the owner ranks' shards in one launch; None when
        the lookup does not serve the rows (the caller embeds them)."""
        rows = ids.numel()
        if self.embedding is None or not 0 < rows <= max(self.rows):
            return None
        out = torch.empty(
            rows,
            copies,
            self.model.config.hidden_size,
            dtype=torch.bfloat16,
            device=ids.device,
        )
        self._embed(ids.reshape(-1), out)
        return out

    def entry(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        h = self.embed(ids, self.model.config.hc_mult)
        if h is None:
            return None
        return h, self.entry_pre[: ids.numel()]

    def _embed(self, ids, out, warmup: bool = False) -> None:
        deepseek_v41_peer_embed(
            self.embedding,
            ids,
            out,
            self.embedding_table,
            self.bases,
            self.rank,
            self.world,
            int(self.model.config.vocab_size),
            warmup,
        )

    def _context(self, taps, positions, slots, windows, warmup: bool = False):
        model = self.model
        cos_sins = []
        for layer in model.layers:
            layer.attn.rotary_emb._prepare_cache(taps.device)
            cos_sins.append(layer.attn.rotary_emb.cos_sin_cache)
        # This rank's rows of main_proj (its output columns).
        rows = model.main_proj.weight.shape[0] // self.world
        at = slice(self.rank * rows, (self.rank + 1) * rows)
        deepseek_v41_draft_context(
            self.context,
            taps,
            (model.main_proj.weight[at], model.main_proj.weight_scale_inv[at]),
            (model.main_norm.weight, model.main_norm.variance_epsilon),
            (model.context_wkv.weight, model.context_wkv.weight_scale_inv),
            positions,
            slots,
            tuple(layer.attn.kv_norm.weight for layer in model.layers),
            model.layers[0].attn.kv_norm.variance_epsilon,
            tuple(cos_sins),
            windows,
            self.context_scratch,
            self.context_counter,
            warmup,
            self.bases,
            self.rank,
            self.world,
        )

    def _walk(self, logits, anchors, out, warmup: bool = False) -> None:
        shard = self.model.markov_projection.shard_indices
        deepseek_v41_draft_walk(
            self.walk,
            logits,
            anchors,
            self.model.markov_head.embedding.weight,
            self.model.markov_head.projection.weight,
            shard.org_vocab_start_index,
            shard.num_org_elements,
            out,
            self.walk_scratch,
            self.walk_counter,
            self.bases,
            self.rank,
            self.world,
            warmup,
        )

    def start_step(self) -> None:
        self.launches = 0
        self._advanced = False
        self.state.start_step()

    def finish_step(self) -> None:
        if self._advanced:
            # The step's last launch moved the step counter on.
            self.state.launched = False
        self.state.finish_step()

    def serves(
        self, ctx: ForwardContext, rows: int, image_mask: torch.Tensor | None
    ) -> bool:
        return (
            ctx.forward_mode.is_decode()
            and ctx.query_shard is None
            and image_mask is None
            and rows in self.rows
            # A draft forward launches with the geometry its model built.
            and (
                not self.draft_block
                or getattr(ctx.attn_backend, "draft_core", None) is not None
            )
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
    ) -> tuple[torch.Tensor, ...]:
        """Launch a layer's FFN half.

        Launch layer ``layer_id``'s FFN half from the attention output
        partial ``attn_part``. Returns the residual after the attention post, the FFN pre, post and comb mixes, and the
        all-reduced MoE output; with ``join`` (a layer that :meth:`joins`)
        the MoE output is not written and the next layer's attention
        boundary follows: the residual after the FFN post, the attention
        pre, post and comb mixes, the attention input, its E4M3 codes
        and scales, and the streams' mean. A join of a layer that
        :meth:`engram_joins` also writes the next layer's Engram from
        :attr:`engram_inputs`, which the caller sets before the call.
        """
        rows = attn_part.shape[0]
        scratch, bases = self._mailbox(rows)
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
            scratch=scratch,
            step=self.state.step,
            layer_index=layer_id,
            # The peer copies alternate launch by launch. A forward launches
            # every layer (an even count), so the alternation spans steps.
            parity=self.launches % 2,
            bases=bases,
            rank=self.rank,
            tail_outputs=(*outputs[5:], self.mix_part) if join else None,
            engram=(
                self.engram_inputs
                if join and self.engram_joins(layer_id, rows)
                else None
            ),
            proj=False,
            core=None,
        )
        self.launches += 1
        self.state.launched = True
        return outputs if join else outputs[:5]

    def run_layer(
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
        residual: torch.Tensor,
        attn_mixes: tuple[torch.Tensor, ...] | None,
        join: bool,
        core: tuple,
    ) -> tuple[torch.Tensor, ...]:
        """Launch a layer (a layer that :meth:`fronts`) as one launch.

        The attention front from its input's E4M3 codes and scales, or with
        ``entry`` (a layer that :meth:`enters`; ``codes``, ``scales`` and
        ``x`` then None) from its residual streams and incoming pre mix: it
        writes the rows' SWA records into ``swa`` at ``slots``; an index
        source's front also projects the indexer's query from the BF16
        input ``x`` and fills its top-k ``select``, after a KV source's
        ``compress``; ``select``'s geometry must be built (the caller waits
        on :attr:`geometry_events`). With ``mixes`` (the boundary's pre,
        post and comb outputs of a layer that :meth:`front_mixes`) it
        computes them first from the previous launch's join partials. Then
        the attention core from the rotated query and ``core`` (its other
        operands), the output projections and the FFN half from
        ``residual`` and ``attn_mixes`` (pre, post, comb; None with
        ``entry``: the front's). Returns :meth:`run`'s outputs.
        """
        rows = positions.shape[0]
        scratch, bases = self._mailbox(rows)
        token = self.token_mode(layer_id, rows)
        if token[0] and not join:
            raise RuntimeError(
                f"layer {layer_id}'s token-parallel launch must end with the next "
                "boundary"
            )
        if entry is not None:
            entered = tuple(t[:rows] for t in self.entry_outputs)
            x, codes, scales = entered[3:]
            attn_mixes = entered[:3]
            entry = (*entry, *entered[:4])
        if codes is None or scales is None:
            raise ValueError("a front without entry takes its input's codes")
        pre, post, comb = attn_mixes
        # The q latent's codes and exponents feed no later stage (wqb and iqb
        # read them from the mailbox): they are the q norm's only observable
        # output, which the front's kernel test checks.
        q, qc, qs = (t[:rows] for t in self.front_outputs)
        index = None
        if layer_id in self._indexed:
            index = tuple(t[:rows] for t in self.index_outputs)
        outputs = tuple(t[:rows] for t in self.outputs[layer_id])
        residual_out, pre_out, post_out, comb_out, out = outputs[:5]
        advanced = deepseek_v41_layer_decode(
            self.layers[layer_id],
            x8=codes,
            x8s=scales,
            positions=positions,
            slots=slots,
            swa=swa,
            q_out=q,
            qc_out=qc,
            qs_out=qs,
            x=x if index is not None else None,
            index_out=index,
            select=select,
            compress=compress,
            entry=entry,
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
            residual=residual,
            post=post,
            comb=comb,
            pre=pre,
            residual_out=residual_out,
            pre_out=pre_out,
            post_out=post_out,
            comb_out=comb_out,
            out=out,
            core=(q, *core),
            scratch=scratch,
            step=self.state.step,
            layer_index=layer_id,
            # As run's: one launch a layer.
            parity=self.launches % 2,
            bases=bases,
            rank=self.rank,
            tail_outputs=(*outputs[5:], self.mix_part) if join else None,
            engram=(
                self.engram_inputs
                if join and layer_id in self._engram_joining
                else None
            ),
            fold=(layer_id - 1 in self._folded, layer_id in self._folded),
            swa_null_page=not self.draft_block,
            token=token,
            advance=layer_id == len(self.layers) - 1,
        )
        self.launches += 1
        self.state.launched = True
        self._advanced = self._advanced or bool(advanced)
        return outputs if join else outputs[:5]
