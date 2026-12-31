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

"""Text serving for GLM-5.4's weight-shared decoder region."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cache, partial

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_prefill,
    dsa_topk_tie_order_features,
)
from tokenspeed_kernel.ops.attention.prologue import RopeStyle, Rotary
from tokenspeed_kernel.ops.communication import prepare_iris_prefill_all_reduce
from tokenspeed_kernel.ops.embedding import apply_rope
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.metadata import causal_window_slots
from tokenspeed_kernel.ops.residual import gated_blend_rmsnorm
from tokenspeed_kernel.ops.transform import hadamard_transform
from tokenspeed_kernel.ops.tuning import extra_warmup_forward_rows
from torch import nn

from tokenspeed.runtime.configs.glm_loop_config import GlmLoopConfig
from tokenspeed.runtime.configs.utils import get_rope_parameters
from tokenspeed.runtime.distributed.comm_backend import get_global_backend
from tokenspeed.runtime.distributed.comm_manager import (
    IRIS_PREFILL_TWO_SHOT_MIN_ROWS,
    CommManager,
)
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.deferred_moe_combine import DeferredMoECombine
from tokenspeed.runtime.layers.dense.fp8 import (
    apply_on_rows,
    prepare_fp8_linear_weight_scales,
)
from tokenspeed.runtime.layers.layernorm import FusedRMSNorm, RMSNorm
from tokenspeed.runtime.layers.moe.utils import get_moe_backend, mega_moe_capacity
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.layers.quantization.utils import block_dequant
from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding, get_rope
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.deepseek_v3 import DeepseekV3MoE
from tokenspeed.runtime.models.glm5 import (
    GlmDsaDecodeTopK,
    GlmDsaIndexer,
    GlmDsaPrefillTopK,
    GlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaForCausalLM,
    GlmMoeDsaModel,
)
from tokenspeed.runtime.models.glm53_flash import Glm53FlashVision
from tokenspeed.runtime.models.glm_moe_dsa_nextn import (
    GlmMoeDsaForCausalLMNextN,
    GlmMoeDsaModelNextN,
)
from tokenspeed.runtime.multimodal.embedder import EncoderSpec, VisionEmbedder
from tokenspeed.runtime.multimodal.inputs import Modality
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.hf_transformers_utils import get_hf_text_config
from tokenspeed.runtime.utils.torch_memory_saver_adapter import initialize_communication

# The kernels also take four ranks, but the staged two-shot is tested only on
# the eight ranks that serve this model.
_PREFILL_TWO_SHOT_RANKS = 8


def _prepare_prefill_all_reduce(
    managers: list[CommManager], weight: torch.Tensor, max_num_tokens: int
) -> bool:
    args = global_server_args_dict
    max_rows = min(max_num_tokens, args["chunked_prefill_size"] or 0)
    mapping = managers[0].mapping
    group = mapping.attn.tp_group
    if (
        not args["enable_allreduce_fusion"]
        or args["disaggregation_mode"] == "decode"
        or args["comm_fusion_max_num_tokens"] <= 0
        or max_rows < IRIS_PREFILL_TWO_SHOT_MIN_ROWS
        or len(group) != _PREFILL_TWO_SHOT_RANKS
        or mapping.nnodes != 1
        or mapping.has_pp
        or mapping.attn.has_dp
        or mapping.attn.has_qcp
        or mapping.moe.has_ep
        or group != mapping.dense.tp_group
        or group != mapping.moe.tp_ep_group
        or weight.dtype != torch.bfloat16
        or not get_global_backend().can_prepare_all_reduce_buffers(group, weight.dtype)
    ):
        return False

    process_group = pg_manager.get_device_process_group(group)
    reduce = prepare_iris_prefill_all_reduce(
        process_group, weight.numel(), max_rows, args["comm_fusion_max_num_tokens"]
    )
    if reduce is None:
        return False
    for manager in managers:
        manager.prefill_all_reduce = reduce
        manager.prefill_all_reduce_max_rows = max_rows
    return True


def _loop_window(
    ctx: ForwardContext,
    num_tokens: int,
    prefill: GlmDsaPrefillTopK | None,
    repeat_layer: PagedAttention,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The slots of each query row's window in the repeat layer's cache, and
    their counts. A window counts logical tokens, never MRoPE coordinates."""
    group = ctx.attn_backend.group_view(repeat_layer.group_id, ctx.bs)
    # The sparse MLA kernel's smallest registered width is 512.
    slots = partial(
        causal_window_slots,
        page_size=group.kernel_page_size,
        window=window,
        width=max(window, 512),
    )
    num_prefill = 0 if prefill is None else prefill.topk_slots.shape[0]
    banks = []
    if prefill is not None:
        banks.append(
            slots(
                group.page_table,
                prefill.kv_seq_lens,
                k=1,
                row_requests=prefill.row_requests,
            )
        )
    num_decode = num_tokens - num_prefill
    if num_decode:
        decode = slice(ctx.num_extends, ctx.bs)
        lengths = ctx.attn_backend.forward_decode_metadata.seq_lens_k[decode]
        banks.append(
            slots(
                group.page_table[decode],
                lengths,
                k=num_decode // lengths.numel(),
                row_requests=None,
            )
        )
    if len(banks) == 1:
        return banks[0]
    return torch.cat([bank[0] for bank in banks]), torch.cat(
        [bank[1] for bank in banks]
    )


class GlmLoopRotaryEmbedding(nn.Module):
    """Gather GLM's interleaved T/H/W frequencies into ordinary RoPE rows."""

    def __init__(self, rope: RotaryEmbedding, sections: tuple[int, ...]) -> None:
        super().__init__()
        self.rope = rope
        remaining = list(sections)
        axes = []
        for pair in range(sum(sections)):
            axis = pair % 3
            while remaining[axis] == 0:
                axis = (axis + 1) % 3
            remaining[axis] -= 1
            axes.append(axis)
        device = rope.cos_sin_cache.device
        self.register_buffer(
            "_axis_rows", torch.tensor(axes * 2, device=device), persistent=False
        )
        self.register_buffer(
            "_columns", torch.arange(rope.rotary_dim, device=device), persistent=False
        )

    def gather(self, positions: torch.Tensor) -> torch.Tensor:
        """The cos/sin row of each ``[3, rows]`` T/H/W position."""
        return self.rope.cos_sin_cache[
            positions.T[:, self._axis_rows], self._columns
        ].contiguous()

    def as_rotary(self, positions: "torch.Tensor | GlmLoopRopeRows") -> Rotary:
        if isinstance(positions, GlmLoopRopeRows):
            table, rows = positions.table_of(self), positions.rows
        elif positions.ndim == 1:
            return self.rope.as_rotary(positions)
        else:
            table = self.gather(positions)
            rows = torch.arange(table.shape[0], device=positions.device)
        style = RopeStyle.NEOX if self.rope.is_neox_style else RopeStyle.GPTJ
        return Rotary(table, rows, style, None)

    def forward(self, positions, query, key):
        rotary = self.as_rotary(positions)
        return apply_rope(
            positions=rotary.positions,
            q=query,
            k=key,
            head_size=self.rope.head_size,
            cos_sin_cache=rotary.cos_sin_cache,
            is_neox=self.rope.is_neox_style,
        )


@dataclass(frozen=True)
class GlmLoopRopeRows:
    """What the layers of one forward take as ``positions``: the RoPE tables
    gathered once from the forward's T/H/W positions, and the table row of
    each token. Slicing the tokens launches nothing: it slices the tables, and
    ``rows`` counts from 0 again. A slice of ``rows`` that starts elsewhere has
    another alignment, for which the kernels compile again.

    A frozen dataclass: the breakable graph rebinds its tensors. Its breaks index
    with ``rows``, so a capture must run its segments
    (``run_segments_while_capturing``).
    """

    rows: torch.Tensor
    rope: GlmLoopRotaryEmbedding
    table: torch.Tensor
    index_rope: GlmLoopRotaryEmbedding
    index_table: torch.Tensor

    @classmethod
    def gather(
        cls,
        positions: torch.Tensor,
        rope: GlmLoopRotaryEmbedding,
        index_rope: GlmLoopRotaryEmbedding,
    ) -> "GlmLoopRopeRows":
        table = rope.gather(positions)
        return cls(
            rows=torch.arange(positions.shape[-1], device=positions.device),
            rope=rope,
            table=table,
            index_rope=index_rope,
            index_table=table if index_rope is rope else index_rope.gather(positions),
        )

    def __getitem__(self, tokens: tuple) -> "GlmLoopRopeRows":
        """The rows of ``tokens``, ``[..., start:stop]`` as for the positions."""
        if (
            not isinstance(tokens, tuple)
            or len(tokens) != 2
            or tokens[0] is not Ellipsis
            or not isinstance(tokens[1], slice)
            or tokens[1].step is not None
        ):
            raise TypeError(f"index the rows as [..., start:stop], not with {tokens}")
        _, tokens = tokens
        table = self.table[tokens]
        return replace(
            self,
            rows=self.rows[: table.shape[0]],
            table=table,
            index_table=self.index_table[tokens],
        )

    def table_of(self, rope: GlmLoopRotaryEmbedding) -> torch.Tensor:
        if rope is self.rope:
            return self.table
        if rope is self.index_rope:
            return self.index_table
        raise ValueError("the forward gathered no table for this rotary embedding")


@cache
def _glm_loop_rotary(
    rope: RotaryEmbedding, sections: tuple[int, ...]
) -> GlmLoopRotaryEmbedding:
    return GlmLoopRotaryEmbedding(rope, sections)


def _resolve_glm_loop_rotary_emb(config, **kwargs) -> GlmLoopRotaryEmbedding:
    sections = tuple(get_rope_parameters(config)["mrope_section"])
    return _glm_loop_rotary(get_rope(**kwargs), sections)


class GlmLoopIndexer(GlmDsaIndexer):
    resolve_rotary_emb = staticmethod(_resolve_glm_loop_rotary_emb)

    def forward(self, hidden_states, q_lora, positions, q_lora_fp8=None):
        index = super().forward(hidden_states, q_lora, positions, q_lora_fp8)
        scale = self.index_head_dim**-0.5
        return replace(
            index,
            query=hadamard_transform(index.query, scale=scale),
            key=hadamard_transform(index.key, scale=scale),
            weights=self.head_weights(hidden_states),
        )

    def head_weights(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return mm(hidden_states, self.weights_proj.weight, out_dtype=torch.float32)

    def merge_wk_weights_proj(self) -> None:
        """Fill the merged projection if the loader skipped ``load_weights``."""
        if self._wk_weights_proj_loaded:
            return
        wk = self.wk.weight
        if wk.dtype == torch.float8_e4m3fn:
            block = self.wk.quant_method.quant_config.weight_block_size
            wk = block_dequant(wk, self.wk.weight_scale_inv, block)
        merged = torch.cat((wk.to(torch.bfloat16), self.weights_proj.weight))
        self.wk_weights_proj.weight.data.copy_(merged)
        self.set_wk_weights_proj_loaded()


class GlmLoopAttention(GlmMoeDsaAttention):
    indexer_cls = GlmLoopIndexer
    index_weights_dtype = torch.float32
    resolve_rotary_emb = staticmethod(_resolve_glm_loop_rotary_emb)

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Loop's indexer applies Hadamard after RoPE, before writing the key.
        self.index_k_write_rotates = False
        self.index_query_fp8 = False
        self.indexer_topk_features = dsa_topk_tie_order_features()
        config = kwargs["config"]
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.fused_qk_layernorm = FusedRMSNorm(self.q_a_layernorm, self.kv_a_layernorm)
        offset = self.attn_mqa.layer_id - config.loop_prelude_layers
        self.loop_attn = nn.ModuleList()
        if not self.is_nextn and 0 <= offset < config.loop_layers:
            self.loop_attn.extend(
                PagedAttention(
                    self.attn_mqa.tp_q_head_num,
                    self.attn_mqa.head_dim,
                    self.attn_mqa.scaling,
                    self.attn_mqa.tp_k_head_num,
                    config.num_hidden_layers + repeat * config.loop_layers + offset,
                    v_head_dim=self.attn_mqa.v_head_dim,
                    sliding_window_size=config.loop_swa_window - 1,
                    rotary_emb=self.attn_mqa.rotary_emb,
                    qk_norm=None,
                )
                for repeat in range(config.loop_cycles - 1)
            )

    def layer_positions(
        self, positions: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor | GlmLoopRopeRows:
        """What every layer visit of a forward over ``positions`` takes."""
        if positions.ndim == 1:
            return positions
        return GlmLoopRopeRows.gather(
            positions, self.attn_mqa.rotary_emb, self.indexer.rotary_emb
        )

    def repeat_query(
        self,
        positions,
        hidden_states,
        ctx,
        comm_manager,
        layer: PagedAttention,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        """Write a repeat visit's latent rows to ``slots`` of ``layer``'s cache
        and return its absorbed, rotated query."""
        q_norm, latent, q_norm_fp8 = self.project_dsa_input(
            hidden_states, ctx, comm_manager
        )
        query, rope = self.absorb_query(
            apply_on_rows(self.q_b_proj, q_norm, q_norm_fp8), None
        )
        return layer.latent_prologue(
            query,
            rope,
            latent,
            positions,
            ctx,
            slots=slots,
            expanded=None,
            key_rows=None,
        ).query

    def forward_repeat(
        self,
        positions,
        hidden_states,
        ctx,
        comm_manager,
        repeat: int,
        prefill: GlmDsaPrefillTopK | None,
        decode: GlmDsaDecodeTopK | None,
        window: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        layer = self.loop_attn[repeat]
        backend = ctx.attn_backend
        num_prefill = 0 if prefill is None else prefill.topk_slots.shape[0]
        has_decode = num_prefill < hidden_states.shape[0]
        writes = []
        if num_prefill:
            writes.append(backend.write_locations(layer, ForwardMode.EXTEND))
        if has_decode:
            writes.append(backend.write_locations(layer, ForwardMode.DECODE))
        slots = writes[0] if len(writes) == 1 else torch.cat(writes)
        query = self.repeat_query(
            positions, hidden_states, ctx, comm_manager, layer, slots
        )

        slot_order = global_server_args_dict["dsa_slot_order"]
        window_page_size = backend.group_view(layer.group_id, ctx.bs).kernel_page_size
        outputs = []
        if num_prefill:
            sharded = backend.forward_row_shard_prefill_pair(
                q=query[:num_prefill],
                token_to_kv_pool=ctx.token_to_kv_pool,
                history=(
                    self.attn_mqa.layer_id,
                    prefill.topk_slots,
                    prefill.topk_lens,
                    backend.group_view(self.attn_mqa.group_id, ctx.bs).kernel_page_size,
                ),
                window=(
                    layer.layer_id,
                    window[0][:num_prefill],
                    window[1][:num_prefill],
                    window_page_size,
                ),
                softmax_scale=layer.scaling,
                slot_order=slot_order,
            )
            if sharded is not None:
                outputs.append(sharded)

        # Rows the pair above has not attended.
        start = num_prefill if outputs else 0
        if start < query.shape[0]:
            current, current_lse = dsa_prefill(
                q=query[start:],
                kv_cache=ctx.token_to_kv_pool.get_key_buffer(layer.layer_id),
                sparse_kv_cache=None,
                topk_slots=window[0][start:],
                topk_lens=window[1][start:],
                max_seqlen_k=window[0].shape[-1],
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                softmax_scale=layer.scaling,
                page_size=window_page_size,
                return_lse=True,
                slot_order=slot_order,
            )
        if start < num_prefill:
            outputs.append(
                backend.forward_sparse_prefill(
                    q=query[:num_prefill],
                    layer=self.attn_mqa,
                    token_to_kv_pool=ctx.token_to_kv_pool,
                    kv_seq_lens=prefill.kv_seq_lens,
                    topk_slots=prefill.topk_slots,
                    topk_lens=prefill.topk_lens,
                    max_seq_len=prefill.max_seq_len,
                    local_partial=(current[:num_prefill], current_lse[:num_prefill]),
                )
            )
        if has_decode:
            owned = decode.owned_placement is not None
            topk_indices, topk_lens = self._slice_decode_topk(
                decode,
                num_prefill,
                query.shape[0],
                owned_placement=(
                    backend.cache_placement(self.attn_mqa) if owned else None
                ),
            )
            first = num_prefill - start
            outputs.append(
                backend.forward_sparse_decode(
                    q=query[num_prefill:],
                    layer=self.attn_mqa,
                    token_to_kv_pool=ctx.token_to_kv_pool,
                    bs=ctx.bs - ctx.num_extends,
                    topk_indices=topk_indices,
                    topk_lens=topk_lens,
                    topk_owned=owned,
                    local_partial=(current[first:], current_lse[first:]),
                )
            )
        parts = [
            part.view(-1, self.num_local_heads, self.kv_lora_rank) for part in outputs
        ]
        merged = parts[0] if len(parts) == 1 else torch.cat(parts)
        output = merged.new_empty(
            (query.shape[0], self.num_local_heads * self.v_head_dim)
        )
        self.project_latent_values(merged, output, None)
        return self.o_proj(output)[0]


class GlmLoopDecoderLayer(GlmMoeDsaDecoderLayer):
    @property
    def attention_cls(self) -> type[nn.Module]:
        return GlmLoopAttention

    def resolve_mlp(self, prefix: str) -> nn.Module:
        if not self.is_moe_layer:
            return super().resolve_mlp(prefix)
        mapping = self.mapping
        float32_logits = getattr(self.config, "moe_router_dtype", None) == "float32"
        if not get_moe_backend().is_mega_moe():
            mlp = DeepseekV3MoE(
                self.config,
                mapping,
                self.quant_config,
                layer_index=self.layer_id,
                prefix=add_prefix("mlp", prefix),
                alt_stream=self.alt_stream,
                float32_router_logits=float32_logits,
            )
        else:
            if not isinstance(self.quant_config, Mxfp8Config):
                raise ValueError("GLM-5.4 MegaMoE requires MXFP8 expert weights")
            if (
                mapping.attn.has_tp
                or mapping.dense.has_tp
                or mapping.moe.has_tp
                or not mapping.attn.has_dp
                or mapping.attn.dp_size != mapping.moe.ep_size
            ):
                raise ValueError("GLM-5.4 MegaMoE requires DP=EP>1 and TP1")
            mlp = DeepseekV3MoE(
                self.config,
                mapping,
                self.quant_config,
                layer_index=self.layer_id,
                prefix=add_prefix("mlp", prefix),
                alt_stream=self.alt_stream,
                float32_router_logits=float32_logits,
                mega_moe_capacity=mega_moe_capacity(mapping.attn.dp_size),
            )
        if float32_logits:
            # The fused router/top-k rounds the logits to the gate weight dtype.
            mlp.router_topk_fused = False
        return mlp

    def forward_mlp(
        self,
        hidden_states,
        residual,
        ctx,
        num_global_tokens,
        max_num_tokens_per_gpu,
        input_fp8=None,
    ) -> torch.Tensor:
        if self.is_moe_layer and self.mlp.use_mega_moe:
            # MegaMoE takes this rank's rows and returns complete results.
            return self.mlp(hidden_states, num_global_tokens, max_num_tokens_per_gpu)
        return super().forward_mlp(
            hidden_states,
            residual,
            ctx,
            num_global_tokens,
            max_num_tokens_per_gpu,
            input_fp8,
        )

    def forward_normed(self, positions, hidden_states, ctx, residual):
        """``forward`` for rows that the loop boundary already normalized."""
        comm = self.comm_manager
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            ctx=ctx,
            comm_manager=comm,
        )
        return self.norm_and_mlp(hidden_states, residual, ctx)

    def forward_repeat(
        self,
        positions,
        hidden_states,
        ctx,
        residual,
        repeat,
        selection,
        window,
        *,
        normed: bool,
    ):
        """Run repeat visit ``repeat``. ``normed``: the loop boundary already
        normalized the rows."""
        comm = self.comm_manager
        if ctx.forward_mode.is_idle():
            hidden_states = self.forward_mlp(
                hidden_states, residual, ctx, *comm.get_num_tokens(ctx)
            )
            return hidden_states, residual
        if not normed:
            hidden_states, residual = comm.input_reduce_norm(
                hidden_states, residual, ctx=ctx
            )
        hidden_states = self.self_attn.forward_repeat(
            positions, hidden_states, ctx, comm, repeat, *selection, window
        )
        return self.norm_and_mlp(hidden_states, residual, ctx)


class GlmLoopModel(GlmMoeDsaModel):
    layer_cls = GlmLoopDecoderLayer

    def __init__(self, config, mapping, quant_config=None, prefix="") -> None:
        if mapping.has_pp:
            raise ValueError("GLM-5.4 does not support pipeline parallelism")
        if config.decode_monokernel:
            if mapping.attn.has_kvp:
                # The fused launches read the whole history on each rank.
                raise ValueError(
                    "GLM-5.4 --decode-monokernel requires --kv-parallel-size 1"
                )
            from tokenspeed.runtime.models.glm_loop_monokernel import (
                GlmLoopMonokernelDecoderLayer,
            )

            self.monokernel_layer_cls = GlmLoopMonokernelDecoderLayer
        widths = {mapping.dense.tp_size, mapping.moe.tp_ep_size}
        if mapping.has_attn_tp and widths != {mapping.attn.tp_size}:
            # Other widths scatter a layer's rows; the loop blends whole ones.
            raise ValueError(
                "GLM-5.4 requires dense TP and MoE TP x EP to equal attention TP "
                f"{mapping.attn.tp_size}; got {mapping.dense.tp_size} and "
                f"{mapping.moe.tp_ep_size}"
            )
        super().__init__(config, mapping, quant_config, prefix)
        self.core_start = config.loop_prelude_layers
        self.core_end = self.core_start + config.loop_layers
        if not 0 < self.core_start < self.core_end < len(self.layers):
            raise ValueError("a GLM Loop core needs a layer before and after it")
        self.window = config.loop_swa_window
        self.loop_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1) for _ in range(config.loop_cycles)
        )

    def forward(self, input_ids, positions, ctx, input_embeds=None):
        hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        residual = None
        idle = ctx.forward_mode.is_idle()
        # Layer 0 answers for all: ``get_rope`` and ``_glm_loop_rotary`` give
        # layers of one config the same rotary embeddings.
        layer_positions = self.layers[0].self_attn.layer_positions(positions, ctx)
        for layer_id in range(self.core_start):
            hidden, residual = self.layers[layer_id](
                layer_positions, hidden, ctx, residual
            )

        selection = []
        entry = None
        topk = ctx.attn_backend.sparse_topk
        window = None
        logits = None
        for cycle, gate in enumerate(self.loop_gates):
            if not idle:
                hidden, residual, entry = self._cross_loop_boundary(
                    self.core_end - 1 if cycle else self.core_start - 1,
                    self.core_start,
                    hidden,
                    residual,
                    ctx,
                    entry,
                    logits,
                )
                logits = gate(F.rms_norm(entry, (entry.shape[-1],)))
                if cycle == 1:
                    repeat_layer = self.layers[self.core_start].self_attn.loop_attn[0]
                    window = _loop_window(
                        ctx,
                        positions.shape[-1],
                        topk.prefill,
                        repeat_layer,
                        self.window,
                    )
            for layer_id in range(self.core_start, self.core_end):
                layer = self.layers[layer_id]
                normed = not idle and layer_id == self.core_start
                if cycle == 0:
                    visit = layer.forward_normed if normed else layer
                    hidden, residual = visit(layer_positions, hidden, ctx, residual)
                    selection.append((topk.prefill, topk.decode))
                else:
                    hidden, residual = layer.forward_repeat(
                        layer_positions,
                        hidden,
                        ctx,
                        residual,
                        cycle - 1,
                        selection[layer_id - self.core_start],
                        window,
                        normed=normed,
                    )

        coda = self.layers[self.core_end]
        if idle:
            hidden, residual = coda(layer_positions, hidden, ctx, residual)
        else:
            hidden, residual, _ = self._cross_loop_boundary(
                self.core_end - 1, self.core_end, hidden, residual, ctx, entry, logits
            )
            hidden, residual = coda.forward_normed(
                layer_positions, hidden, ctx, residual
            )
        for layer_id in range(self.core_end + 1, len(self.layers)):
            hidden, residual = self.layers[layer_id](
                layer_positions, hidden, ctx, residual
            )
        hidden, _ = self.layers[-1].comm_manager.final_norm(
            hidden, residual, ctx, self.norm
        )
        return hidden, None

    def _cross_loop_boundary(
        self, producer, consumer, hidden, residual, ctx, entry, logits
    ):
        """Complete layer ``producer``'s output and blend it with the pass's
        ``entry``, if any. Return layer ``consumer``'s normalized input, its
        residual, and the rows as the next pass's entry."""
        hidden, residual = self.layers[producer].comm_manager.reduce_output(
            hidden, residual, ctx
        )
        norm = self.layers[consumer].input_layernorm
        return gated_blend_rmsnorm(
            hidden,
            residual,
            norm.weight,
            norm.variance_epsilon,
            entry=entry,
            logits=logits,
        )


def _warmup_mega_moe(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, DeepseekV3MoE):
            module.warmup()


class GlmLoopForConditionalGeneration(GlmMoeDsaForCausalLM):
    model_cls = GlmLoopModel
    # The loop forward collects no taps for EAGLE3 or DFLASH drafts.
    supports_aux_capture = False

    def __init__(
        self,
        config: GlmLoopConfig,
        mapping,
        quant_config: QuantizationConfig,
        prefix="",
        is_multimodal_active: bool = True,
        mm_attention_backend: str | None = None,
    ) -> None:
        # Layerwise transfer needs one step for each cache layer, in id order.
        # A repeat visit records none, and the last layers run after it.
        if (
            get_hf_text_config(config).loop_cycles > 1
            and global_server_args_dict["disaggregation_mode"] == "prefill"
            and global_server_args_dict["disaggregation_layerwise_interval"] > 0
        ):
            raise NotImplementedError(
                "GLM-5.4 does not support layerwise cache transfer; pass "
                "--disaggregation-layerwise-interval 0"
            )
        super().__init__(
            get_hf_text_config(config),
            mapping,
            quant_config,
            prefix,
            encoder_only=getattr(config, "encoder_only", False),
        )
        self.is_multimodal_active = is_multimodal_active
        self.vision = None
        self.vision_embedder = None
        self.image_encoder = None
        self.video_encoder = None
        if is_multimodal_active:
            if config.vision_config is None:
                raise ValueError(
                    "The GLM-5.4 checkpoint has no vision_config; "
                    "use --language-model-only"
                )
            self.vision = Glm53FlashVision(
                config.vision_config,
                mapping,
                prefix="model.visual",
                mm_attention_backend=mm_attention_backend,
            )
            self.vision_embedder = VisionEmbedder(encoder_mapping=mapping.vision)
            self.image_encoder = self.vision.embed_media
            self.video_encoder = self.vision.embed_media

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        if self.encoder_only:
            return False
        return _prepare_prefill_all_reduce(
            [layer.comm_manager for layer in self.model.layers],
            self.model.norm.weight,
            max_num_tokens,
        )

    def eager_prefill_warmup_rows(
        self, max_num_tokens: int, max_graph_rows: int
    ) -> tuple[int, ...]:
        """Warm eager row classes when staged startup can skip their kernels."""
        if (
            self.encoder_only
            or self.model.layers[0].comm_manager.prefill_all_reduce is None
        ):
            return ()
        return tuple(
            rows
            for rows in extra_warmup_forward_rows(max_num_tokens)
            if rows > max_graph_rows
        )

    def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
        if self.vision is None:
            return {}
        # Video runs the same kernels, so one warm image covers both.
        return {
            Modality.IMAGE: EncoderSpec(
                self.image_encoder, make_warmup_items=self.vision.make_warmup_items
            ),
            Modality.VIDEO: EncoderSpec(self.video_encoder),
        }

    def multimodal_input_embeds(self, input_ids, ctx, multimodal_context):
        if (
            self.vision_embedder is None
            or multimodal_context is None
            or not multimodal_context.has_extend_inputs()
            or ctx.forward_mode.is_decode_or_idle()
        ):
            return None
        embeds, _ = self.vision_embedder.apply(
            input_ids=input_ids,
            text_embedding=self.get_input_embeddings(),
            ctx=multimodal_context,
            encoders=self.get_multimodal_encoder_specs(),
            multimodal_model=self,
        )
        return embeds

    def prepare_model_kwargs(self, ctx, input_ids, kwargs):
        model_kwargs = super().prepare_model_kwargs(ctx, input_ids, kwargs)
        embeds = self.multimodal_input_embeds(
            input_ids, ctx, kwargs.get("multimodal_context")
        )
        if embeds is not None:
            model_kwargs["input_embeds"] = embeds
        return model_kwargs

    @property
    def checkpoint_weight_name_filter(self):
        if self.encoder_only:
            return lambda name: name.startswith("model.visual.")
        return None

    def post_load_weights(self) -> None:
        if not self.encoder_only:
            super().post_load_weights()
            for layer in self.model.layers:
                if layer.self_attn.indexer is not None:
                    layer.self_attn.indexer.merge_wk_weights_proj()
            prepare_fp8_linear_weight_scales(self.model)

    def post_quant_warmup(self) -> None:
        # Sharded loading installs the final weights after quant post-processing
        # and never calls post_load_weights.
        if not self.encoder_only:
            if self.model.layers[0].self_attn.w_kc is None:
                self.post_load_weights()
            else:
                prepare_fp8_linear_weight_scales(self.model)
            _warmup_mega_moe(self.model)
            if self.config.decode_monokernel:
                from tokenspeed.runtime.models.glm_loop_monokernel import (
                    pack_monokernels,
                )

                # Open the persistent workspace pool after the loader closes its weights pool.
                initialize_communication(lambda: pack_monokernels(self.model.layers))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        vision_params = dict(self.vision.named_parameters()) if self.vision else {}
        loaded = set()

        def text_weights():
            for name, weight in weights:
                if name.startswith("model.visual."):
                    if self.vision is not None:
                        name = name.removeprefix("model.visual.").replace(
                            ".attn.qkv.", ".attn.qkv_proj."
                        )
                        param = vision_params[name]
                        loader = getattr(param, "weight_loader", default_weight_loader)
                        loader(param, weight)
                        loaded.add(f"vision.{name}")
                    continue
                if name.startswith("loop_region_gate_1_"):
                    name = name.replace("loop_region_gate_1_", "model.loop_gates.", 1)
                yield name.replace("model.language_model.", "model.", 1), weight

        if self.encoder_only:
            for _ in text_weights():
                pass
        else:
            loaded.update(super().load_weights(text_weights()))
        return loaded


class GlmLoopModelNextN(GlmMoeDsaModelNextN):
    decoder_cls = GlmLoopDecoderLayer

    def __init__(self, config, mapping, quant_config=None) -> None:
        if config.decode_monokernel:
            from tokenspeed.runtime.models.glm_loop_monokernel import (
                GlmLoopMonokernelDraftDecoderLayer,
            )

            self.decoder_cls = GlmLoopMonokernelDraftDecoderLayer
        super().__init__(config, mapping, quant_config)

    def decoder_positions(self, positions, ctx):
        return self.decoder.self_attn.layer_positions(positions, ctx)


class GlmLoopForConditionalGenerationNextN(GlmMoeDsaForCausalLMNextN):
    model_cls = GlmLoopModelNextN
    uses_mrope_positions = True

    def __init__(
        self, config: GlmLoopConfig, mapping, quant_config: QuantizationConfig | None
    ) -> None:
        super().__init__(get_hf_text_config(config), mapping, quant_config)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.decoder.self_attn.indexer.merge_wk_weights_proj()

    def post_quant_warmup(self) -> None:
        # As in the target: sharded loading never calls post_load_weights.
        if self.model.decoder.self_attn.w_kc is None:
            self.post_load_weights()
        _warmup_mega_moe(self.model)
        if self.config.decode_monokernel:
            from tokenspeed.runtime.models.glm_loop_monokernel import (
                pack_draft_monokernels,
            )

            initialize_communication(lambda: pack_draft_monokernels(self.model.decoder))

    def _map_checkpoint_name(self, raw_name: str) -> str | None:
        return super()._map_checkpoint_name(
            raw_name.replace("model.language_model.", "model.", 1)
        )

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        return _prepare_prefill_all_reduce(
            [self.model.decoder.comm_manager],
            self.model.shared_head.norm.weight,
            max_num_tokens,
        )

    def warmup_prefill_boundaries(self, num_tokens: int) -> None:
        """Warm the two boundaries after draft attention narrows the rows."""
        layer = self.model.decoder
        comm = layer.comm_manager
        rows = IRIS_PREFILL_TWO_SHOT_MIN_ROWS
        if comm.prefill_all_reduce is None or num_tokens < rows:
            return
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=rows,
            num_extends=rows,
            input_num_tokens=rows,
            forward_mode=ForwardMode.EXTEND,
            output_layout=ForwardOutputLayout(rows, rows, 0, 1),
        )
        if not (
            comm.should_fuse(rows, ctx=ctx)
            and comm.should_use_prefill_two_shot(rows, ctx)
        ):
            return

        norm = self.model.shared_head.norm
        hidden = norm.weight.new_zeros((rows, norm.weight.numel()))
        residual = torch.zeros_like(hidden)
        _, residual = comm.post_attn_reduce_norm(hidden, residual, ctx)
        if layer.defers_moe_combine(rows, ctx):
            top_k = layer.mlp.experts.top_k
            hidden = DeferredMoECombine(
                hidden.new_zeros((rows * top_k, hidden.shape[1])),
                hidden.new_zeros((rows, top_k), dtype=torch.float32),
                hidden if layer.mlp.shared_expert_fused else None,
            )
        comm.final_norm(hidden, residual, ctx, norm)

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        return self._map_checkpoint_name(name) is not None


EntryClass = [GlmLoopForConditionalGeneration, GlmLoopForConditionalGenerationNextN]
