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

"""Inference-only GLM 5 model."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.attention.dsa import (
    MXFP4_INDEX_QUERY_FORMAT,
    PREFILL_THROWAWAY_MAX_KEYS,
    PREFILL_THROWAWAY_MIN_KEYS,
    dsa_decode_dcp_records_supported,
    dsa_decode_dcp_records_workspace_bytes,
    dsa_decode_index_candidates_take_folded_fp8,
    dsa_decode_topk,
    dsa_index_candidates,
    dsa_prefill_topk,
    dsa_quantize_index_query_mxfp4,
    plan_dsa_index_candidates,
    warmup_dsa_prefill_topk,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (
    local_topk_to_global_slots,
    prefill_topk_to_global_slots,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import mla_query_absorb_folds
from tokenspeed_kernel.ops.attention.mla import (
    mla_absorb_prologue,
    mla_absorb_prologue_folds,
    select_mla_query_fp8_kernel,
)
from tokenspeed_kernel.ops.attention.prologue import mla_prologue_kernel
from tokenspeed_kernel.ops.attention.prologue.checks import check_mla_request
from tokenspeed_kernel.ops.attention.prologue.types import (
    KVCacheFormat,
    LatentKVCache,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg
from tokenspeed_kernel.ops.embedding.triton import mla_rope_set_kv_buffer_args
from tokenspeed_kernel.ops.metadata import expand_k_row_requests
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from torch import nn

from tokenspeed.runtime.configs.glm_dsa import glm_dsa_skip_indexer_topk
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import all_gather_single
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    break_point,
    current_valid_rows,
    scrub_padding_tail,
    slice_to_real_tokens,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.paged.dsa import (
    HistoryPrefillGroup,
    HistoryPrefillPlan,
)
from tokenspeed.runtime.layers.attention.dcp.comm import (
    ValueProjection,
    gather_group_value_weight,
)
from tokenspeed.runtime.layers.attention.dcp.indexer import (
    DCPIndexMetadata,
    build_dcp_index_metadata,
    owned_dsa_topk_fits,
    owned_dsa_topk_takes_rider,
    owned_topm_score_bytes,
    select_dsa_topk,
    select_owned_dsa_topk,
    warmup_index_candidate_merge,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (
    CachePlacement,
    resolve_write_slots,
)
from tokenspeed.runtime.layers.attention.dsa.utils import DsaPrefillTopK
from tokenspeed.runtime.layers.attention.dsa_recovery import observe_prefill_requests
from tokenspeed.runtime.layers.attention.kv_cache.dsa import DSATokenToKVPool
from tokenspeed.runtime.layers.attention.page_table import (
    build_prefill_kv_workspace_slots,
)
from tokenspeed.runtime.layers.dense.fp8 import (
    Fp8LinearMethod,
    GroupFp8Rows,
    apply_on_rows,
    takes_group_fp8_rows,
)
from tokenspeed.runtime.layers.layernorm import FusedRMSNorm, LayerNorm, RMSNorm
from tokenspeed.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    preprocess_mxfp4_checkpoint_weights,
)
from tokenspeed.runtime.layers.quantization.utils import block_dequant
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.layers.utils import get_layer_id
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.base.decoder_layer import capture_layer_input
from tokenspeed.runtime.models.deepseek_v3 import (
    DeepseekV3AttentionMLA,
    DeepseekV3DecoderLayer,
    DeepseekV3ForCausalLM,
    DeepseekV3Model,
)
from tokenspeed.runtime.models.glm5_monokernel import (
    Glm5Monokernel,
    Glm5MonokernelLayer,
    launched_attention_layers,
    launched_ffn_layers,
    launched_front_layers,
)
from tokenspeed.runtime.utils import add_prefix, set_weight_attrs
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.model.glm5.monokernel import Glm5IndexFrontOutputs

    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig


_INDEXER_PREFILL_MAX_LOGITS_MB_ARG = "deepseek_v4_indexer_prefill_max_logits_mb"
# Fewer rows: the all-gather costs more than split scoring saves (TP8 50K, MI350X).
_PREFILL_TOPK_TP_SPLIT_MIN_ROWS = 384
_PREFILL_TOPK_ROW_ALIGN = 16
# Below this many rows every rank merges every KVP prefill row: the row-owner merge's two extra collectives cost more.
_KVP_PREFILL_ROW_OWNER_MIN_ROWS = 1024


def _indexer_extend_max_logits_bytes() -> int:
    """Bytes one indexer logits tile of an extend or mixed forward may take
    (``--deepseek-v4-indexer-prefill-max-logits-mb``)."""
    return (
        max(1, int(global_server_args_dict[_INDEXER_PREFILL_MAX_LOGITS_MB_ARG])) << 20
    )


def _int32_to_device(
    tensors: tuple[torch.Tensor, ...], device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Copy 1-D host integer tensors to ``device`` as int32 in one async copy.

    A pageable host-to-device copy blocks the host until the device has
    drained its queue, so the host loses its lead over the device for the
    rest of the forward. The tensors go through one pinned staging buffer
    instead; each device view starts 64-byte aligned.
    """
    align = _PREFILL_TOPK_ROW_ALIGN
    starts = [0]
    for tensor in tensors:
        starts.append(starts[-1] + -(-tensor.numel() // align) * align)
    staging = torch.empty(starts[-1], dtype=torch.int32, pin_memory=True)
    for tensor, start in zip(tensors, starts):
        staging[start : start + tensor.numel()] = tensor
    on_device = staging.to(device, non_blocking=True)
    return tuple(
        on_device[start : start + tensor.numel()]
        for tensor, start in zip(tensors, starts)
    )


def _select_every_candidate(
    row_starts: torch.Tensor, row_ends: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k rows with at most ``topk`` candidates: every one, by position.

    Returns the ``[rows, topk]`` int32 request positions, ``-1`` past each
    row's candidates, and the per-row lengths, as the scored selection does.
    """
    lens = (row_ends - row_starts).clamp_min(0)
    offsets = torch.arange(topk, dtype=row_starts.dtype, device=row_starts.device)
    selected = torch.where(offsets < lens.unsqueeze(1), offsets, -1)
    return selected, lens


@functools.cache
def _dcp_decode_records_bytes(
    max_rows: int, heads: int, topk: int, kv_lora_rank: int, qk_rope_head_dim: int
) -> int:
    """Largest workspace ``dsa_decode_dcp_records`` writes for up to
    ``max_rows`` rows of ``heads`` gathered heads, over an FP8 or a BF16
    cache; zero where no records leaf serves the decode. Cached: every layer
    of a model asks alike."""
    largest = 0
    for rows in range(1, max_rows + 1):
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            sizes = dict(
                tokens=rows,
                heads=heads,
                topk=topk,
                q_dtype=dtype,
                kv_dtype=dtype,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
            )
            if dsa_decode_dcp_records_supported(**sizes):
                largest = max(largest, dsa_decode_dcp_records_workspace_bytes(**sizes))
    return largest


def scorers_take_quantized_index_queries(
    *,
    index_heads: int,
    head_dim: int,
    topk: int,
    index_k_format: str,
    logits_dtype: torch.dtype,
) -> bool:
    """Whether both paged top-k scorers (prefill and decode) of an
    ``index_k_format`` plane are registered for quantized index queries, with
    BF16 head weights and ``logits_dtype`` logits, on this platform: mxfp4
    over an mxfp4 plane, else FP8 E4M3."""
    if index_k_format == "mxfp4":
        q_format = MXFP4_INDEX_QUERY_FORMAT
    else:
        q_format = dense_tensor_format(torch.float8_e4m3fn)
    signature = format_signature(
        q=q_format, weights=dense_tensor_format(torch.bfloat16)
    )
    traits = {
        "logits_dtype": logits_dtype,
        "index_heads": index_heads,
        "head_dim": head_dim,
        "topk": topk,
        "index_k_format": index_k_format,
    }
    try:
        for mode in ("dsa_prefill_topk", "dsa_decode_topk"):
            select_kernel("attention", mode, signature, traits=traits)
    except NoKernelFoundError:
        return False
    return True


class GlmDsaTopKInputs(NamedTuple):
    """Inputs for top-k scoring. softmax_scale is 1.0 when folded into weights."""

    q: torch.Tensor
    q_scales: torch.Tensor | None
    weights: torch.Tensor
    softmax_scale: float


@dataclass
class GlmDsaIndexerOutput:
    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    # When set, key is pre-norm and the index-K write applies this LayerNorm.
    key_norm: LayerNorm | None = None
    # When set (with key_norm), key and query are pre-RoPE: the index-K write
    # rotates the normalized keys and the query rows in its launch.
    key_rope: Rotary | None = None
    # When set, query holds input rows and ranks project only their top-k share.
    query_proj: Callable[[torch.Tensor], torch.Tensor] | None = None
    # Pure decode can reuse inputs from the index-K write. Mixed batches
    # prepare only the decode window on demand.
    decode_topk_inputs: GlmDsaTopKInputs | None = None

    def query_rows(self, start: int, end: int) -> torch.Tensor:
        rows = self.query[start:end]
        return rows if self.query_proj is None else self.query_proj(rows)


@dataclass(frozen=True)
class GlmDsaPrefillTopK(DsaPrefillTopK):
    """Prefill selection plus the scoring metadata reused by later layers."""

    page_table: torch.Tensor
    kv_workspace_slots: torch.Tensor
    row_starts: torch.Tensor
    row_ends: torch.Tensor
    row_requests: torch.Tensor
    candidate_lens_cpu: torch.Tensor
    dcp_index: DCPIndexMetadata | None


@dataclass
class GlmDsaDecodeTopK:
    topk_indices: torch.Tensor
    topk_lens: torch.Tensor
    # The forward row that ``topk_indices`` row 0 selects for: a mixed
    # round's extend rows precede its decode rows and have no decode
    # selection, so the selection starts at the first decode row.
    row_start: int
    # DCP index metadata and its source, reused by the forward's later indexer layers.
    dcp_index: Any = None
    dcp_source: Any = None
    dcp_q_len: int = 0
    dcp_q_dtype: torch.dtype | None = None
    dcp_capturing: bool = False
    # Under a cache placement whose ranks each selected their own share: that
    # placement. ``topk_indices`` then holds this rank's local cache slots,
    # its share first, and ``topk_lens`` their counts.
    owned_placement: Any = None
    # Every rank's decode query rows, uint8 [ranks, rows, bytes], carried by
    # the selecting layer's score gather; only that layer's core reads them.
    gathered_query: torch.Tensor | None = None


@dataclass(frozen=True)
class GlmDsaDecodeWindow:
    start: int
    end: int
    num_tokens: int
    num_reqs: int
    q_len_per_req: int


def _glm_dsa_rope_scaling(
    rope_scaling: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not rope_scaling or "factor" not in rope_scaling:
        return None

    rope_scaling = dict(rope_scaling)
    rope_scaling["rope_type"] = "deepseek_yarn"
    return rope_scaling


class GlmDsaIndexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        hidden_size: int,
        q_lora_rank: int,
        qk_rope_head_dim: int,
        rope_theta: float,
        rope_scaling: dict[str, Any] | None,
        max_position_embeddings: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.index_topk = config.index_topk
        self.index_n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.rope_head_dim = int(qk_rope_head_dim)
        self.softmax_scale = self.index_head_dim**-0.5
        # Top-k scale with the per-head normalization folded in, so forward
        # needs no separate weights-scale kernel.
        self.weights_softmax_scale = self.softmax_scale * (self.index_n_heads**-0.5)

        if self.rope_head_dim <= 0 or self.rope_head_dim > self.index_head_dim:
            raise ValueError(
                "GLM DSA indexer requires 0 < qk_rope_head_dim <= index_head_dim; "
                f"got qk_rope_head_dim={self.rope_head_dim}, "
                f"index_head_dim={self.index_head_dim}"
            )

        self.wq_b = ReplicatedLinear(
            q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            hidden_size,
            self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            hidden_size,
            self.index_n_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.index_head_dim, self.index_n_heads],
            bias=False,
            quant_config=None,
            prefix=add_prefix("wk_weights_proj", prefix),
        )
        self._wk_weights_proj_loaded = False
        self.k_norm = LayerNorm(self.index_head_dim, eps=1e-6)

        rope_scaling = _glm_dsa_rope_scaling(rope_scaling)
        self.rotary_emb = self.resolve_rotary_emb(
            config,
            head_size=self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=not getattr(config, "indexer_rope_interleave", False),
        )

    def resolve_rotary_emb(self, config: PretrainedConfig, **kwargs) -> nn.Module:
        return get_rope(**kwargs)

    def set_wk_weights_proj_loaded(self, loaded: bool = True) -> None:
        self._wk_weights_proj_loaded = bool(loaded)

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

    def _project(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        q_lora_fp8: GroupFp8Rows | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The pre-RoPE query, the pre-norm key and the raw head weights.

        ``q_lora_fp8`` is ``q_lora`` as its producer quantized it, or None."""
        index_q = apply_on_rows(
            self.wq_b,
            q_lora,
            (
                q_lora_fp8
                if q_lora_fp8 is not None and q_lora_fp8.feeds(self.wq_b)
                else None
            ),
        )
        index_q = index_q.view(-1, self.index_n_heads, self.index_head_dim)
        if self._wk_weights_proj_loaded:
            key_weights = self.wk_weights_proj(hidden_states)[0]
            index_k, weights = key_weights.split(
                [self.index_head_dim, self.index_n_heads],
                dim=-1,
            )
        else:
            index_k = self.wk(hidden_states)[0]
            weights = self.weights_proj(hidden_states)[0]
        return index_q, index_k, weights

    def forward_unrotated(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        q_lora_fp8: GroupFp8Rows | None = None,
    ) -> GlmDsaIndexerOutput:
        """The indexer output whose key LayerNorm and key and query RoPE are
        left to one fused index-K write (``key_norm`` and ``key_rope`` set):
        the separate LayerNorm, RoPE and quantize launches of :meth:`forward`
        become part of the write's. ``q_lora_fp8``: ``q_lora`` as its
        producer quantized it, if it did."""
        index_q, index_k, weights = self._project(hidden_states, q_lora, q_lora_fp8)
        return GlmDsaIndexerOutput(
            query=index_q,
            key=index_k,
            weights=weights,
            key_norm=self.k_norm,
            key_rope=self.rotary_emb.as_rotary(positions),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        q_lora_fp8: GroupFp8Rows | None = None,
    ) -> GlmDsaIndexerOutput:
        index_q, index_k, weights = self._project(hidden_states, q_lora, q_lora_fp8)
        index_k = self.k_norm(index_k)

        q_rope, k_rope = self.rotary_emb(
            positions,
            index_q[..., : self.rope_head_dim],
            index_k[:, None, : self.rope_head_dim],
        )
        # Noops if the RoPE is in-place applied
        index_q[..., : self.rope_head_dim] = q_rope
        index_k[:, : self.rope_head_dim] = k_rope.squeeze(1)

        return GlmDsaIndexerOutput(
            query=index_q,
            key=index_k,
            # Raw BF16 weights: the head-normalization constant is folded into
            # weights_softmax_scale, while the top-k scorer upcasts each signed
            # head weight before the per-head ReLU reduction.
            weights=weights,
        )


class GlmDsaSparseAttentionMixin:
    """DSA sparse MLA shared by the GLM-DSA and Kimi-K3.1 attention layers.

    The index-K write, the decode/prefill top-k selection, and the sparse
    prefill and decode cores. A host class derives from this mixin and a
    ``DeepseekV3AttentionMLA`` subclass, and declares in its ``__init__``:
    ``indexer`` (its forward returns :class:`GlmDsaIndexerOutput`, and it has
    ``weights_softmax_scale``), ``index_topk``, ``skip_indexer_topk``,
    ``is_nextn``, the decode top-k workspaces
    ``_decode_topk_indices_buffer`` / ``_decode_topk_lens_buffer`` (None
    until :meth:`reserve_decode_topk_workspace`), ``prefill_topk_tp_split``, and
    ``decode_topk_fork``: a :class:`StreamFork` whose open scope runs a
    decode round's top-k beside the query absorption, or, for an owned
    top-k, the absorption beside the indexer and the top-k
    (``StreamFork(None)`` keeps both on the main stream).

    ``prefill_topk_tp_split`` lets a host whose indexer is replicated on every
    attention-TP rank divide the prefill top-k rows among those ranks: each
    rank selects for its contiguous slice of rows and an all-gather assembles
    the selection every rank's sparse attention reads. A host sets it only
    when every rank holds the same indexer output.

    ``index_query_fp8`` (default off) makes the paged top-k scorers of an
    ``fp8_scaled`` plane take FP8 E4M3 index queries with per-(token, head)
    scales (:meth:`_scorer_index_query`); a host sets it only where the
    platform registers such scorers. With ``index_k_write_rotates`` a decode
    round quantizes them in the index-K write's launch (``decode_topk_inputs``).

    ``index_query_mxfp4`` (default off) makes them take mxfp4 index queries
    instead, as the scorers of an ``mxfp4`` plane require.

    ``owned_decode_topk`` (default off) lets decode over a sharded cache
    select every rank's share of the top-k as its local cache slots
    (:func:`select_owned_dsa_topk`) where the layer's backend takes them; a
    host sets it only when no other model, such as an MTP head reusing the
    target's top-k, reads its decode top-k.

    ``index_k_write_quantizes_query`` (default off) quantizes a decode round's
    index query in the launch of its index-K write (an ``fp8_scaled`` plane,
    keys with ``key_norm``) and hands the decode top-k E4M3 queries with unit
    scales and folded weights in the scorer's precision where supported.

    A host that hands ``forward_dsa_core`` the index keys and head weights it
    projected itself (``index_key_weights``) gives its indexer
    ``from_key_weights(q_lora, key_weights)``, which returns the indexer
    output over them without projecting the attention input.

    ``index_k_write_rotates`` (default off) takes the indexer output of
    ``forward_unrotated`` on an ``fp8_scaled`` plane and leaves the key
    LayerNorm and the key and query RoPE to the index-K write's launch; other
    planes take the indexer's own. A host sets it only where its indexer has
    ``forward_unrotated``.

    ``group_value_weight`` (default None) holds every KVP rank's
    ``owned_decode_value_weight`` heads (``gather_group_value_weight``), set
    before graph capture where the group's decode value tail projects values
    of this width before it merges. ``group_value_streams`` (default off) is
    set where that tail serves any row count
    (``streams_group_value_projection``): decode then hands it the value
    projection with or without an owned top-k, and the sparse prefill
    projects through it. A re-derived ``w_vc`` refreshes the weight
    in place (``refresh_group_value_weight``).
    """

    enable_prefill_throwaway: bool = False
    index_query_fp8: bool = False
    index_query_mxfp4: bool = False
    owned_decode_topk: bool = False
    index_k_write_quantizes_query: bool = False
    index_k_write_rotates: bool = False
    group_value_weight: torch.Tensor | None = None
    group_value_streams: bool = False
    # Registry features the prefill top-k leaf must declare.
    indexer_topk_features: frozenset[str] = frozenset()
    # The indexer's head-weight dtype, or None for the activation dtype.
    index_weights_dtype: torch.dtype | None = None

    def _scorer_index_query(
        self,
        q: torch.Tensor,
        index_k_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The index query and its scales as the paged top-k scorer takes them.

        With ``index_query_mxfp4`` set, the query is quantized to mxfp4 by
        the plane's own row codec (:func:`dsa_quantize_index_query_mxfp4`):
        uint8 ``[tokens, index_heads, head_dim / 2]`` E2M1 codes and int32
        ``[tokens, index_heads]`` UE8M0 scale words (K3.1 refuses an mxfp4
        plane under bitwise numerics).
        With ``index_query_fp8`` set and an ``fp8_scaled`` (uint8) plane, the
        query is quantized to FP8 E4M3 with one FP32 scale
        ``max(amax, 1e-10) / 448`` per (token, head) over ``head_dim``.
        Otherwise, a bf16 plane included, the BF16 query passes through, as it
        does under bitwise numerics: the quantizer's rounding path follows the
        batch's token count.

        Args:
            q: ``[tokens, index_heads, head_dim]`` BF16 index query, heads and
                head_dim contiguous.
            index_k_cache: The layer's index-K plane.

        Returns:
            ``(q, q_scales)``: mxfp4 codes and scale words, FP8
            ``[tokens, index_heads, head_dim]`` and contiguous FP32
            ``[tokens, index_heads]``, or ``q`` itself and ``None``.
        """
        if self.index_query_mxfp4:
            return dsa_quantize_index_query_mxfp4(q)
        if not self._quantizes_fp8_index_query() or index_k_cache.dtype != torch.uint8:
            return q, None
        tokens, heads, head_dim = q.shape
        q_fp8, q_scales = quantize_fp8(
            q.view(tokens, heads * head_dim),
            granularity="token_group",
            group_size=head_dim,
        )
        return q_fp8.view(tokens, heads, head_dim), q_scales

    def _scorer_index_query_and_weights(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
    ) -> GlmDsaTopKInputs:
        """Quantize ``q`` for the scorer, folding ``weights * softmax_scale``
        into the mxfp4 query-pack launch when ``index_query_mxfp4`` is active."""
        softmax_scale = self.indexer.weights_softmax_scale
        if self.index_query_mxfp4:
            folded = torch.empty(
                weights.shape, dtype=self.indexer_logits_dtype, device=q.device
            )
            codes, scales = dsa_quantize_index_query_mxfp4(
                q,
                query_weights=weights,
                weights_out=folded,
                softmax_scale=softmax_scale,
            )
            return GlmDsaTopKInputs(
                q=codes, q_scales=scales, weights=folded, softmax_scale=1.0
            )
        q_out, q_scales = self._scorer_index_query(q, index_k_cache)
        return GlmDsaTopKInputs(
            q=q_out, q_scales=q_scales, weights=weights, softmax_scale=softmax_scale
        )

    def _quantizes_fp8_index_query(self) -> bool:
        """Whether the scorers of an ``fp8_scaled`` plane take FP8 E4M3 index
        queries: ``index_query_fp8``, outside the bitwise envelopes."""
        return (
            self.index_query_fp8
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
        )

    def kvp_decode_exchange_bytes(self, max_rows: int) -> int:
        """Bytes one rank lends to this layer's largest KVP decode exchange
        of up to ``max_rows`` rows (``prepare_decode_exchange``'s
        ``pull_bytes``): the query heads' gather (at most two bytes a value),
        where the layer selects its own top-k the index candidates' gather
        (an int32 position and an FP32 score each) or an owned top-k's score
        gather with the query riding it, and the partials' exchange, whose
        workspace leads with the records where the records core serves the
        decode. Zero without KVP."""
        degree = self.mapping.attn.kvp_size
        if max_rows <= 0 or degree <= 1:
            return 0
        rank = self.kv_lora_rank
        query = max_rows * self.num_local_heads * (rank + self.qk_rope_head_dim) * 2
        candidates = (
            0
            if self.indexer is None
            else max(
                max_rows * self.index_topk * 8, max_rows * self.index_topk * 4 + query
            )
        )
        # combine_attention_partials' records: one BF16 latent and its LSE
        # word per row and head, for every rank.
        partials = degree * max_rows * self.num_local_heads * (rank // 2 + 1) * 4
        records = _dcp_decode_records_bytes(
            max_rows,
            degree * self.num_local_heads,
            self.index_topk,
            rank,
            self.qk_rope_head_dim,
        )
        return max(query, candidates, partials, records)

    def kvp_score_pull_bytes(self, max_rows: int) -> int:
        """Bytes of candidate scores one rank lets its KVP peers read in place
        for this layer's owned decode top-k of up to ``max_rows`` rows
        (``prepare_decode_exchange``'s ``score_pull_bytes``). Zero without
        KVP or an indexer."""
        degree = self.mapping.attn.kvp_size
        if self.indexer is None or degree <= 1:
            return 0
        return owned_topm_score_bytes(
            max_rows,
            topk=self.index_topk,
            ranks=degree,
            score_dtype=self.indexer_logits_dtype,
        )

    def decode_topk_columns(self) -> int:
        """Entries of one decode row's top-k selection."""
        return self.index_topk

    def reserve_decode_topk_workspace(self, max_rows: int, device: torch.device) -> int:
        """Allocate the decode top-k's selection and counts for up to
        ``max_rows`` decode rows, the most any forward carries (the scheduler's
        batch bound times the decode input tokens of a request).

        Every forward's decode top-k fills a prefix of these rows, eager or
        captured, so captured graphs replay into them and no forward
        allocates. The caller allocates them in a persistent region before
        cache planning. A layer without an indexer selects nothing and
        reserves nothing.

        Returns:
            The bytes allocated.
        """
        if self.indexer is None:
            return 0
        if max_rows <= 0:
            raise ValueError(f"the decode top-k needs positive rows, got {max_rows}")
        if self._decode_topk_indices_buffer is not None:
            raise RuntimeError("the decode top-k workspace is already reserved")
        self._decode_topk_indices_buffer = torch.empty(
            (max_rows, self.decode_topk_columns()), dtype=torch.int32, device=device
        )
        self._decode_topk_lens_buffer = torch.empty(
            (max_rows,), dtype=torch.int32, device=device
        )
        return (
            self._decode_topk_indices_buffer.nbytes
            + self._decode_topk_lens_buffer.nbytes
        )

    def _decode_topk_workspace(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The reserved selection and counts of ``rows`` decode rows."""
        indices = self._decode_topk_indices_buffer
        lens = self._decode_topk_lens_buffer
        if indices is None or lens is None:
            raise RuntimeError(
                "reserve_decode_topk_workspace did not run before the decode top-k"
            )
        if rows > indices.shape[0]:
            raise RuntimeError(
                f"a decode top-k of {rows} rows exceeds the {indices.shape[0]} "
                "rows reserved at startup"
            )
        return indices[:rows], lens[:rows]

    @staticmethod
    def _resolve_decode_q_len(
        ctx: ForwardContext,
        num_decode_tokens: int,
        num_decode_reqs: int,
    ) -> int:
        """Per-request query rows, derived from the actual batch shape.

        Spec-verify and the draft first step can both feed multiple query rows
        per request, while the draft model's later decode steps feed one row.
        The draft attention backend inherits the target verify width from the
        shared config, so trust the actual input row count instead of backend
        metadata.
        """
        if num_decode_reqs > 0 and num_decode_tokens > 0:
            q_len, rem = divmod(int(num_decode_tokens), int(num_decode_reqs))
            if rem == 0 and q_len > 0:
                return q_len
        return 1

    @staticmethod
    def _resolve_num_decode_tokens(
        ctx: ForwardContext,
        *,
        total_tokens: int,
        num_decode_reqs: int,
    ) -> int:
        if num_decode_reqs <= 0 or total_tokens <= 0:
            return 0
        spec_width = int(getattr(ctx.attn_backend, "spec_num_tokens", 1) or 1)
        expected_decode_tokens = num_decode_reqs * spec_width
        return min(int(total_tokens), int(expected_decode_tokens))

    @staticmethod
    def _resolve_decode_req_count(
        ctx: ForwardContext,
        metadata: Any,
    ) -> int:
        num_extends = int(getattr(metadata, "num_extends", 0) or 0)
        limits = [max(0, int(ctx.bs) - int(ctx.num_extends))]

        seq_lens = getattr(metadata, "seq_lens_k", None)
        if seq_lens is not None:
            limits.append(max(0, int(seq_lens.shape[0]) - num_extends))

        page_table = getattr(metadata, "page_table", None)
        if page_table is not None:
            limits.append(max(0, int(page_table.shape[0]) - num_extends))

        return min(limits)

    @staticmethod
    def _resolve_decode_window(
        ctx: ForwardContext,
        metadata: Any,
        *,
        total_tokens: int,
    ) -> GlmDsaDecodeWindow:
        num_decode_reqs = GlmDsaSparseAttentionMixin._resolve_decode_req_count(
            ctx, metadata
        )
        num_decode_tokens = GlmDsaSparseAttentionMixin._resolve_num_decode_tokens(
            ctx,
            total_tokens=total_tokens,
            num_decode_reqs=num_decode_reqs,
        )
        if total_tokens < num_decode_tokens:
            raise RuntimeError(
                "GLM DSA decode token split is invalid: "
                f"tokens={total_tokens}, decode_tokens={num_decode_tokens}"
            )
        q_len_per_req = GlmDsaSparseAttentionMixin._resolve_decode_q_len(
            ctx, num_decode_tokens, num_decode_reqs
        )
        decode_start = int(total_tokens) - int(num_decode_tokens)
        return GlmDsaDecodeWindow(
            start=decode_start,
            end=decode_start + int(num_decode_tokens),
            num_tokens=int(num_decode_tokens),
            num_reqs=int(num_decode_reqs),
            q_len_per_req=int(q_len_per_req),
        )

    @staticmethod
    def _slice_decode_topk(
        decode_topk: GlmDsaDecodeTopK,
        start: int,
        end: int,
        *,
        owned_placement: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward rows ``[start, end)`` of the decode top-k. An owned top-k
        holds one placement's local slots: only a reader of that
        ``owned_placement`` may take it."""
        if (
            decode_topk.owned_placement is not None
            and decode_topk.owned_placement != owned_placement
        ):
            raise RuntimeError(
                "the decode top-k holds local cache slots of another placement"
            )
        first, last = start - decode_topk.row_start, end - decode_topk.row_start
        if first < 0 or last > decode_topk.topk_indices.shape[0]:
            raise RuntimeError(
                f"rows [{start}, {end}) are outside the decode top-k's rows "
                f"[{decode_topk.row_start}, "
                f"{decode_topk.row_start + decode_topk.topk_indices.shape[0]})"
            )
        return decode_topk.topk_indices[first:last], decode_topk.topk_lens[first:last]

    @staticmethod
    def _check_decode_q_len_per_req(q_len_per_req: int) -> None:
        # DSpark verifies 7 drafts plus a bonus; leaves handle each row's causal bound.
        if not 1 <= q_len_per_req <= 8:
            raise NotImplementedError(
                "GLM DSA sparse decode supports 1-8 query tokens per request, "
                f"got {q_len_per_req}."
            )

    def _compute_decode_topk_indices(
        self,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        *,
        logical_num_tokens: int | None = None,
        query_rider: torch.Tensor | None = None,
        rider_fork: StreamFork | None = None,
    ) -> GlmDsaDecodeTopK | None:
        """The decode rows' top-k. Owned selection gathers ``query_rider``
        and returns every rank's rows as ``gathered_query``. Other paths
        leave the query gather to the decode core. ``rider_fork`` is the
        fork producing the query, or None if already ordered or absent."""
        metadata = getattr(ctx.attn_backend, "forward_decode_metadata", None)
        if metadata is None or metadata.page_table is None:
            return None
        num_tokens = indexer_output.query.shape[0]
        if logical_num_tokens is None:
            logical_num_tokens = num_tokens
        if logical_num_tokens < 0 or logical_num_tokens > num_tokens:
            raise RuntimeError(
                "GLM DSA logical token count is outside the input capacity: "
                f"logical={logical_num_tokens}, capacity={num_tokens}"
            )
        decode_window = self._resolve_decode_window(
            ctx, metadata, total_tokens=logical_num_tokens
        )
        if decode_window.num_reqs <= 0 or num_tokens == 0:
            return None
        self._check_decode_q_len_per_req(decode_window.q_len_per_req)

        num_extends = int(metadata.num_extends or 0)
        seq_lens = metadata.seq_lens_k[
            num_extends : num_extends + decode_window.num_reqs
        ]
        if seq_lens.numel() == 0:
            return None

        page_table = metadata.page_table[
            num_extends : num_extends + decode_window.num_reqs
        ]
        topk = self.index_topk
        return self._compute_decode_topk_indices_portable(
            indexer_output=indexer_output,
            ctx=ctx,
            seq_lens=seq_lens,
            page_table=page_table,
            q_len_per_req=decode_window.q_len_per_req,
            decode_start=decode_window.start,
            num_decode_tokens=decode_window.num_tokens,
            topk=topk,
            query_rider=query_rider,
            rider_fork=rider_fork,
        )

    def _compute_decode_topk_indices_portable(
        self,
        *,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        q_len_per_req: int,
        decode_start: int,
        num_decode_tokens: int,
        topk: int,
        query_rider: torch.Tensor | None = None,
        rider_fork: StreamFork | None = None,
    ) -> GlmDsaDecodeTopK:
        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn_mqa.layer_id)
        placement = ctx.attn_backend.cache_placement(self.attn_mqa)
        decode_end = decode_start + num_decode_tokens
        written = indexer_output.decode_topk_inputs
        # KVP FP8 candidates take the written query only with folded scales.
        if (
            written is not None
            and placement is not None
            and not self.index_query_mxfp4
            and not dsa_decode_index_candidates_take_folded_fp8(
                index_k_cache,
                index_heads=self.indexer.index_n_heads,
                head_dim=self.indexer.index_head_dim,
                page_size=ctx.token_to_kv_pool.index_k_page_size,
                topk=topk,
                query_group_size=q_len_per_req,
                logits_dtype=self.indexer_logits_dtype,
                index_k_format=ctx.token_to_kv_pool.index_k_format,
            )
        ):
            written = None
        if written is None:
            q, q_scales, weights, softmax_scale = self._scorer_index_query_and_weights(
                indexer_output.query_rows(decode_start, decode_end),
                indexer_output.weights[decode_start:decode_end],
                index_k_cache,
            )
        else:
            q, q_scales, weights, softmax_scale = written
            if decode_start != 0 or q.shape[0] != num_decode_tokens:
                raise RuntimeError(
                    f"the index-K write quantized rows [0, {q.shape[0]}), "
                    f"not the decode window [{decode_start}, {decode_end})"
                )

        if topk != self.decode_topk_columns():
            raise ValueError(
                f"the decode top-k selects {self.decode_topk_columns()} "
                f"entries a row, not {topk}"
            )
        # The selections cover the decode rows only, which every top-k
        # kernel below writes whole.
        topk_slice, topk_lens_slice = self._decode_topk_workspace(num_decode_tokens)

        metadata = ctx.attn_backend.forward_decode_metadata
        # _dsa_seq_lens_2d is per-token ([bs * q_len_per_req, 1]); skip the extend
        # requests' per-token rows to align with this decode window.
        seq_lens_2d = (
            metadata._dsa_seq_lens_2d[ctx.num_extends * q_len_per_req :]
            if q_len_per_req > 1
            else seq_lens.unsqueeze(1)
        )
        dcp_index = None
        capturing = False
        owned_placement = None
        gathered_query = None
        if placement is not None:
            page_size = ctx.token_to_kv_pool.index_k_page_size
            capturing = is_current_stream_capturing(q.device)
            # A tile's FP32 logits span the whole page table, the physical
            # context length wide (4 MiB a row at a 1M context). A decode
            # round scores every row in one tile, which its graph's memory
            # pool holds. A mixed round runs eagerly beside its extend rows,
            # outside any graph pool, so its decode rows tile by the same
            # logits budget as the extend rows' top-k.
            max_logits_bytes = (
                _indexer_extend_max_logits_bytes() if ctx.num_extends > 0 else None
            )
            dcp_index = self._reusable_dcp_index(
                ctx,
                metadata,
                placement=placement,
                page_table=page_table,
                q_len_per_req=q_len_per_req,
                q_dtype=q.dtype,
                rows=q.shape[0],
                capturing=capturing,
                max_logits_bytes=max_logits_bytes,
            )
            if dcp_index is None:
                requests = torch.empty(q.shape[0], device=q.device, dtype=torch.int32)
                causal_lens = torch.empty_like(requests)
                expand_k_row_requests(
                    seq_lens,
                    k=q_len_per_req,
                    requests_out=requests,
                    ends_out=causal_lens,
                )
                dcp_index = build_dcp_index_metadata(
                    q,
                    weights,
                    index_k_cache,
                    page_table,
                    requests,
                    causal_lens,
                    placement=placement,
                    page_size=page_size,
                    topk=topk,
                    query_group_size=q_len_per_req,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                    logits_dtype=self.indexer_logits_dtype,
                    max_logits_bytes=max_logits_bytes,
                )
            if (
                self.owned_decode_topk
                and ctx.attn_backend.takes_owned_decode_topk(self.attn_mqa)
                and owned_dsa_topk_fits(
                    q.shape[0],
                    dcp_index,
                    page_size=page_size,
                    topk=topk,
                    rider_bytes=0 if query_rider is None else query_rider.numel(),
                )
            ):
                _, _, gathered_query = select_owned_dsa_topk(
                    q,
                    weights,
                    index_k_cache,
                    metadata=dcp_index,
                    page_size=page_size,
                    topk=topk,
                    softmax_scale=softmax_scale,
                    initial_tokens=0,
                    local_tokens=0,
                    rider=query_rider,
                    rider_fork=rider_fork,
                    q_scales=q_scales,
                    out=topk_slice,
                    lens_out=topk_lens_slice,
                )
                owned_placement = placement
            else:
                offsets, _ = select_dsa_topk(
                    q,
                    weights,
                    index_k_cache,
                    dcp_index,
                    row_owner=False,
                    page_size=page_size,
                    topk=topk,
                    softmax_scale=softmax_scale,
                    initial_tokens=0,
                    local_tokens=0,
                    max_logits_bytes=max_logits_bytes,
                    q_scales=q_scales,
                )
                local_topk_to_global_slots(
                    local_topk_offsets=offsets,
                    block_table=page_table,
                    block_size=page_size,
                    seq_lens=None,
                    q_len_per_req=q_len_per_req,
                    topk_layout="global_slots",
                    out=topk_slice,
                    lens_out=topk_lens_slice,
                )
        else:
            dsa_decode_topk(
                q,
                weights,
                seq_lens,
                page_table,
                softmax_scale=softmax_scale,
                index_k_cache=index_k_cache,
                q_scales=q_scales,
                seq_lens_2d=seq_lens_2d,
                plan=metadata._dsa_plan,
                out=topk_slice,
                lens_out=topk_lens_slice,
            )
        return GlmDsaDecodeTopK(
            topk_indices=topk_slice,
            topk_lens=topk_lens_slice,
            row_start=decode_start,
            dcp_index=dcp_index,
            dcp_source=None if dcp_index is None else metadata,
            dcp_q_len=q_len_per_req,
            dcp_q_dtype=q.dtype,
            dcp_capturing=capturing,
            owned_placement=owned_placement,
            gathered_query=gathered_query,
        )

    @staticmethod
    def _reusable_dcp_index(
        ctx: ForwardContext,
        metadata: Any,
        *,
        placement: Any,
        page_table: torch.Tensor,
        q_len_per_req: int,
        q_dtype: torch.dtype,
        rows: int,
        capturing: bool,
        max_logits_bytes: int | None,
    ) -> Any:
        """The DCP index metadata of this forward's previous indexer layer.

        The shared top-k is cleared whenever a forward's metadata is built,
        so its decode record is this forward's. Its metadata is reused when
        it was built from the same decode metadata, page table, rows, query
        dtype and logits budget, in the same capture state: an eager step followed by a
        capture on the same metadata (as a graph runner's warm-up does when
        the share is not cleared in between) must not bake the eager build
        into the graph, whose replays refresh lengths in place. A draft
        backend carries the share across draft steps whose lengths advance in
        place, so it always rebuilds.
        """
        if getattr(ctx.attn_backend, "is_draft", False):
            return None
        prev = ctx.attn_backend.sparse_topk.decode
        index = getattr(prev, "dcp_index", None)
        if (
            index is None
            or prev.dcp_source is not metadata
            or prev.dcp_capturing != capturing
            or prev.dcp_q_len != q_len_per_req
            or prev.dcp_q_dtype != q_dtype
            or index.placement != placement
            or index.query_requests.shape[0] != rows
            or index.max_logits_bytes != max_logits_bytes
            or index.page_table.data_ptr() != page_table.data_ptr()
            or index.page_table.shape != page_table.shape
            or index.page_table.stride() != page_table.stride()
        ):
            return None
        return index

    def _compute_prefill_topk_indices(
        self,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        num_prefill_tokens: int,
    ) -> DsaPrefillTopK | None:
        placement = ctx.attn_backend.cache_placement(self.attn_mqa)
        history = None if placement is None else ctx.attn_backend.history_prefill_plan()
        cached = ctx.attn_backend.sparse_topk.prefill
        if (
            isinstance(cached, GlmDsaPrefillTopK)
            and cached.row_starts.numel() == num_prefill_tokens
        ):
            # Every candidate is the selection whatever the layer: the last layer's stands.
            if placement is None and (
                num_prefill_tokens == 0
                or int(cached.candidate_lens_cpu.max()) <= self.index_topk
            ):
                return cached
            return self._compute_prefill_topk_indices_portable(
                indexer_output=indexer_output,
                ctx=ctx,
                placement=placement,
                history=history,
                page_table=cached.page_table,
                kv_workspace_slots=cached.kv_workspace_slots,
                row_starts=cached.row_starts,
                row_ends=cached.row_ends,
                candidate_lens_cpu=cached.candidate_lens_cpu,
                kv_seq_lens=cached.kv_seq_lens,
                max_seq_len=cached.max_seq_len,
                num_prefill_tokens=num_prefill_tokens,
                topk=self.index_topk,
                dcp_index=cached.dcp_index,
                row_requests=cached.row_requests,
            )

        chunk_meta = ctx.attn_backend.chunked_prefill_metadata
        prefix_lens = getattr(chunk_meta, "extend_prefix_lens_cpu", None)
        if prefix_lens is None:
            prefix_lens = chunk_meta.extend_prefix_lens
        prefix_lens_cpu = torch.as_tensor(
            prefix_lens[: ctx.num_extends], dtype=torch.int64, device="cpu"
        )
        extend_lens_cpu = torch.as_tensor(
            chunk_meta.extend_seq_lens_cpu[: ctx.num_extends],
            dtype=torch.int64,
            device="cpu",
        )
        if extend_lens_cpu.numel() == 0:
            return None
        metadata_tokens = int(extend_lens_cpu.sum().item())
        if metadata_tokens != num_prefill_tokens:
            raise RuntimeError(
                "GLM DSA prefill token count mismatch: "
                f"metadata={metadata_tokens}, tokens={num_prefill_tokens}"
            )
        if chunk_meta.page_table is None:
            raise RuntimeError(
                "GLM DSA sparse prefill requires the chunked-prefill block tables"
            )

        device = indexer_output.query.device
        seq_lens_cpu = prefix_lens_cpu + extend_lens_cpu
        max_seq_len = int(seq_lens_cpu.max().item())
        req_ids_cpu = torch.arange(seq_lens_cpu.numel(), dtype=torch.int64)
        token_req_cpu = torch.repeat_interleave(
            req_ids_cpu,
            extend_lens_cpu,
            output_size=num_prefill_tokens,
        )
        extend_cu_cpu = torch.zeros(extend_lens_cpu.numel() + 1, dtype=torch.int64)
        torch.cumsum(extend_lens_cpu, dim=0, out=extend_cu_cpu[1:])
        token_offsets_cpu = torch.arange(num_prefill_tokens, dtype=torch.int64)
        token_offsets_cpu -= extend_cu_cpu.index_select(0, token_req_cpu)
        candidate_lens_cpu = (
            prefix_lens_cpu.index_select(0, token_req_cpu) + token_offsets_cpu + 1
        )
        seq_cu_cpu = torch.zeros(seq_lens_cpu.numel() + 1, dtype=torch.int64)
        torch.cumsum(seq_lens_cpu, dim=0, out=seq_cu_cpu[1:])
        row_starts_cpu = seq_cu_cpu.index_select(0, token_req_cpu)
        row_ends_cpu = row_starts_cpu + candidate_lens_cpu
        seq_lens, row_starts, row_ends, kv_seq_lens, row_requests = _int32_to_device(
            (
                seq_lens_cpu,
                row_starts_cpu,
                row_ends_cpu,
                candidate_lens_cpu,
                token_req_cpu,
            ),
            device,
        )
        page_size = ctx.token_to_kv_pool.index_k_page_size
        max_pages = (max_seq_len + page_size - 1) // page_size
        page_table = chunk_meta.page_table[:, :max_pages].to(
            device=device,
            dtype=torch.int32,
        )
        if history is not None:
            kv_workspace_slots = history.slots
        else:
            kv_workspace_slots = build_prefill_kv_workspace_slots(
                page_table=page_table,
                seq_lens=seq_lens,
                max_seq_len=max_seq_len,
                page_size=page_size,
                device=device,
                num_tokens=int(seq_lens_cpu.sum().item()),
            )

        return self._compute_prefill_topk_indices_portable(
            indexer_output=indexer_output,
            ctx=ctx,
            placement=placement,
            history=history,
            page_table=page_table,
            kv_workspace_slots=kv_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu,
            kv_seq_lens=kv_seq_lens,
            max_seq_len=max_seq_len,
            num_prefill_tokens=num_prefill_tokens,
            topk=self.index_topk,
            dcp_index=None,
            row_requests=row_requests,
        )

    def _split_prefill_index_queries(self, rows: int) -> bool:
        return (
            self.prefill_topk_tp_split
            and self.mapping.attn.tp_size > 1
            and rows >= _PREFILL_TOPK_TP_SPLIT_MIN_ROWS
        )

    def _select_prefill_topk_rows(
        self,
        *,
        q: torch.Tensor,
        weights: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        max_logits_bytes: int,
        topk: int,
        query_proj: Callable[[torch.Tensor], torch.Tensor] | None = None,
        index_k_format: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill top-k over the whole index-K plane, rows split over TP.

        Without the split (or with too few rows to pay for the gather) every
        rank selects for every row. With it, rank ``r`` selects for rows
        ``[r * per_rank, (r + 1) * per_rank)`` and the ranks all-gather the
        ``[rows, topk]`` request-relative positions and the per-row lengths.
        A visible history of at most 65535 tokens fits unsigned 16-bit
        positions with 0xFFFF reserved for empty entries.
        With ``query_proj`` set, ``q`` holds its input rows and each rank
        projects (and, see :meth:`_scorer_index_query`, quantizes) only the
        rows it selects for. When no row has more than ``topk`` candidates,
        every rank selects all of them by position without scoring.
        """
        # The host lengths are equal on every rank, so all skip the gather together.
        max_visible_keys = int(candidate_lens_cpu.max()) if len(q) else 0
        if max_visible_keys <= topk:
            return _select_every_candidate(row_starts, row_ends, topk)

        def select(rows: slice, out=None, lens_out=None):
            return self._score_prefill_topk_rows(
                max_visible_keys=max_visible_keys,
                query=q[rows] if query_proj is None else query_proj(q[rows]),
                weights=weights[rows],
                kv_workspace_slots=kv_workspace_slots,
                row_starts=row_starts[rows],
                row_ends=row_ends[rows],
                candidate_lens_cpu=candidate_lens_cpu[rows],
                index_k_cache=index_k_cache,
                page_size=page_size,
                max_logits_bytes=max_logits_bytes,
                topk=topk,
                index_k_format=index_k_format,
                out=out,
                lens_out=lens_out,
            )

        num_rows = q.shape[0]
        tp_size = self.mapping.attn.tp_size
        if not self._split_prefill_index_queries(num_rows):
            return select(slice(0, num_rows))
        # 16-row slices stay 64-byte aligned, so Triton never recompiles during serving.
        per_rank = -(-num_rows // (tp_size * _PREFILL_TOPK_ROW_ALIGN)) * (
            _PREFILL_TOPK_ROW_ALIGN
        )
        begin = min(num_rows, self.mapping.attn.tp_rank * per_rank)
        end = min(num_rows, begin + per_rank)
        gather_dtype = torch.int16 if max_visible_keys <= 0xFFFF else torch.int32
        local = torch.empty((per_rank, topk), dtype=torch.int32, device=q.device)
        local_lens = torch.zeros((per_rank,), dtype=torch.int32, device=q.device)
        if end > begin:
            select(
                slice(begin, end),
                out=local[: end - begin],
                lens_out=local_lens[: end - begin],
            )
        gathered, gathered_lens = self._gather_prefill_topk_rows(
            local, local_lens, gather_dtype
        )
        return gathered[:num_rows], gathered_lens[:num_rows]

    def warmup_prefill_index_topk(
        self,
        pool: DSATokenToKVPool,
        *,
        activation_dtype: torch.dtype,
        placement: CachePlacement | None,
    ) -> None:
        """Compile, under kernel warmup, the index top-k of a prefill row with
        more than ``index_topk`` candidates.

        The startup's extends never exceed ``index_topk`` candidates a row,
        which select every candidate without scoring, so the prefill top-k's
        selection plans, and under KVP the candidate scoring's JIT kernels,
        would otherwise compile in the first longer served prompt. One scratch
        row scores ``index_topk + 1`` candidates of the null page through the
        scorers a served prefill calls; the leaves compile every plan they
        can pick under kernel warmup. Under KVP the row's pages are planned
        at an owned width and its candidates merged as ``placement``'s group
        would merge them, without the exchange.
        """
        index_k_cache = pool.get_index_k_buffer(self.attn_mqa.layer_id)
        page_size = pool.index_k_page_size
        index_k_format = pool.index_k_format
        heads = self.indexer.index_n_heads
        head_dim = self.indexer.index_head_dim
        keys = self.index_topk + 1
        device = index_k_cache.device
        query = torch.zeros((1, heads, head_dim), dtype=activation_dtype, device=device)
        # The indexer's head weights are a strided view of its key projection.
        weights = torch.zeros(
            (1, head_dim + heads),
            dtype=self.index_weights_dtype or activation_dtype,
            device=device,
        )[:, head_dim:]
        candidate_lens_cpu = torch.full((1,), keys, dtype=torch.int32)
        self._score_prefill_topk_rows(
            query=query,
            max_visible_keys=keys,
            weights=weights,
            kv_workspace_slots=torch.zeros(keys, dtype=torch.int64, device=device),
            row_starts=torch.zeros(1, dtype=torch.int32, device=device),
            row_ends=candidate_lens_cpu.to(device),
            candidate_lens_cpu=candidate_lens_cpu,
            index_k_cache=index_k_cache,
            page_size=page_size,
            max_logits_bytes=None,
            topk=self.index_topk,
            index_k_format=index_k_format,
            out=None,
            lens_out=None,
        )
        if placement is None:
            return
        q, q_scales, weights, softmax_scale = self._scorer_index_query_and_weights(
            query, weights, index_k_cache
        )
        table = torch.zeros(
            (1, -(-keys // page_size)), dtype=torch.int32, device=device
        )
        requests = torch.zeros(1, dtype=torch.int32, device=device)
        causal_lens = candidate_lens_cpu.to(device)
        # A prefill plans its owned-width pages, which records each row's overflow.
        pages = plan_dsa_index_candidates(
            q,
            weights,
            index_k_cache,
            table,
            requests,
            causal_lens,
            query_group_size=None,
            columns=table.shape[1],
            page_size=page_size,
            index_k_format=index_k_format,
            logits_dtype=self.indexer_logits_dtype,
        )
        offsets, scores = dsa_index_candidates(
            q,
            weights,
            index_k_cache,
            table,
            requests,
            causal_lens,
            page_size=page_size,
            topk=self.index_topk,
            softmax_scale=softmax_scale,
            initial_tokens=0,
            local_tokens=0,
            solution=None,
            pages=pages,
            q_scales=q_scales,
            index_k_format=index_k_format,
            logits_dtype=self.indexer_logits_dtype,
        )
        warmup_index_candidate_merge(
            offsets, scores, topk=self.index_topk, degree=len(placement.group)
        )

    def _score_prefill_topk_rows(
        self,
        *,
        query: torch.Tensor,
        max_visible_keys: int,
        weights: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        max_logits_bytes: int | None,
        topk: int,
        index_k_format: str | None,
        out: torch.Tensor | None,
        lens_out: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every row of the projected index ``query`` against the
        index-K plane and select its top-k, on this rank alone."""
        query, q_scales, row_weights, softmax_scale = (
            self._scorer_index_query_and_weights(query, weights, index_k_cache)
        )
        # Decide before row sharding so every share uses the same scorer.
        selective = (
            self.enable_prefill_throwaway
            and max_visible_keys >= PREFILL_THROWAWAY_MIN_KEYS
            and len(kv_workspace_slots) <= PREFILL_THROWAWAY_MAX_KEYS
        )
        return dsa_prefill_topk(
            query,
            row_weights,
            kv_workspace_slots,
            row_starts,
            row_ends,
            solution="flashinfer_throwaway" if selective else None,
            topk=topk,
            softmax_scale=softmax_scale,
            batch_invariant=False,
            index_k_cache=index_k_cache,
            page_size=page_size,
            q_scales=q_scales,
            max_logits_bytes=max_logits_bytes,
            candidate_lens_cpu=candidate_lens_cpu,
            slot_order=global_server_args_dict["dsa_slot_order"],
            out=out,
            lens_out=lens_out,
            index_k_format=index_k_format,
            logits_dtype=self.indexer_logits_dtype,
            required_features=self.indexer_topk_features,
        )

    def _gather_prefill_topk_rows(
        self, local: torch.Tensor, local_lens: torch.Tensor, gather_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-gather every rank's int32 selection rows (as ``gather_dtype``) and lengths."""
        tp_size = self.mapping.attn.tp_size
        per_rank = local.shape[0]
        gathered = torch.empty(
            (tp_size * per_rank, local.shape[1]),
            dtype=gather_dtype,
            device=local.device,
        )
        gathered_lens = torch.empty(
            (tp_size * per_rank,), dtype=torch.int32, device=local.device
        )
        group = self.mapping.attn.tp_group
        # The int32 -> int16 cast keeps the low 16 bits, so -1 stays 0xFFFF.
        local = local.to(gather_dtype)
        if gather_dtype == torch.int16:
            # NCCL has no int16; the gather copies bytes, so ship bf16 bit patterns.
            all_gather_single(
                gathered.view(torch.bfloat16), local.view(torch.bfloat16), group
            )
        else:
            all_gather_single(gathered, local, group)
        all_gather_single(gathered_lens, local_lens, group)
        return gathered, gathered_lens

    def _compute_prefill_topk_indices_portable(
        self,
        *,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        placement: CachePlacement | None,
        history: HistoryPrefillPlan | None,
        page_table: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        kv_seq_lens: torch.Tensor,
        max_seq_len: int,
        num_prefill_tokens: int,
        topk: int,
        dcp_index: DCPIndexMetadata | None,
        row_requests: torch.Tensor,
    ) -> GlmDsaPrefillTopK:
        """Prefill top-k of the round's rows. ``dcp_index`` is this forward's
        previous indexer layer's DCP index metadata, or ``None``."""
        q = indexer_output.query[:num_prefill_tokens].contiguous()
        # Raw BF16 weights view (may be column-split and noncompact); the top-k
        # scorer consumes the row/head strides and upcasts weights in-kernel.
        weights = indexer_output.weights[:num_prefill_tokens]

        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn_mqa.layer_id)

        max_logits_bytes = _indexer_extend_max_logits_bytes()
        slot_page_size = ctx.token_to_kv_pool.index_k_page_size
        if self.enable_prefill_throwaway:
            warmup_dsa_prefill_topk(
                q.device,
                self.indexer_logits_dtype,
                ctx.token_to_kv_pool.index_k_format,
                page_size=slot_page_size,
            )
        owned_index = None
        if history is not None:
            topk_slots, topk_lens = self._select_history_prefill_topk_slots(
                ctx,
                history,
                q=q,
                weights=weights,
                row_starts=row_starts,
                row_ends=row_ends,
                row_requests=row_requests,
                candidate_lens_cpu=candidate_lens_cpu,
                max_logits_bytes=max_logits_bytes,
                topk=topk,
                query_proj=indexer_output.query_proj,
            )
        elif placement is not None:
            if indexer_output.query_proj is not None:
                q = indexer_output.query_proj(q)
            q, q_scales, weights, softmax_scale = self._scorer_index_query_and_weights(
                q, weights, index_k_cache
            )
            # Every rank uses the same row count and page bound for its collectives.
            row_owner = q.shape[0] >= _KVP_PREFILL_ROW_OWNER_MIN_ROWS
            columns = ctx.attn_backend.prefill_index_columns()
            if (
                dcp_index is None
                or dcp_index.placement != placement
                or dcp_index.page_table is not page_table
                or dcp_index.query_requests.shape[0] != q.shape[0]
            ):
                dcp_index = build_dcp_index_metadata(
                    q,
                    weights,
                    index_k_cache,
                    page_table,
                    row_requests,
                    kv_seq_lens,
                    placement=placement,
                    page_size=slot_page_size,
                    query_group_size=None,
                    columns=columns,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                    logits_dtype=self.indexer_logits_dtype,
                )
            # Only the owned-width path retains metadata across prefill layers.
            if columns is not None:
                owned_index = dcp_index
            positions, topk_lens = select_dsa_topk(
                q,
                weights,
                index_k_cache,
                dcp_index,
                page_size=slot_page_size,
                topk=topk,
                softmax_scale=softmax_scale,
                initial_tokens=0,
                local_tokens=0,
                max_logits_bytes=max_logits_bytes,
                row_owner=row_owner,
                q_scales=q_scales,
            )
        else:
            with observe_prefill_requests(
                self,
                keys=slice(0, len(kv_workspace_slots)),
                rows_sharded=False,
                rows=len(q),
            ):
                positions, topk_lens = self._select_prefill_topk_rows(
                    q=q,
                    weights=weights,
                    kv_workspace_slots=kv_workspace_slots,
                    row_starts=row_starts.to(torch.int32).contiguous(),
                    row_ends=row_ends.to(torch.int32).contiguous(),
                    candidate_lens_cpu=candidate_lens_cpu,
                    index_k_cache=index_k_cache,
                    page_size=slot_page_size,
                    max_logits_bytes=max_logits_bytes,
                    topk=topk,
                    query_proj=indexer_output.query_proj,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                )
        if history is None:
            topk_slots = prefill_topk_to_global_slots(
                positions=positions,
                kv_workspace_slots=kv_workspace_slots,
                row_starts=row_starts,
                page_table=page_table,
                page_size=slot_page_size,
                row_requests=row_requests,
            )
        return GlmDsaPrefillTopK(
            topk_lens=topk_lens,
            page_table=page_table,
            kv_seq_lens=kv_seq_lens,
            max_seq_len=max_seq_len,
            kv_workspace_slots=kv_workspace_slots,
            topk_slots=topk_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu,
            dcp_index=owned_index,
            row_requests=row_requests,
        )

    def _select_history_prefill_topk_slots(
        self,
        ctx: ForwardContext,
        plan: HistoryPrefillPlan,
        *,
        q: torch.Tensor,
        weights: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        row_requests: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        max_logits_bytes: int,
        topk: int,
        query_proj: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill top-k over KVP pages gathered per request group from their
        owners, scored as an unsharded cache's plane through ``plan``'s slot
        map (:meth:`_select_prefill_topk_rows`)."""
        backend = ctx.attn_backend
        pool = ctx.token_to_kv_pool
        row_starts = row_starts.to(torch.int32).contiguous()
        row_ends = row_ends.to(torch.int32).contiguous()
        slots = torch.empty(
            (plan.rows.numel(), topk), dtype=torch.int32, device=q.device
        )
        lens = []
        offset = 0
        for group in plan.groups:
            # Every rank joins every group's gather.
            plane = backend.gather_history_index_k_pages(
                self.attn_mqa.layer_id, pool, group
            )
            rows = group.rows
            # Page numbering restarts in each gather. Only this group's slots address its plane.
            group_slots = plan.slots[group.keys]
            starts, ends = row_starts[rows], row_ends[rows]
            if group.keys.start:
                starts, ends = starts - group.keys.start, ends - group.keys.start
            with observe_prefill_requests(
                self,
                keys=group.keys,
                rows_sharded=plan.rows_sharded,
                rows=len(starts),
            ):
                if plan.rows_sharded:
                    selected, selected_lens = self._select_row_share_topk(
                        group,
                        q=q,
                        weights=weights,
                        kv_workspace_slots=group_slots,
                        row_starts=starts,
                        row_ends=ends,
                        candidate_lens_cpu=candidate_lens_cpu,
                        index_k_cache=plane,
                        page_size=pool.index_k_page_size,
                        max_logits_bytes=max_logits_bytes,
                        topk=topk,
                        query_proj=query_proj,
                        index_k_format=pool.index_k_format,
                    )
                else:
                    selected, selected_lens = self._select_prefill_topk_rows(
                        q=q[rows],
                        weights=weights[rows],
                        kv_workspace_slots=group_slots,
                        row_starts=starts,
                        row_ends=ends,
                        candidate_lens_cpu=candidate_lens_cpu[rows],
                        index_k_cache=plane,
                        page_size=pool.index_k_page_size,
                        max_logits_bytes=max_logits_bytes,
                        topk=topk,
                        query_proj=query_proj,
                        index_k_format=pool.index_k_format,
                    )
            # Map before combining groups: their positions may use different
            # widths, and promoting an unsigned int16 position would sign-extend it.
            end = offset + selected.shape[0]
            prefill_topk_to_global_slots(
                positions=selected,
                kv_workspace_slots=plan.slots,
                row_starts=row_starts[rows],
                page_table=plan.page_table,
                page_size=plan.page_size,
                row_requests=row_requests[rows],
                out=slots[offset:end],
            )
            offset = end
            lens.append(selected_lens)
        return slots, lens[0] if len(lens) == 1 else torch.cat(lens)

    def _select_row_share_topk(
        self,
        group: HistoryPrefillGroup,
        *,
        q: torch.Tensor,
        weights: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        max_logits_bytes: int,
        topk: int,
        query_proj: Callable[[torch.Tensor], torch.Tensor] | None,
        index_k_format: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k of this rank's share of a row-sharded group (``group.rows``).

        Bounds cover only this rank’s rows in the group-local key range.
        The shares already split the rows over the group, so no TP row split
        or gather follows, and ranks may skip the scoring independently. Every
        rank projects ``group.row_width`` rows, the widest share, so the
        projection runs (and is tuned) at one shape across the group; a group
        no row of which has more than ``topk`` candidates skips it on every
        rank.
        """
        rows = group.rows
        # The host lengths are equal on every rank, so all skip the projection together.
        max_visible_keys = int(candidate_lens_cpu[group.query].max())
        if max_visible_keys <= topk:
            return _select_every_candidate(row_starts, row_ends, topk)
        start = min(rows.start, q.shape[0] - group.row_width)
        window = q[start : start + group.row_width]
        query = window if query_proj is None else query_proj(window)
        query = query[rows.start - start : rows.stop - start]
        if query.shape[0] == 0 or int(candidate_lens_cpu[rows].max()) <= topk:
            return _select_every_candidate(row_starts, row_ends, topk)
        return self._score_prefill_topk_rows(
            max_visible_keys=max_visible_keys,
            query=query,
            weights=weights[rows],
            kv_workspace_slots=kv_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu[rows],
            index_k_cache=index_k_cache,
            page_size=page_size,
            max_logits_bytes=max_logits_bytes,
            topk=topk,
            index_k_format=index_k_format,
            out=None,
            lens_out=None,
        )

    def _index_launch_prologue(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
    ) -> tuple[torch.Tensor, dict, bool] | None:
        """``forward_absorb_qkv_proj``'s prologue as a write the index-K
        launch makes: the attention query it fills, the launch's
        ``mla_rope`` / ``mla_absorb`` arguments, and whether the query is
        absorbed by the time the launch has run; None where the prologue runs
        on its own (an exchange, a query shard, RoPE, or another prologue
        solution).

        The rows use NoPE. With KVP only the owner writes each latent
        row, via ``cache.write_mask``. The prologue is the unrotated
        ``apply_rope_mla_set_kv_buffer_triton`` call. The launch also absorbs
        the query where ``mla_query_absorb_folds`` holds; otherwise an FP8
        cache's query is absorbed here first, and a native one afterwards by
        :meth:`absorb_query`.
        """
        mqa = self.attn_mqa
        num_tokens = q.shape[0]
        if (
            num_tokens == 0
            or mqa.rotary_emb is not None
            or self.head_tp_exchanges(ctx)
            or ctx.query_shard is not None
        ):
            return None
        cache = mqa._local_target(out_cache_loc[:num_tokens], ctx)
        if not isinstance(cache, LatentKVCache) or cache.format not in (
            KVCacheFormat.NATIVE,
            KVCacheFormat.FP8,
        ):
            return None
        kernel = mla_prologue_kernel(
            q.dtype,
            num_tokens,
            self.num_local_heads,
            expanded=None,
            rotary=None,
            cache=cache,
            solution=None,
            override=None,
        )
        if kernel != "triton_mla_prologue":
            return None
        rank = self.kv_lora_rank
        fp8 = cache.format is KVCacheFormat.FP8
        q_nope, q_pe = q.view(-1, self.num_local_heads, self.qk_head_dim).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        shape = (num_tokens, self.num_local_heads, rank + self.qk_rope_head_dim)
        projected = None
        if fp8 and self.absorption_kernel_plan is None:
            weight = self.w_kc.transpose(1, 2)
            projection = select_mla_query_fp8_kernel(q, weight, self.qk_rope_head_dim)
            if projection is not None:
                projected = projection(q, weight, self.qk_rope_head_dim)
        if projected is None:
            query = torch.empty(
                shape, dtype=torch.float8_e4m3fn if fp8 else q.dtype, device=q.device
            )
        else:
            query, q_pe = projected
        mla_absorb = None
        if projected is not None:
            prologue_query = query
            nope_source, rope_out = None, query[..., rank:]
        elif self.absorption_kernel_plan is None and mla_query_absorb_folds(
            q_nope, self.w_kc
        ):
            # The check reads the layout of the BF16 query mla_prologue takes,
            # which this launch never materializes.
            prologue_query = torch.empty(shape, dtype=q.dtype, device="meta")
            mla_absorb = (q_nope, self.w_kc, query[..., :rank])
            nope_source, rope_out = None, query[..., rank:]
        elif fp8:
            prologue_query, q_pe = self.absorb_query(q, None)
            nope_source, rope_out = prologue_query[..., :rank], query
        else:
            prologue_query = query
            nope_source, rope_out = None, query[..., rank:]
        check_mla_request(prologue_query, q_pe, latent_cache, None, None, cache)
        latent = latent_cache.unsqueeze(1)
        launch = mla_rope_set_kv_buffer_args(
            # NoPE never reads positions; the launch only takes their length.
            positions=cache.slots,
            q_rope=q_pe,
            k_rope=latent[..., rank:],
            cos_sin_cache=None,
            is_neox=False,
            fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
                k_nope=latent[..., :rank],
                kv_buffer=cache.kv_cache.squeeze(-2),
                cache_loc=cache.slots,
                q_nope=nope_source,
                sanitize=cache.sanitize,
                write_mask=cache.write_mask,
            ),
            q_rope_out=rope_out,
        )
        write = {"mla_rope": launch, "mla_absorb": mla_absorb}
        return query, write, fp8 or mla_absorb is not None

    def _absorbing_prologue(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
    ) -> torch.Tensor | None:
        """``forward_absorb_qkv_proj`` of a decode round's or prefill
        chunk's own rows through ``mla_absorb_prologue``: the query
        absorption, written straight into the attention query, then
        ``triton_mla_prologue``'s RoPE and latent write, whose bytes it
        keeps. None where the rows take the separate launches: an exchange or
        a query shard, bitwise numerics (an ``absorption_kernel_plan``),
        another prologue solution, or rows ``mla_absorb_prologue_folds``
        refuses.
        """
        mqa = self.attn_mqa
        num_tokens = q.shape[0]
        if (
            num_tokens == 0
            or self.absorption_kernel_plan is not None
            or self.head_tp_exchanges(ctx)
            or ctx.query_shard is not None
        ):
            return None
        cache = mqa._local_target(out_cache_loc[:num_tokens], ctx)
        if not isinstance(cache, LatentKVCache) or cache.format not in (
            KVCacheFormat.NATIVE,
            KVCacheFormat.FP8,
        ):
            return None
        rotary = None if mqa.rotary_emb is None else mqa.rotary_emb.as_rotary(positions)
        if rotary is not None and rotary.mrope is not None:
            return None
        kernel = mla_prologue_kernel(
            q.dtype,
            num_tokens,
            self.num_local_heads,
            expanded=None,
            rotary=rotary,
            cache=cache,
            solution=None,
            override=None,
        )
        q_nope, q_pe = q.view(-1, self.num_local_heads, self.qk_head_dim).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        if kernel != "triton_mla_prologue" or not mla_absorb_prologue_folds(
            q_nope,
            self.w_kc,
            rotary=rotary is not None,
            solution=None,
            override=None,
        ):
            return None
        rank = self.kv_lora_rank
        shape = (num_tokens, self.num_local_heads, rank + self.qk_rope_head_dim)
        fp8 = cache.format is KVCacheFormat.FP8
        query = torch.empty(
            shape, dtype=torch.float8_e4m3fn if fp8 else q.dtype, device=q.device
        )
        # The check reads the layout of the BF16 query the prologue takes,
        # which this launch never materializes.
        check_mla_request(
            torch.empty(shape, dtype=q.dtype, device="meta"),
            q_pe,
            latent_cache,
            None,
            rotary,
            cache,
        )
        latent = latent_cache.unsqueeze(1)
        launch = mla_rope_set_kv_buffer_args(
            # NoPE never reads positions; the launch only takes their length.
            positions=cache.slots if rotary is None else rotary.positions,
            q_rope=q_pe,
            k_rope=latent[..., rank:],
            cos_sin_cache=None if rotary is None else rotary.cos_sin_cache,
            is_neox=rotary is not None and rotary.style is RopeStyle.NEOX,
            fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
                k_nope=latent[..., :rank],
                kv_buffer=cache.kv_cache.squeeze(-2),
                cache_loc=cache.slots,
                q_nope=None,
                sanitize=cache.sanitize,
                write_mask=cache.write_mask,
            ),
            q_rope_out=query[..., rank:],
        )
        mla_absorb_prologue(
            launch,
            q_nope,
            self.w_kc,
            query[..., :rank],
            solution=None,
            override=None,
        )
        return query

    def forward_dsa_core(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        q_norm: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        output_gate: torch.Tensor | None = None,
        projected_q: torch.Tensor | None = None,
        index_query: torch.Tensor | None = None,
        index_key_weights: torch.Tensor | None = None,
        written_index_query: (
            tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None
        ) = None,
        q_norm_fp8: GroupFp8Rows | None = None,
        output_fp8: GroupFp8Rows | None = None,
    ) -> torch.Tensor:
        """DSA sparse MLA after the a-projections.

        It runs the indexer and its index-K write, the shared prefill/decode
        top-k, then the sparse prefill and decode cores over the round's rows.

        Args:
            positions: ``[T]`` token positions.
            hidden_states: ``[T, hidden]`` attention input (the indexer's
                ``wk`` / ``weights_proj`` input).
            q_norm: ``[T, q_lora_rank]`` normalized q latent (the indexer's
                ``wq_b`` input and the ``q_b_proj`` input).
            latent_cache: ``[T, kv_lora_rank + qk_rope_head_dim]`` latent rows,
                the latent part already normalized.
            ctx: The forward context; ``ctx.attn_backend`` is the DSA router.
            comm_manager: The layer's attention communication.
            output_gate: Optional raw ``[T, num_local_heads * v_head_dim]``
                sigmoid gate the value projection applies.
            projected_q: Optional ``q_b_proj(q_norm)`` rows a caller projected
                ahead; None projects them here.
            index_query: Optional ``[T, index_heads, index_head_dim]`` index
                query a caller projected ahead; None leaves the indexer's.
            index_key_weights: Optional ``[T, index_head_dim + index_heads]``
                pre-norm index keys then head weights a caller projected
                ahead from the attention input, unit inner stride; the
                indexer then skips its own projection of ``hidden_states``.
                None projects them in the indexer.
            written_index_query: Optional decode-round quantized index query
                triple ``(q_quant, q_scales, folded_weights)`` from a launch
                that also wrote the round's index keys: E4M3 queries, ``None``
                scales, and folded weights in the logits dtype under
                ``index_k_write_quantizes_query``, or MXFP4 codes, int32 UE8M0
                scale words, and folded weights under ``index_query_mxfp4``.
                The core then skips its index-K write. Every row must decode,
                and the keys must be the caller's ``index_key_weights``. Under
                KV placement the launch wrote only this rank's keys; an FP8
                KV-parallel top-k scores the written query where its
                candidates take folded scales
                (``dsa_decode_index_candidates_take_folded_fp8``) and
                quantizes its own otherwise. None writes the keys here.
            q_norm_fp8: ``q_norm`` as its producer quantized it
                (``takes_group_fp8_rows`` of ``q_b_proj``), or None; ``q_b_proj``
                and the indexer's ``wq_b`` then skip their quantization.
            output_fp8: Buffers for the returned rows quantized per 128
                columns (``GroupFp8Rows``), for ``o_proj``: the prefill rows'
                value projection and a decode round's write them, and a
                padded replay zeroes their padding rows. None leaves them to
                ``o_proj``.

        Returns:
            ``[T, num_local_heads * v_head_dim]`` attention output before
            ``o_proj`` (gated when ``output_gate`` is given).
        """
        if written_index_query is not None and (
            ctx.num_extends > 0
            or not (self.index_k_write_quantizes_query or self.index_query_mxfp4)
            or index_key_weights is None
        ):
            raise ValueError(
                "a written index query serves decode rounds whose index-K write "
                "quantizes the query (index_k_write_quantizes_query or "
                "index_query_mxfp4) over the keys the caller projected "
                "(index_key_weights)"
            )
        decode_metadata = getattr(ctx.attn_backend, "forward_decode_metadata", None)
        num_attn_tokens = int(q_norm.shape[0])
        # Narrow padded-replay inputs to live rows; _land_in restores the bucket shape.
        valid_rows = current_valid_rows()
        if valid_rows is not None and valid_rows < num_attn_tokens:
            if written_index_query is not None:
                raise RuntimeError("a written index query cannot be narrowed")
            if not isinstance(positions, torch.Tensor) or positions.dim() != 1:
                raise RuntimeError("padded DSA replay expects 1-D positions")
            if comm_manager.needs_pre_attn_all_gather():
                raise RuntimeError(
                    "padded DSA replay needs an identity pre-attention comm"
                )
            (
                positions,
                q_norm,
                latent_cache,
                output_gate,
                projected_q,
                index_query,
                index_key_weights,
            ) = slice_to_real_tokens(
                valid_rows,
                positions,
                q_norm,
                latent_cache,
                output_gate,
                projected_q,
                index_query,
                index_key_weights,
            )
            if q_norm_fp8 is not None:
                q_norm_fp8 = q_norm_fp8.head(valid_rows)
            if output_fp8 is not None:
                # o_proj reads every bucket row of these after the break, whose
                # tail scrub covers only the returned BF16 rows: zero the
                # padding rows' codes and scales, which nothing writes here.
                scrub_padding_tail(valid_rows, output_fp8.codes, output_fp8.scales)
                output_fp8 = output_fp8.head(valid_rows)
            num_attn_tokens = valid_rows
        decode_window = self._resolve_decode_window(
            ctx,
            decode_metadata,
            total_tokens=num_attn_tokens,
        )
        num_decode_tokens = decode_window.num_tokens
        num_prefill_tokens = decode_window.start
        decode_start = decode_window.start
        decode_end = decode_window.end

        # The round's KV write slots, by sub-mode: the extend span for the
        # prefill rows, the decode rows' verify window behind them. The
        # indexer's full-round index_k write consumes the concatenation
        # (an eager break; under a padded replay the rows were narrowed above).
        backend = ctx.attn_backend
        # The forward's shared top-k: an indexer layer publishes, "shared"
        # layers (and the MTP head reusing the target's) consume.
        shared_topk = backend.sparse_topk
        prefill_locs = (
            backend.write_locations(self.attn_mqa, ForwardMode.EXTEND)
            if num_prefill_tokens > 0
            else None
        )
        decode_locs = (
            backend.write_locations(self.attn_mqa, ForwardMode.DECODE)
            if num_decode_tokens > 0
            else None
        )
        if prefill_locs is not None and decode_locs is not None:
            out_cache_loc = torch.cat((prefill_locs, decode_locs))
        elif prefill_locs is not None:
            out_cache_loc = prefill_locs
        elif decode_locs is not None:
            out_cache_loc = decode_locs
        else:
            out_cache_loc = torch.empty(0, dtype=torch.int64, device=q_norm.device)
        if valid_rows is not None and out_cache_loc.numel() != num_attn_tokens:
            # Host metadata only, checked before the first cache write.
            raise RuntimeError(
                f"padded DSA replay: write span {out_cache_loc.numel()} "
                f"!= live rows {num_attn_tokens}"
            )

        should_compute_indexer = not self.skip_indexer_topk or (
            self.is_nextn
            and (
                (num_prefill_tokens > 0 and shared_topk.prefill is None)
                or (num_decode_tokens > 0 and shared_topk.decode is None)
            )
        )
        if written_index_query is not None and not should_compute_indexer:
            raise RuntimeError("a written index query needs the layer's own top-k")
        if should_compute_indexer:
            placement = backend.cache_placement(self.attn_mqa)
            if written_index_query is None:
                # Resolve on main before the fork so the latent and index-K
                # writers can read the same slots on different streams.
                index_slots, index_mask = resolve_write_slots(
                    out_cache_loc, placement, shared_topk
                )
        decode_ctx = None
        if num_decode_tokens > 0:
            decode_ctx = replace(
                ctx,
                bs=decode_window.num_reqs,
                num_extends=0,
                input_num_tokens=num_decode_tokens,
                forward_mode=ForwardMode.DECODE,
            )
        # An owned decode top-k's score gather can carry the absorbed query
        # to the sparse decode, which then skips its own gather.
        q = decode_query = query_rider = gathered_query = folded_prologue = None
        owned_decode = (
            should_compute_indexer
            and num_prefill_tokens == 0
            and decode_ctx is not None
            and self.owned_decode_topk
            and backend.takes_owned_decode_topk(self.attn_mqa)
        )
        # On one stream the index-K write can produce the absorbed query
        # before the owned top-k exchanges it. Keep the early gather for
        # a separate query stream, a partial span or an existing write.
        fold_query = (
            should_compute_indexer
            and self.index_query_mxfp4
            and decode_ctx is not None
            and projected_q is not None
            and decode_start == 0
            and decode_end == num_attn_tokens
            and self.decode_topk_fork.aux_stream is None
        )
        fold_owned_query = (
            owned_decode
            and fold_query
            and placement is not None
            and written_index_query is None
            and ctx.token_to_kv_pool.index_k_format == "mxfp4"
            and self._decode_query_rides_topk_merge(num_attn_tokens, decode_ctx)
        )
        if owned_decode and not fold_owned_query:
            q = projected_q
            if q is None and not self.dcp_gather_projects_query(
                q_norm[decode_start:decode_end], decode_ctx
            ):
                q = apply_on_rows(self.q_b_proj, q_norm, q_norm_fp8)
            # Absorbed on the fork's stream, beside the indexer on main.
            with self.decode_topk_fork.branch_after_main():
                gathered = self.dcp_gathered_decode_query(
                    None if q is None else q[decode_start:decode_end],
                    latent_cache[decode_start:decode_end],
                    decode_ctx,
                    decode_locs,
                    q_norm=q_norm[decode_start:decode_end],
                )
                if gathered is not None:
                    decode_query, gathered_query = gathered
                else:
                    if q is None:
                        q = apply_on_rows(self.q_b_proj, q_norm, q_norm_fp8)
                    decode_query = self.forward_absorb_qkv_proj(
                        q[decode_start:decode_end],
                        latent_cache[decode_start:decode_end],
                        positions[..., decode_start:decode_end],
                        decode_ctx,
                        decode_locs,
                    )
                    query_rider = backend.dcp_decode_query_rider(
                        self.attn_mqa, decode_query
                    )
                    if (
                        query_rider is not None
                        and self.decode_topk_fork.aux_stream is not None
                        and not owned_dsa_topk_takes_rider(
                            query_rider.shape[0],
                            topk=self.index_topk,
                            group=placement.group,
                            score_dtype=self.indexer_logits_dtype,
                            rider_bytes=query_rider.shape[1],
                        )
                    ):
                        # Joined before attention, so before the layer's junction.
                        gathered_query = query_rider.new_empty(
                            (len(placement.group), *query_rider.shape)
                        )
                        all_gather_single(
                            gathered_query.view(-1),
                            query_rider.view(-1),
                            placement.group,
                        )
                        query_rider = None
        if should_compute_indexer:
            if index_key_weights is None:
                hidden_states = comm_manager.pre_attn_comm(hidden_states, ctx)
                if valid_rows is not None:
                    (hidden_states,) = slice_to_real_tokens(
                        num_attn_tokens, hidden_states
                    )
                # The rotating write takes only fp8_scaled planes; a plugin's
                # bf16 plane keeps the indexer's own LayerNorm and RoPE.
                if (
                    self.index_k_write_rotates
                    and ctx.token_to_kv_pool.index_k_format == "fp8_scaled"
                ):
                    indexer_output = self.indexer.forward_unrotated(
                        hidden_states, q_norm, positions, q_norm_fp8
                    )
                else:
                    indexer_output = self.indexer(
                        hidden_states, q_norm, positions, q_norm_fp8
                    )
            else:
                indexer_output = self.indexer.from_key_weights(
                    q_norm, index_key_weights
                )
            if index_query is not None:
                indexer_output = replace(
                    indexer_output, query=index_query, query_proj=None
                )
            if written_index_query is not None:
                if num_prefill_tokens > 0:
                    raise RuntimeError("a written index query needs a decode round")
                indexer_output = replace(
                    indexer_output,
                    decode_topk_inputs=GlmDsaTopKInputs(
                        *written_index_query, softmax_scale=1.0
                    ),
                )
            elif (
                self.index_k_write_quantizes_query
                and num_prefill_tokens == 0
                and placement is None
                and decode_metadata._dsa_plan is not None
                and decode_metadata._dsa_plan.accepts_folded_fp8
            ):
                q_fp8, folded_weights = (
                    ctx.token_to_kv_pool.set_index_k_buffer_and_quantize_query(
                        self.attn_mqa.layer_id,
                        index_slots,
                        indexer_output.key,
                        write_mask=index_mask,
                        key_norm=indexer_output.key_norm,
                        query=indexer_output.query_rows(0, num_attn_tokens),
                        query_weights=indexer_output.weights,
                        weights_out=indexer_output.weights.new_empty(
                            indexer_output.weights.shape,
                            dtype=self.indexer_logits_dtype,
                        ),
                        softmax_scale=self.indexer.weights_softmax_scale,
                    )
                )
                indexer_output = replace(
                    indexer_output,
                    decode_topk_inputs=GlmDsaTopKInputs(
                        q=q_fp8,
                        q_scales=None,
                        weights=folded_weights,
                        softmax_scale=1.0,
                    ),
                )
            elif (
                self.index_query_mxfp4
                and num_prefill_tokens == 0
                and indexer_output.key_norm is not None
                and ctx.token_to_kv_pool.index_k_format == "mxfp4"
            ):
                # Folding the MLA prologue into the index-K write saves one
                # launch on a single stream, but when decode_topk_fork carries
                # an aux stream it would serialize query absorption ahead of
                # the forked top-k instead of overlapping them.
                if (
                    fold_query
                    and decode_query is None
                    and (placement is None or fold_owned_query)
                ):
                    folded_prologue = self._index_launch_prologue(
                        projected_q, latent_cache, decode_ctx, decode_locs
                    )
                query_weights = indexer_output.weights[:num_attn_tokens]
                folded_weights = torch.empty(
                    query_weights.shape,
                    device=query_weights.device,
                    dtype=self.indexer_logits_dtype,
                )
                packed = ctx.token_to_kv_pool.set_index_k_buffer_and_pack_query(
                    self.attn_mqa.layer_id,
                    index_slots,
                    indexer_output.key,
                    write_mask=index_mask,
                    key_norm=indexer_output.key_norm,
                    query=indexer_output.query_rows(0, num_attn_tokens),
                    query_weights=query_weights,
                    weights_out=folded_weights,
                    softmax_scale=self.indexer.weights_softmax_scale,
                    **({} if folded_prologue is None else folded_prologue[1]),
                )
                if (
                    fold_owned_query
                    and folded_prologue is not None
                    and folded_prologue[2]
                ):
                    decode_query = folded_prologue[0]
                    query_rider = backend.dcp_decode_query_rider(
                        self.attn_mqa, decode_query
                    )
                indexer_output = replace(
                    indexer_output,
                    decode_topk_inputs=GlmDsaTopKInputs(
                        *packed, weights=folded_weights, softmax_scale=1.0
                    ),
                )
            elif indexer_output.key_rope is not None:
                # The key LayerNorm and the key and query RoPE ride the write.
                if (
                    self._quantizes_fp8_index_query()
                    and num_prefill_tokens == 0
                    and placement is None
                ):
                    # The rotating writer returns per-head scales separately.
                    scaled_query = ctx.token_to_kv_pool.set_index_k_buffer_rotate_and_quantize_query(
                        self.attn_mqa.layer_id,
                        index_slots,
                        indexer_output.key,
                        write_mask=index_mask,
                        key_norm=indexer_output.key_norm,
                        rotary=indexer_output.key_rope,
                        query=indexer_output.query,
                    )
                    indexer_output = replace(
                        indexer_output,
                        decode_topk_inputs=GlmDsaTopKInputs(
                            *scaled_query,
                            weights=indexer_output.weights,
                            softmax_scale=self.indexer.weights_softmax_scale,
                        ),
                        key_norm=None,
                        key_rope=None,
                    )
                else:
                    rotated_query = (
                        ctx.token_to_kv_pool.set_index_k_buffer_and_rotate_query(
                            self.attn_mqa.layer_id,
                            index_slots,
                            indexer_output.key,
                            write_mask=index_mask,
                            key_norm=indexer_output.key_norm,
                            rotary=indexer_output.key_rope,
                            query=indexer_output.query,
                        )
                    )
                    indexer_output = replace(
                        indexer_output,
                        query=rotated_query,
                        key_norm=None,
                        key_rope=None,
                    )
            else:
                ctx.token_to_kv_pool.set_index_k_buffer(
                    self.attn_mqa.layer_id,
                    index_slots,
                    indexer_output.key,
                    write_mask=index_mask,
                    key_norm=indexer_output.key_norm,
                )
            if ctx.num_extends > 0:
                shared_topk.prefill = self._compute_prefill_topk_indices(
                    indexer_output,
                    ctx,
                    num_prefill_tokens,
                )
            if ctx.num_extends < ctx.bs:
                if decode_query is None:
                    # After the index-K write; joined before attention reads it.
                    with self.decode_topk_fork.branch_after_main():
                        decode_topk = self._compute_decode_topk_indices(
                            indexer_output, ctx, query_rider=None, rider_fork=None
                        )
                else:
                    # Owned selection can continue the gather on the absorption stream.
                    decode_topk = self._compute_decode_topk_indices(
                        indexer_output,
                        ctx,
                        query_rider=query_rider,
                        rider_fork=(
                            None if query_rider is None else self.decode_topk_fork
                        ),
                    )
                if decode_topk is not None and decode_topk.gathered_query is not None:
                    gathered_query = decode_topk.gathered_query
                    decode_topk = replace(decode_topk, gathered_query=None)
                elif decode_topk is None or decode_topk.owned_placement is None:
                    # A gathered query serves an owned top-k's decode only;
                    # any other gathers the local query heads itself.
                    gathered_query = None
                shared_topk.decode = decode_topk

        if q is None and decode_query is None:
            q = (
                apply_on_rows(self.q_b_proj, q_norm, q_norm_fp8)
                if projected_q is None
                else projected_q
            )
        attn_output = torch.empty(
            num_attn_tokens,
            self.num_local_heads * self.v_head_dim,
            dtype=q_norm.dtype,
            device=q_norm.device,
        )

        if ctx.num_extends > 0:
            prefill_ctx = replace(
                ctx,
                bs=ctx.num_extends,
                input_num_tokens=num_prefill_tokens,
                forward_mode=ForwardMode.EXTEND,
            )
            if shared_topk.prefill is None:
                raise RuntimeError(
                    "GLM DSA sparse prefill requires computed top-k indices."
                )
            self.forward_dsa_sparse_prefill(
                positions[..., :num_prefill_tokens],
                q[:num_prefill_tokens],
                latent_cache[:num_prefill_tokens],
                prefill_ctx,
                prefill_locs,
                attn_output[:num_prefill_tokens],
                prefill_topk=shared_topk.prefill,
                output_gate=(
                    None if output_gate is None else output_gate[:num_prefill_tokens]
                ),
                output_fp8=(
                    None if output_fp8 is None else output_fp8.head(num_prefill_tokens)
                ),
            )

        if num_decode_tokens > 0:
            if shared_topk.decode is None:
                raise RuntimeError(
                    "GLM DSA sparse decode requires computed top-k indices."
                )
            topk_owned = shared_topk.decode.owned_placement is not None
            if decode_query is None and folded_prologue is not None:
                decode_query, _, absorbed = folded_prologue
                if not absorbed:
                    self.absorb_query(
                        q.view(-1, self.num_local_heads, self.qk_head_dim)[
                            ..., : self.qk_nope_head_dim
                        ],
                        decode_query,
                    )
            elif decode_query is None:
                decode_query = self._absorbing_prologue(
                    q[decode_start:decode_end],
                    latent_cache[decode_start:decode_end],
                    positions[..., decode_start:decode_end],
                    decode_ctx,
                    decode_locs,
                )
            if decode_query is None:
                decode_query = self.forward_absorb_qkv_proj(
                    q[decode_start:decode_end],
                    latent_cache[decode_start:decode_end],
                    positions[..., decode_start:decode_end],
                    decode_ctx,
                    decode_locs,
                )
            self.decode_topk_fork.join()
            topk_indices, topk_lens = self._slice_decode_topk(
                shared_topk.decode,
                decode_start,
                decode_end,
                owned_placement=(
                    backend.cache_placement(self.attn_mqa)
                    if topk_owned and backend.takes_owned_decode_topk(self.attn_mqa)
                    else None
                ),
            )
            self.forward_absorb_attn_v_proj(
                decode_query,
                decode_ctx,
                attn_output[decode_start:decode_end],
                topk_indices=topk_indices,
                topk_lens=topk_lens,
                output_gate=(
                    None
                    if output_gate is None
                    else output_gate[decode_start:decode_end]
                ),
                topk_owned=topk_owned,
                gathered_query=gathered_query,
                output_fp8=(
                    None
                    if output_fp8 is None
                    else GroupFp8Rows(
                        output_fp8.codes[decode_start:decode_end],
                        output_fp8.scales[decode_start:decode_end],
                    )
                ),
            )

        return attn_output

    def forward_dsa_sparse_prefill(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        output: torch.Tensor,
        *,
        prefill_topk: DsaPrefillTopK,
        cache_num_tokens: int | None = None,
        output_gate: torch.Tensor | None = None,
        output_fp8: GroupFp8Rows | None = None,
    ) -> torch.Tensor:
        """The sparse prefill of an extend's rows into ``output``: the
        absorbing prologue (or the separate absorption and prologue), the
        sparse core and the value projection, which writes ``output_fp8``
        (``o_proj``'s E4M3 rows and scales) instead of ``output`` when given.
        """
        # A chunk that commits every row it runs takes the decode rounds'
        # absorbing prologue; a partial write keeps the separate launches.
        writes_every_row = cache_num_tokens in (None, q.shape[0])
        Q = (
            self._absorbing_prologue(q, latent_cache, positions, ctx, out_cache_loc)
            if writes_every_row
            else None
        )
        if Q is None:
            Q = self.forward_absorb_qkv_proj(
                q,
                latent_cache,
                positions,
                ctx,
                out_cache_loc,
                cache_num_tokens=cache_num_tokens,
            )
        if writes_every_row and ctx.query_shard is None and is_warming_up():
            # Startup's extends commit every row, while a padded or mixed
            # prefill commits only its leading rows (a query shard never
            # does); rewrite the same latent rows through that partial write
            # so its launches compile now.
            self.forward_absorb_qkv_proj(
                q,
                latent_cache,
                positions,
                ctx,
                out_cache_loc,
                cache_num_tokens=q.shape[0] - 1,
            )
        # The KVP group's value tail projects every source before it merges.
        if self.group_value_streams and not self.head_tp_exchanges(ctx):
            return ctx.attn_backend.forward_sparse_prefill(
                q=Q,
                layer=self.attn_mqa,
                token_to_kv_pool=ctx.token_to_kv_pool,
                kv_seq_lens=prefill_topk.kv_seq_lens,
                topk_slots=prefill_topk.topk_slots,
                topk_lens=prefill_topk.topk_lens,
                max_seq_len=prefill_topk.max_seq_len,
                value_projection=ValueProjection(
                    weight=self.owned_decode_value_weight(),
                    gate=output_gate,
                    out=output,
                    group_weight=self.group_value_weight,
                    fp8_out=None if output_fp8 is None else output_fp8.codes,
                    fp8_scales_out=None if output_fp8 is None else output_fp8.scales,
                ),
            )
        # The host's sparse core + value projection (``mla_project_value``
        # is this bmm on NVIDIA; the gluon kernel elsewhere).
        return self.sparse_prefill_attn_v_proj(
            Q,
            ctx,
            output,
            kv_seq_lens=prefill_topk.kv_seq_lens,
            topk_slots=prefill_topk.topk_slots,
            topk_lens=prefill_topk.topk_lens,
            max_seq_len=prefill_topk.max_seq_len,
            output_gate=output_gate,
            output_fp8=output_fp8,
        )

    def forward_absorb(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        output: torch.Tensor,
        topk_indices: torch.Tensor | None = None,
        topk_lens: torch.Tensor | None = None,
        output_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        Q = self.forward_absorb_qkv_proj(
            q,
            latent_cache,
            positions,
            ctx,
            out_cache_loc,
        )
        return self.forward_absorb_attn_v_proj(
            Q,
            ctx,
            output,
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            output_gate=output_gate,
        )

    def forward_absorb_attn_v_proj(
        self,
        Q,
        ctx: ForwardContext,
        output: torch.Tensor,
        topk_indices: torch.Tensor | None = None,
        topk_lens: torch.Tensor | None = None,
        output_gate: torch.Tensor | None = None,
        topk_owned: bool = False,
        gathered_query: torch.Tensor | None = None,
        output_fp8: GroupFp8Rows | None = None,
    ) -> torch.Tensor:
        """The decode attention and its value projection into ``output``.

        ``output_fp8``: buffers for ``output`` quantized per 128 columns
        (``GroupFp8Rows``, for ``o_proj``), filled by the merged projection's
        epilogue, or by the token-group quantizer after an unmerged one.
        """
        # Backends that neither take an owned top-k nor project decode values
        # keep their signature.
        owned = {"topk_owned": True} if topk_owned else {}
        if gathered_query is not None:
            owned["gathered_query"] = gathered_query
        value_weight = self.owned_decode_value_weight()
        if value_weight is not None and not (
            topk_owned
            # The KVP group's value tail projects every source before it merges.
            or self.group_value_streams
            or (
                topk_indices is not None
                and ctx.attn_backend.projects_decode_values(
                    self.attn_mqa,
                    tokens=Q.shape[0],
                    topk=topk_indices.shape[-1],
                    q_len_per_req=Q.shape[0] // max(ctx.bs, 1),
                    value_head_dim=value_weight.shape[2],
                    gated=output_gate is not None,
                )
            )
        ):
            value_weight = None
        if value_weight is not None:
            owned["value_projection"] = ValueProjection(
                weight=value_weight,
                gate=output_gate,
                out=output,
                group_weight=self.group_value_weight,
                fp8_out=None if output_fp8 is None else output_fp8.codes,
                fp8_scales_out=None if output_fp8 is None else output_fp8.scales,
            )
        attn_output = self.attn_mqa(
            Q,
            k=None,
            v=None,
            positions=None,
            ctx=ctx,
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            **owned,
        )
        if value_weight is not None:
            return output
        attn_output = attn_output.view(-1, self.num_local_heads, self.kv_lora_rank)
        self.project_latent_values(attn_output, output, output_gate)
        if output_fp8 is not None and output.shape[0] > 0:
            # The reciprocal form the merged projection's epilogue writes.
            fp8_group_quantize_into(output, output_fp8.codes, output_fp8.scales)
        return output

    def owned_decode_value_weight(self) -> torch.Tensor | None:
        """The ``w_vc`` a decode projects with as it merges, or None: an owned
        top-k's KVP combine, or a backend that ``projects_decode_values``.

        With a weight the merge projects (``ValueProjection``); without one the
        values project after it.
        """
        return None

    def refresh_group_value_weight(self) -> None:
        """Re-gather ``group_value_weight`` in place, where captured graphs
        read it, from a re-derived ``owned_decode_value_weight()``. Collective
        over the KVP group."""
        gather_group_value_weight(
            self.owned_decode_value_weight(),
            tuple(self.mapping.attn.kvp_group),
            self.group_value_weight,
        )

    def _decode_query_rides_topk_merge(self, rows: int, ctx: ForwardContext) -> bool:
        """Whether the index-K write can prepare the owned top-k's query."""
        return False

    def dcp_gather_projects_query(
        self, q_norm: torch.Tensor, ctx: ForwardContext
    ) -> bool:
        """Whether ``dcp_gathered_decode_query`` projects these decode rows'
        ``q_b_proj`` from ``q_norm`` itself, so the caller need not."""
        return False

    def dcp_gathered_decode_query(
        self,
        q: torch.Tensor | None,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        q_norm: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """An owned decode top-k's query, gathered in one launch: the
        absorption and latent prologue of ``forward_absorb_qkv_proj`` over
        these decode rows with every KVP rank's heads gathered as the score
        gather's rider would land them. ``q`` is None where
        ``dcp_gather_projects_query`` admitted the rows, which then project
        from ``q_norm``. Returns ``(decode_query, gathered_query)``, or None
        where the rows take the unfused path.
        """
        return None

    def project_latent_values(
        self,
        attn_output: torch.Tensor,
        output: torch.Tensor,
        gate: torch.Tensor | None,
    ) -> None:
        """``output = (attn_output @ w_vc) * sigmoid(gate)`` per local head.

        ``attn_output`` is ``[T, heads, kv_lora_rank]``; ``output`` and the
        optional raw ``gate`` are ``[T, heads * v_head_dim]``.
        """
        torch.bmm(
            attn_output.transpose(0, 1),
            self.w_vc,
            out=output.view(-1, self.num_local_heads, self.v_head_dim).transpose(0, 1),
        )
        if gate is not None:
            sigmoid_mul(output, gate)


class GlmMoeDsaAttention(GlmDsaSparseAttentionMixin, DeepseekV3AttentionMLA):
    _RAGGED_PREFILL_BACKENDS = ("trtllm_mla", "tokenspeed_mla", "dsa")
    rope_is_neox_style = False
    indexer_cls = GlmDsaIndexer

    def owned_decode_value_weight(self) -> torch.Tensor | None:
        """The absorbed ``w_vc``: a backend that ``projects_decode_values``
        merges the decode's key splits straight into the value projection
        (one launch for the split reduction and ``w_vc``), and an owned
        top-k's KVP combine projects as it merges."""
        return self.w_vc

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        rope_theta: float = 10000,
        rope_scaling: dict[str, Any] | None = None,
        max_position_embeddings: int = 8192,
        quant_config: QuantizationConfig | None = None,
        layer_id=None,
        prefix: str = "",
        reduce_attn_results=True,
        alt_stream: torch.cuda.Stream | None = None,
        skip_rope: bool = False,
        is_nextn: bool = False,
    ) -> None:
        rope_scaling = _glm_dsa_rope_scaling(rope_scaling)
        super().__init__(
            config=config,
            mapping=mapping,
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=prefix,
            reduce_attn_results=reduce_attn_results,
            alt_stream=alt_stream,
            skip_rope=skip_rope,
        )
        if q_lora_rank is None:
            raise ValueError("GLM DSA requires q_lora_rank.")
        # process_weights picks DeepGEMM only after converting FP8 block scales for it.
        self.q_a_layernorm = RMSNorm(q_lora_rank, eps=1e-6)
        self.kv_a_layernorm = RMSNorm(kv_lora_rank, eps=1e-6)
        self.fused_qk_layernorm = FusedRMSNorm(
            self.q_a_layernorm,
            self.kv_a_layernorm,
        )
        self.index_topk = config.index_topk
        self.indexer_logits_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[global_server_args_dict["indexer_logits_dtype"]]
        self.is_nextn = is_nextn
        # The indexer is replicated (ReplicatedLinear) and every rank holds the
        # whole index-K plane, so each attention-TP rank selects its share of
        # a prefill's rows and the ranks all-gather the selection: the
        # long-prefix prefill indexer's cost divides by the TP size.
        self.prefill_topk_tp_split = True
        # KVP decode selects each rank's share of the target's top-k as local
        # slots: only the target's own shared layers read it (same placement),
        # and the NextN head computes its first step's top-k itself
        # (compute_dsa_topk_first_step). The NextN keeps whole-group slots: a
        # mixed round hands its later steps prefill rows' global slots beside
        # the decode rows' (_prepare_dsa_topk_for_mtp_decode).
        self.owned_decode_topk = not is_nextn
        # NextN may reuse the prior draft's top-k; shared layers lack indexer weights.
        self.skip_indexer_topk = (
            True if is_nextn else glm_dsa_skip_indexer_topk(config, layer_id)
        )
        if self.skip_indexer_topk and not self.is_nextn:
            self.indexer = None
        else:
            self.indexer = self.indexer_cls(
                config=config,
                hidden_size=hidden_size,
                q_lora_rank=q_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                rope_theta=rope_theta,
                rope_scaling=rope_scaling,
                max_position_embeddings=max_position_embeddings,
                quant_config=quant_config,
                prefix=add_prefix("indexer", prefix),
            )
        # On an fp8_scaled plane, GLM's own, the key LayerNorm and the key
        # and query RoPE ride the index-K write's launch.
        self.index_k_write_rotates = self.indexer is not None
        # FP8 E4M3 index queries, as DeepSeek-V3.2's indexer quantizes its
        # query, where the platform registers both paged top-k scorers for
        # them; elsewhere the BF16 query goes to the top-k leaf, which may
        # quantize it itself (NVIDIA's do).
        self.index_query_fp8 = (
            self.indexer is not None
            and scorers_take_quantized_index_queries(
                index_heads=self.indexer.index_n_heads,
                head_dim=self.indexer.index_head_dim,
                topk=self.indexer.index_topk,
                index_k_format="fp8_scaled",
                logits_dtype=self.indexer_logits_dtype,
            )
        )
        self._decode_topk_indices_buffer: torch.Tensor | None = None
        self._decode_topk_lens_buffer: torch.Tensor | None = None
        self.decode_topk_fork = StreamFork(None)

    def input_takes_group_fp8_rows(self, rows: int) -> bool:
        """The fused q_a/kv_a projection takes the input norm's quantized rows
        where ``takes_group_fp8_rows`` selects producer quantization."""
        return takes_group_fp8_rows(self.fused_qkv_a_proj_with_mqa, rows)

    def project_dsa_input(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        block_scale: torch.Tensor | None = None,
        hidden_fp8: GroupFp8Rows | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, GroupFp8Rows | None]:
        """Project and normalize the shared DSA input for either loop visit."""
        if hidden_fp8 is not None and block_scale is not None:
            raise ValueError(
                "hidden_fp8 and block_scale are exclusive quantized inputs"
            )
        if hidden_fp8 is not None:
            qkv = self.fused_qkv_a_proj_with_mqa(
                hidden_fp8.codes, hidden_fp8.scales, torch.bfloat16
            )
        else:
            qkv = self.fused_qkv_a_proj_with_mqa(
                hidden_states,
                block_scale,
                torch.bfloat16,
            )
        # Drop the FP8 block-scale padding columns of the fused QKV-A output, if any.
        _qkv_width = self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
        if qkv.shape[-1] != _qkv_width:
            qkv = qkv[..., :_qkv_width]
        qkv = comm_manager.pre_attn_comm(qkv, ctx)

        q_a, latent_cache = qkv.split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            dim=-1,
        )
        kv_a = latent_cache[..., : self.kv_lora_rank]
        q_norm = torch.empty_like(q_a)
        # The q latent's norm quantizes it once for q_b_proj and wq_b.
        q_norm_fp8 = GroupFp8Rows.for_layer(self.q_b_proj, q_a.shape[0])
        if q_a.size(0) > 0:
            self.fused_qk_layernorm(
                input_q_a=q_a,
                input_kv_a=kv_a,
                output_q_a=q_norm,
                group_fp8_out_q_a=(
                    None
                    if q_norm_fp8 is None
                    else (q_norm_fp8.codes, q_norm_fp8.scales)
                ),
            )

        return q_norm, latent_cache, q_norm_fp8

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        block_scale: torch.Tensor | None = None,
        hidden_fp8: GroupFp8Rows | None = None,
    ) -> torch.Tensor:
        """Capture the token-shaped projections; run the DSA core at an eager break.

        ``hidden_fp8`` holds the input norm's quantized rows when the producer
        can supply them. The indexer still reads the BF16 rows.
        """
        if hidden_states.shape[0] == 0:
            return hidden_states
        q_norm, latent_cache, q_norm_fp8 = self.project_dsa_input(
            hidden_states, ctx, comm_manager, block_scale, hidden_fp8
        )

        # Token-shaped, so it may run before the eager break.
        projected_q = apply_on_rows(self.q_b_proj, q_norm, q_norm_fp8)
        # The value projection also quantizes o_proj's input.
        output_fp8 = self._output_group_fp8(q_norm.shape[0], q_norm.device)
        attn_output = self._sparse_attention(
            positions,
            hidden_states,
            q_norm,
            latent_cache,
            ctx,
            comm_manager,
            projected_q,
            q_norm_fp8,
            output_fp8,
        )
        if output_fp8 is not None:
            output_fp8 = output_fp8.head(attn_output.shape[0])
        if ctx.draft_narrowing is not None:
            attn_output = attn_output.index_select(0, ctx.gather_ids)
            if output_fp8 is not None:
                output_fp8 = GroupFp8Rows(
                    output_fp8.codes.index_select(0, ctx.gather_ids),
                    output_fp8.scales.index_select(0, ctx.gather_ids),
                )
        return self._project_output(attn_output, output_fp8)

    def select_from_front(
        self, front: Glm5IndexFrontOutputs, ctx: ForwardContext
    ) -> None:
        """The selection of a decode step after the layer's index front launch
        (``glm5_monokernel``), which wrote the rows' keys into both caches.
        Published as :meth:`forward_dsa_core` publishes its own."""
        indexer_output = GlmDsaIndexerOutput(
            query=front.index_query,
            key=None,
            weights=front.head_weights,
            decode_topk_inputs=GlmDsaTopKInputs(
                q=front.index_query,
                q_scales=front.index_scales,
                weights=front.head_weights,
                softmax_scale=self.indexer.weights_softmax_scale,
            ),
        )
        selection = self._compute_decode_topk_indices(indexer_output, ctx)
        if selection is None:
            raise RuntimeError("GLM DSA sparse decode requires computed top-k indices.")
        ctx.attn_backend.sparse_topk.decode = selection

    def selection_of_launch(
        self, rows: int, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, GlmDsaDecodeTopK]:
        """For a decode step of ``rows`` rows whose launch selects this layer's
        slots itself (``glm5_monokernel``): the keys of each request, its pages
        of the index keys, and the selection that the launch writes, published
        as :meth:`forward_dsa_core` publishes its own."""
        backend = ctx.attn_backend
        metadata = backend.forward_decode_metadata
        window = self._resolve_decode_window(ctx, metadata, total_tokens=rows)
        if window.start != 0 or ctx.num_extends:
            raise RuntimeError("an index select launch serves decode steps only")
        indices, lens = self._decode_topk_workspace(rows)
        selection = GlmDsaDecodeTopK(
            topk_indices=indices,
            topk_lens=lens,
            row_start=0,
            dcp_q_len=window.q_len_per_req,
        )
        backend.sparse_topk.decode = selection
        requests = slice(window.num_reqs)
        return metadata.seq_lens_k[requests], metadata.page_table[requests], selection

    def core_from_front(
        self, front: Glm5IndexFrontOutputs, ctx: ForwardContext
    ) -> torch.Tensor:
        """The rest of the attention after the selection that follows an index
        front (:meth:`select_from_front`, or the launch's own): the sparse core
        and ``o_proj``. Returns this rank's rows, not yet reduced."""
        rows = front.query.shape[0]
        window = self._resolve_decode_window(
            ctx, ctx.attn_backend.forward_decode_metadata, total_tokens=rows
        )
        topk_indices, topk_lens = self._slice_decode_topk(
            ctx.attn_backend.sparse_topk.decode, window.start, window.end
        )
        attn_output = front.query.new_empty(
            (rows, self.num_local_heads * self.v_head_dim), dtype=torch.bfloat16
        )
        output_fp8 = self._output_group_fp8(rows, attn_output.device)
        self.forward_absorb_attn_v_proj(
            front.query,
            ctx,
            attn_output,
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            output_fp8=output_fp8,
        )
        return self._project_output(attn_output, output_fp8)

    def _output_group_fp8(self, rows: int, device: torch.device) -> GroupFp8Rows | None:
        """Buffers for ``o_proj``'s input quantized by the value projection,
        or None where ``o_proj`` takes BF16 rows."""
        if not takes_group_fp8_rows(self.o_proj, rows):
            return None
        return GroupFp8Rows.empty(rows, self.num_local_heads * self.v_head_dim, device)

    def _project_output(
        self, attn_output: torch.Tensor, output_fp8: GroupFp8Rows | None
    ) -> torch.Tensor:
        """``o_proj`` of the attention output, or of its quantized rows."""
        if output_fp8 is not None:
            # A row-parallel linear: E4M3 rows with their scales give BF16.
            return self.o_proj(output_fp8.codes, output_fp8.scales)[0]
        return self.o_proj(attn_output)[0]

    @break_point
    def _sparse_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        q_norm: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        projected_q: torch.Tensor,
        q_norm_fp8: GroupFp8Rows | None,
        output_fp8: GroupFp8Rows | None,
    ) -> torch.Tensor:
        """The eager break: the indexer and its index-K write, the top-k, the
        MLA prologue and the sparse cores (``forward_dsa_core``).

        The cache writes and the data-dependent top-k read the live ``ctx``,
        so every DSA operation stays here, and ``forward_dsa_core`` narrows a
        padded prefill-graph replay to its live rows. Anything moved out of
        the break must be token-shaped and read no backend metadata.
        ``output_fp8`` is token-shaped: the prefill rows' value projection
        and a decode round's fill it.
        """
        return self.forward_dsa_core(
            positions,
            hidden_states,
            q_norm,
            latent_cache,
            ctx,
            comm_manager,
            projected_q=projected_q,
            q_norm_fp8=q_norm_fp8,
            output_fp8=output_fp8,
        )


class GlmMoeDsaDecoderLayer(DeepseekV3DecoderLayer):
    @property
    def attention_cls(self) -> type[nn.Module]:
        return GlmMoeDsaAttention

    @property
    def dense_batch_invariant(self) -> bool:
        return False

    def attention_takes_group_fp8_rows(self, rows: int) -> bool:
        return self.self_attn.input_takes_group_fp8_rows(rows)

    def attention_kwargs(self, prefix: str) -> dict:
        return {**super().attention_kwargs(prefix), "is_nextn": self.is_nextn}

    def narrow_residual(
        self, residual: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        if ctx.draft_narrowing is None:
            return residual
        return residual.index_select(0, ctx.gather_ids)

    def forward_idle_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> None:
        # No rows, but the tap and its gather stay aligned across ranks.
        capture_layer_input(self.comm_manager, hidden_states, ctx, aux_hidden_states)


class GlmMoeDsaMonokernelDecoderLayer(Glm5MonokernelLayer, GlmMoeDsaDecoderLayer):
    """A layer whose small decode steps run its parts as monokernel launches
    (``--decode-monokernel``)."""


class GlmMoeDsaModel(DeepseekV3Model):
    layer_cls = GlmMoeDsaDecoderLayer
    # The layer class with --decode-monokernel.
    monokernel_layer_cls = GlmMoeDsaMonokernelDecoderLayer

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        if config.decode_monokernel:
            # Set before the base constructor, whose resolve_layers() reads it.
            self.layer_cls = self.monokernel_layer_cls
        super().__init__(config, mapping, quant_config, prefix)

    def _decode_monokernel(self) -> bool:
        return self.config.decode_monokernel


def pad_fused_qkv_a_proj_weight_for_fp8_blockscale(attn) -> None:
    """Pad one attention module's fused QKV-A projection output dim to 128.

    The FP8 block-scale dense GEMM (deep_gemm / default ``mm`` path) returns NaN
    when the output dim ``N`` is not a multiple of the 128 scale block. GLM-5.1's
    fused QKV-A projection has ``N = q_lora_rank + kv_lora_rank + qk_rope_head_dim``
    (e.g. 2624), which is not 128-aligned, so attention output goes NaN. We
    zero-pad the FP8 weight rows up to the next 128 multiple;
    ``weight_scale_inv`` already has ``ceil(N/128)`` row blocks (covering the
    padded rows) and the downstream ``qkv.split(...)`` drops the padding rows, so
    real outputs are unchanged. No-op for bf16 weights or already-aligned ``N``.

    Shared by the main model (per decoder layer) and the NextN draft model (its
    single DSA decoder), both of which carry the same fused QKV-A projection.

    Args:
        attn: A GLM DSA attention module exposing ``fused_qkv_a_proj_with_mqa``.
    """
    fp8_dtypes = (torch.float8_e4m3fn, getattr(torch, "float8_e4m3fnuz", None))
    fp8_dtypes = tuple(d for d in fp8_dtypes if d is not None)
    proj = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
    weight = getattr(proj, "weight", None)
    if weight is None or weight.dtype not in fp8_dtypes:
        return
    if isinstance(
        proj.quant_method, Fp8LinearMethod
    ) and proj.quant_method.quant_config.weight_block_size == [1, 32]:
        # Native MXFP8 uses a scale per row and accepts the original width.
        return
    n = weight.shape[0]
    if n % 128 == 0:
        return
    n_pad = ((n + 127) // 128) * 128
    pad = weight.new_zeros(n_pad - n, weight.shape[1])
    padded = torch.nn.Parameter(
        torch.cat([weight.data, pad], dim=0), requires_grad=False
    )
    # Keep the attributes the quant method attached (``weight_loader``,
    # ``input_dim`` / ``output_dim``, ...): a live weight update streams the
    # q_a / kv_a shards into this parameter by row offset through
    # ``weight_loader``, and the padding rows stay zero.
    set_weight_attrs(padded, dict(vars(weight)))
    proj.weight = padded


def load_fused_indexer_projection(
    name: str,
    loaded_weight: torch.Tensor,
    *,
    params_dict: dict[str, torch.Tensor],
    modules_dict: dict[str, nn.Module],
    pending_fp8_wk: dict[str, dict[str, torch.Tensor]],
    loaded_shards: dict[str, set[int]],
    weight_block_size: list[int] | None,
) -> None:
    """Copy an indexer ``wk`` / ``weights_proj`` checkpoint tensor into shard
    0 / 1 of the bf16 fused ``wk_weights_proj``.

    An FP8 ``wk`` and its ``weight_scale_inv`` wait in ``pending_fp8_wk`` for
    each other, then load block-dequantized. Once both shards of a module have
    loaded, its indexer switches to the fused projection.
    """
    if ".indexer.weights_proj.weight" in name:
        module_name, shard_id = name.rsplit(".weights_proj.weight", 1)[0], 1
    elif ".indexer.wk." in name:
        module_name, shard_id = name.rsplit(".wk.", 1)[0], 0
        is_fp8_weight = name.endswith(".weight") and loaded_weight.dtype in (
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        )
        if is_fp8_weight or "weight_scale_inv" in name:
            entry = pending_fp8_wk.setdefault(module_name, {})
            # The stream owns ``loaded_weight`` only until the next tensor is
            # requested: the half of the pair that waits is kept as a copy.
            paired = ("scale" if is_fp8_weight else "weight") in entry
            entry["weight" if is_fp8_weight else "scale"] = (
                loaded_weight
                if paired and weight_block_size is not None
                else loaded_weight.clone()
            )
            if len(entry) < 2 or weight_block_size is None:
                return
            del pending_fp8_wk[module_name]
            loaded_weight = block_dequant(
                entry["weight"], entry["scale"], list(weight_block_size)
            ).to(torch.bfloat16)
        elif not name.endswith(".weight"):
            return
    else:
        return

    param = params_dict.get(f"{module_name}.wk_weights_proj.weight")
    if param is None:
        return
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight, shard_id)
    shards = loaded_shards.setdefault(module_name, set())
    shards.add(shard_id)
    module = modules_dict.get(module_name)
    if shards == {0, 1} and isinstance(module, GlmDsaIndexer):
        module.set_wk_weights_proj_loaded()


class GlmMoeDsaForCausalLM(DeepseekV3ForCausalLM):
    model_cls = GlmMoeDsaModel

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        encoder_only: bool = False,
    ) -> None:
        super().__init__(
            config,
            mapping,
            quant_config=quant_config,
            prefix=prefix,
            encoder_only=encoder_only,
        )
        self._init_indexer_pairing_state()
        # The packed decode launches (--decode-monokernel), set after loading.
        self.monokernel: Glm5Monokernel | None = None

    def _init_indexer_pairing_state(self) -> None:
        """Declare the indexer pairing caches (also for subclasses that skip
        ``__init__``, such as the NextN draft)."""
        # FP8 indexer ``wk`` weight and block scale waiting for each other
        # before the bf16 fused projection shard is written; a live update
        # streams the checkpoint in chunks, so the pair may straddle a
        # ``load_weights`` call.
        self._pending_fp8_wk: dict[str, dict[str, torch.Tensor]] = {}
        # Fused indexer projection shards seen so far, per module; both must
        # arrive before the module switches to the fused path.
        self._loaded_fused_indexer_shards: dict[str, set[int]] = {}

    def begin_weight_update(self) -> None:
        super().begin_weight_update()
        self._pending_fp8_wk.clear()
        self._loaded_fused_indexer_shards.clear()

    def abort_weight_update(self) -> None:
        super().abort_weight_update()
        self._pending_fp8_wk.clear()
        self._loaded_fused_indexer_shards.clear()

    def end_weight_update(self) -> None:
        """Close the session; an FP8 indexer weight without its scale fails it.

        Raises:
            RuntimeError: An FP8 ``indexer.wk`` weight or its block scale was
                streamed without the other, so the bf16 fused projection still
                holds the previous values.
        """
        if self._pending_fp8_wk:
            unpaired = sorted(self._pending_fp8_wk)
            self.abort_weight_update()
            raise RuntimeError(
                f"{type(self).__name__}: the update streamed an FP8 indexer wk "
                f"weight or scale without its partner for {unpaired}"
            )
        super().end_weight_update()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Quark MXFP4 checkpoints name block-FP8 weight scales
        # ``weight_scale``; the loaders below read ``weight_scale_inv``.
        weights = preprocess_mxfp4_checkpoint_weights(
            weights, self.quant_config, dequantize_mxfp4_module=lambda module: False
        )
        params_dict = dict(self.named_parameters())
        modules_dict = dict(self.named_modules())
        pending_fp8_wk = self._pending_fp8_wk
        loaded_fused_indexer_shards = self._loaded_fused_indexer_shards
        # ``get_param`` remaps checkpoint names; report the parameter's own.
        param_names = {id(param): name for name, param in params_dict.items()}
        loaded: set[str] = set()

        def base_weights():
            for name, loaded_weight in weights:
                layer_id = get_layer_id(name)
                if layer_id is not None and layer_id >= self.config.num_hidden_layers:
                    continue
                if "rotary_emb.inv_freq" in name:
                    continue
                if ".indexer." not in name:
                    yield name, loaded_weight
                    continue

                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = self.get_param(params_dict, name)
                if param is None:
                    continue
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded.add(param_names[id(param)])
                load_fused_indexer_projection(
                    name,
                    loaded_weight,
                    params_dict=params_dict,
                    modules_dict=modules_dict,
                    pending_fp8_wk=pending_fp8_wk,
                    loaded_shards=loaded_fused_indexer_shards,
                    weight_block_size=getattr(
                        self.quant_config, "weight_block_size", None
                    ),
                )

        loaded |= super().load_weights(base_weights())
        return loaded

    def post_load_weights(self) -> None:
        """Pad the fused QKV-A projections and derive the absorbed MLA weights.
        Dummy weights come here without :meth:`load_weights`."""
        self._pad_fused_qkv_a_proj_for_fp8_blockscale()
        super().post_load_weights()

    def post_quant_warmup(self) -> None:
        """Pack the decode launches (``--decode-monokernel``) once the loaded
        state is final: the routed launch then holds the shared expert."""
        if not self.config.decode_monokernel:
            return
        if self.monokernel is None:
            self.monokernel = self.build_monokernel()
        self.monokernel.pack()

    def build_monokernel(self) -> Glm5Monokernel:
        """The decode launches of this model's layers."""
        layers = dict(enumerate(self.model.layers))
        return Glm5Monokernel(
            "GLM-5.3",
            self.config,
            layers,
            attention_layers=launched_attention_layers(self.config),
            front_layers=launched_front_layers(self.config),
            ffn_layers=launched_ffn_layers(layers),
            head=None,
            required=True,
            mapping=self.mapping,
            tokens_per_request=self.config.decode_tokens_per_request,
        )

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Allocate the decode launches' words on the Iris heap, where packing
        reserved them, and their state. The first step of a row count compiles
        its launches."""
        del max_num_tokens
        if not self.config.decode_monokernel or not self.monokernel.launches():
            return False
        device = torch.device("cuda", torch.cuda.current_device())
        self.monokernel.prepare_communication(device)
        self.monokernel.prepare_launches(device)
        return True

    def _pad_fused_qkv_a_proj_for_fp8_blockscale(self) -> None:
        """Pad each decoder layer's fused QKV-A projection to a 128-multiple.

        See :func:`pad_fused_qkv_a_proj_weight_for_fp8_blockscale` for why this
        is needed (FP8 block-scale GEMM returns NaN for non-128-aligned ``N``).
        """
        for layer in getattr(self.model, "layers", []):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                pad_fused_qkv_a_proj_weight_for_fp8_blockscale(attn)


EntryClass = [GlmMoeDsaForCausalLM]
