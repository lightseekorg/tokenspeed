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
from typing import Any

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.attention.dsa import (
    MXFP4_INDEX_QUERY_FORMAT,
    dsa_decode_dcp_records_supported,
    dsa_decode_dcp_records_workspace_bytes,
    dsa_decode_topk,
    dsa_prefill_topk,
    dsa_quantize_index_query_mxfp4,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (
    local_topk_to_global_slots,
    workspace_topk_to_global_slots,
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
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from torch import nn
from transformers import PretrainedConfig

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
    acquire_owned_dsa_topk_input,
    build_dcp_index_metadata,
    owned_dsa_topk_fits,
    owned_dsa_topk_input_sent,
    owned_dsa_topk_rider_rows,
    owned_topm_score_bytes,
    select_dsa_topk,
    select_owned_dsa_topk,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (
    CachePlacement,
    resolve_write_slots,
)
from tokenspeed.runtime.layers.attention.page_table import (
    build_prefill_kv_workspace_slots,
)
from tokenspeed.runtime.layers.dense.fp8 import (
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
from tokenspeed.runtime.utils import add_prefix, set_weight_attrs
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import global_server_args_dict

_INDEXER_PREFILL_MAX_LOGITS_MB_ARG = "deepseek_v4_indexer_prefill_max_logits_mb"
# Fewer rows: the all-gather costs more than split scoring saves (TP8 50K, MI350X).
_PREFILL_TOPK_TP_SPLIT_MIN_ROWS = 384
_PREFILL_TOPK_ROW_ALIGN = 16
# A joined KVP history call (gfx1250's mxfp4 plane) shares out its request
# groups under _PREFILL_TOPK_TP_SPLIT_MIN_ROWS rows too where the scoring the
# split saves, per row and candidate key, is the margin below times their
# selection all-gather at a pessimistic rate across trays plus its latency
# (the latency only where the call gathers nothing else).
_PREFILL_TOPK_SCORE_US_PER_KEY = 3.0e-6
_PREFILL_TOPK_GATHER_BYTES_PER_US = 25e3
_PREFILL_TOPK_GATHER_LATENCY_US = 50.0
_PREFILL_TOPK_SMALL_SPLIT_MARGIN = 1.5
# Below this many rows every rank merges every KVP prefill row: the row-owner merge's two extra collectives cost more.
_KVP_PREFILL_ROW_OWNER_MIN_ROWS = 1024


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


def _first_rows_within(
    first_rows: tuple[int, ...] | None, start: int, stop: int
) -> tuple[int, ...] | None:
    """The request first rows inside rows ``[start, stop)``, from ``start``."""
    if first_rows is None:
        return None
    return tuple(row - start for row in first_rows if start < row < stop) or None


def _select_every_candidate(
    row_starts: torch.Tensor, row_ends: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k rows with at most ``topk`` candidates: every one, by position.

    Returns the ``[rows, topk]`` int32 workspace indices, ``-1`` past each
    row's candidates, and the per-row lengths, as the scored selection does.
    """
    lens = (row_ends - row_starts).clamp_min(0)
    offsets = torch.arange(topk, dtype=row_starts.dtype, device=row_starts.device)
    selected = torch.where(
        offsets < lens.unsqueeze(1), offsets + row_starts.unsqueeze(1), -1
    )
    return selected, lens


def _prefill_query_requests(
    seq_lens: torch.Tensor, row_starts: torch.Tensor
) -> torch.Tensor:
    """The request of every prefill query row, as int32: the request whose
    span of the request-major history holds the row's start."""
    return torch.searchsorted(
        torch.cumsum(seq_lens.to(device=row_starts.device, dtype=torch.int64), 0),
        row_starts.long(),
        right=True,
    ).to(torch.int32)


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
    # When set, the decode rows' E4M3 query and FP32 weights folding its scales and the score scale.
    quantized_query: tuple[torch.Tensor, torch.Tensor] | None = None
    # The decode rows' index queries the index-K write quantized, with their
    # per-(token, head) scales: mxfp4 codes and scale words, or E4M3 and FP32.
    scaled_query: tuple[torch.Tensor, torch.Tensor] | None = None
    # Contiguous head weights already multiplied by softmax_scale (in
    # indexer_logits_dtype) when folded into the mxfp4 query pack or front.
    folded_weights: torch.Tensor | None = None
    # Where the projections made the index-K write: the decode rows' MLA
    # prologue (``mla_rope`` / ``mla_absorb``) for the top-k's scorer launch.
    mla_prologue: dict | None = None

    def query_rows(self, start: int, end: int) -> torch.Tensor:
        rows = self.query[start:end]
        return rows if self.query_proj is None else self.query_proj(rows)


@dataclass(frozen=True)
class PrefillTopkRowGroups:
    """How a prefill top-k call selects its consecutive row ranges, each as
    its own call would (``GlmDsaSparseAttentionMixin._select_prefill_topk_rows``).

    Attributes:
        runs: ``(kind, rows)`` in row order: runs of ranges that take every
            candidate (``"every"``), that every rank selects whole
            (``"whole"``), or that the TP split shares out (``"shared"``).
        per_rank: Rows each rank all-gathers, its share of every shared range.
        mine: Host int64 rows this rank selects of the shared ranges;
            ``mine_rows`` the same on the device.
        position: Device row of the all-gather's output holding each shared
            row, in row order.
        mine_first_rows: Where another request's rows begin among ``mine``
            (``dsa_prefill_topk``'s ``request_first_rows``), if the call
            has request first rows.
        mine_starts, mine_ends, mine_lens_cpu: The ``mine`` rows' workspace
            bounds on the device and host candidate counts, where the plan
            was given the call's bounds; the calls of every layer of the
            forward read them.
        every: The ``"every"`` runs' selections and lengths, in run order,
            where the plan was given the call's bounds.
    """

    runs: tuple[tuple[str, slice], ...]
    per_rank: int = 0
    mine: torch.Tensor | None = None
    mine_rows: torch.Tensor | None = None
    position: torch.Tensor | None = None
    mine_first_rows: tuple[int, ...] | None = None
    mine_starts: torch.Tensor | None = None
    mine_ends: torch.Tensor | None = None
    mine_lens_cpu: torch.Tensor | None = None
    every: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None


@dataclass
class GlmDsaPrefillTopK:
    # int32, or int16 holding unsigned 16-bit indices with -1 where empty.
    workspace_indices: torch.Tensor
    topk_lens: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    kv_seq_lens: torch.Tensor
    max_seq_len: int
    kv_workspace_slots: torch.Tensor
    # The selection as global KV slots (-1 where empty), mapped once for every
    # layer that shares this top-k.
    topk_slots: torch.Tensor
    row_starts: torch.Tensor | None = None
    row_ends: torch.Tensor | None = None
    candidate_lens_cpu: torch.Tensor | None = None
    # Where another request's rows begin, where a request after the first
    # reads a history (dsa_prefill_topk's request_first_rows), else None.
    request_first_rows: tuple[int, ...] | None = None
    # DCP index metadata for owned-width tiles, reused by later indexer layers.
    dcp_index: DCPIndexMetadata | None = None
    # Each row's request, and the page table and page size kv_workspace_slots
    # was built from, which the slot conversion reads instead.
    row_requests: torch.Tensor | None = None
    slot_page_table: torch.Tensor | None = None
    slot_page_size: int = 0
    # The KVP history prefill's plan and its index groups' row groups (None
    # for an index group of one request group), reused by later indexer
    # layers of the forward.
    history_row_groups: tuple[Any, tuple[PrefillTopkRowGroups | None, ...]] | None = (
        None
    )


@dataclass
class GlmDsaDecodeTopK:
    topk_indices: torch.Tensor
    topk_lens: torch.Tensor
    # DCP index metadata and its source, reused by the forward's later indexer layers.
    dcp_index: Any = None
    dcp_source: Any = None
    dcp_q_len: int = 0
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


def _glm_dsa_skip_indexer_topk(config, layer_id: int | None) -> bool:
    if layer_id is None:
        return False
    indexer_types = getattr(config, "indexer_types", None)
    if indexer_types is not None and layer_id < len(indexer_types):
        return indexer_types[layer_id] in ("S", "shared")
    pattern = getattr(config, "index_topk_pattern", None)
    if pattern is not None and layer_id < len(pattern):
        return pattern[layer_id] in ("S", "shared")
    freq = int(getattr(config, "index_topk_freq", 1) or 1)
    if freq <= 1:
        return False
    offset = getattr(config, "index_skip_topk_offset", None)
    if offset is None:
        return max(layer_id - 1, 0) % freq != 0
    if offset <= 0:
        raise ValueError(
            "index_skip_topk_offset must be positive; offset <= 0 marks "
            "layer 0 as shared with no prior top-k to reuse"
        )
    return max(layer_id - offset + 1, 0) % freq != 0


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
        self.rotary_emb = get_rope(
            self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=not getattr(config, "indexer_rope_interleave", False),
        )

    def set_wk_weights_proj_loaded(self, loaded: bool = True) -> None:
        self._wk_weights_proj_loaded = bool(loaded)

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
            (q_lora_fp8 if takes_group_fp8_rows(self.wq_b, q_lora.shape[0]) else None),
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
    ``_decode_topk_indices_buffer`` / ``_decode_topk_lens_buffer`` /
    ``_retired_decode_workspaces``, ``prefill_topk_tp_split``, and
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
    round quantizes them in the index-K write's launch (``scaled_query``).

    ``index_query_mxfp4`` (default off) makes them take mxfp4 index queries
    instead, as the scorers of an ``mxfp4`` plane require.

    ``owned_decode_topk`` (default off) lets decode over a sharded cache
    select every rank's share of the top-k as its local cache slots
    (:func:`select_owned_dsa_topk`) where the layer's backend takes them; a
    host sets it only when no other model, such as an MTP head reusing the
    target's top-k, reads its decode top-k.

    ``decode_topk_solution`` (default None: normal selection) pins the
    tensor-parallel decode top-k to one ``dsa_decode_topk`` solution; a host
    sets it only to a solution it validated and that selects on the platform.

    ``index_k_write_quantizes_query`` (default off) quantizes a decode round's
    index query in the launch of its index-K write (an ``fp8_scaled`` plane,
    keys with ``key_norm``) and hands the decode top-k E4M3 queries with unit
    scales; a host sets it only where its ``decode_topk_solution`` takes them.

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
    before graph capture where the group's decode value tail projects before
    it merges. ``group_value_streams`` (default off) is set with it where that
    tail serves any row count (``streams_group_value_projection``): decode
    then hands it the value projection with or without an owned top-k, and
    the sparse prefill projects through it. A re-derived ``w_vc`` refreshes it
    in place (``refresh_group_value_weight``).
    """

    index_query_fp8: bool = False
    index_query_mxfp4: bool = False
    owned_decode_topk: bool = False
    decode_topk_solution: str | None = None
    index_k_write_quantizes_query: bool = False
    index_k_write_rotates: bool = False
    group_value_weight: torch.Tensor | None = None
    group_value_streams: bool = False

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
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, float]:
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
            return codes, scales, folded, 1.0
        q_out, q_scales = self._scorer_index_query(q, index_k_cache)
        return q_out, q_scales, weights, softmax_scale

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

    def _get_decode_topk_workspace(
        self,
        rows: int,
        cols: int,
        device: torch.device,
        fill_value: int | None = -1,
    ) -> torch.Tensor:
        buffer = self._decode_topk_indices_buffer
        if (
            buffer is None
            or buffer.device != device
            or buffer.shape[0] < rows
            or buffer.shape[1] != cols
        ):
            # A captured CUDA graph may still reference the old buffer; keep
            # it alive so a regrow never frees memory a graph replays into.
            if buffer is not None:
                self._retire_decode_workspace(buffer)
            buffer = torch.empty(
                (rows, cols),
                dtype=torch.int32,
                device=device,
            )
            self._decode_topk_indices_buffer = buffer
        workspace = buffer[:rows]
        if fill_value is not None:
            workspace.fill_(fill_value)
        return workspace

    def _get_decode_topk_lens_workspace(
        self,
        rows: int,
        device: torch.device,
        fill: bool = True,
    ) -> torch.Tensor:
        buffer = self._decode_topk_lens_buffer
        if buffer is None or buffer.device != device or buffer.numel() < rows:
            if buffer is not None:
                self._retire_decode_workspace(buffer)
            buffer = torch.empty(
                (rows,),
                dtype=torch.int32,
                device=device,
            )
            self._decode_topk_lens_buffer = buffer
        workspace = buffer[:rows]
        if fill:
            workspace.fill_(0)
        return workspace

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
        """Rows ``[start, end)`` of the decode top-k. An owned top-k holds one
        placement's local slots: only a reader of that ``owned_placement``
        may take it."""
        if (
            decode_topk.owned_placement is not None
            and decode_topk.owned_placement != owned_placement
        ):
            raise RuntimeError(
                "the decode top-k holds local cache slots of another placement"
            )
        return decode_topk.topk_indices[start:end], decode_topk.topk_lens[start:end]

    def _retire_decode_workspace(self, buffer: torch.Tensor) -> None:
        self._retired_decode_workspaces.append(buffer)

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
        rider_ready: Callable[[], None] | None = None,
        score_gather_input: torch.Tensor | None = None,
    ) -> GlmDsaDecodeTopK | None:
        """The decode rows' top-k. ``query_rider`` (the backend's
        ``dcp_decode_query_rider``) rides an owned top-k's score gather,
        every rank's rows coming back as ``gathered_query``; a top-k
        selected otherwise leaves the query to its core's own gather.
        ``rider_ready`` orders the current stream after the rider's producer
        once the scores are enqueued, or is None when the rider is ordered or
        absent. ``score_gather_input`` is the owned top-k's
        ``acquire_owned_dsa_topk_input``, acquired before the rider was
        written, or None."""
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
            num_tokens=num_tokens,
            num_decode_tokens=decode_window.num_tokens,
            topk=topk,
            query_rider=query_rider,
            rider_ready=rider_ready,
            # Top-k overrides that select no owned top-k keep their signature.
            **(
                {}
                if score_gather_input is None
                else {"score_gather_input": score_gather_input}
            ),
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
        num_tokens: int,
        num_decode_tokens: int,
        topk: int,
        query_rider: torch.Tensor | None = None,
        rider_ready: Callable[[], None] | None = None,
        score_gather_input: torch.Tensor | None = None,
    ) -> GlmDsaDecodeTopK:
        quantized = indexer_output.quantized_query
        if quantized is None:
            q = indexer_output.query_rows(
                decode_start, decode_start + num_decode_tokens
            )
            weights = indexer_output.weights[
                decode_start : decode_start + num_decode_tokens
            ]
        elif decode_start != 0 or quantized[0].shape[0] != num_decode_tokens:
            raise RuntimeError(
                "the index-K write quantized rows [0, "
                f"{quantized[0].shape[0]}), not the decode window [{decode_start}, "
                f"{decode_start + num_decode_tokens})"
            )
        else:
            q, weights = quantized
        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn_mqa.layer_id)
        if index_k_cache is None:
            raise RuntimeError("GLM DSA top-k requires an index-K cache.")

        # The top-k kernels overwrite the whole workspace when they cover all
        # rows; the sentinel pre-fills are only needed for mixed prefill,
        # where leading rows stay unwritten but readable.
        writes_full_workspace = decode_start == 0 and num_decode_tokens == num_tokens
        topk_indices = self._get_decode_topk_workspace(
            num_tokens,
            topk,
            q.device,
            fill_value=None if writes_full_workspace else -1,
        )
        topk_slice = topk_indices[decode_start : decode_start + num_decode_tokens]
        topk_lens = self._get_decode_topk_lens_workspace(
            num_tokens, q.device, fill=not writes_full_workspace
        )
        topk_lens_slice = topk_lens[decode_start : decode_start + num_decode_tokens]

        metadata = ctx.attn_backend.forward_decode_metadata
        # _dsa_seq_lens_2d is per-token ([bs * q_len_per_req, 1]); skip the extend
        # requests' per-token rows to align with this decode window.
        seq_lens_2d = (
            metadata._dsa_seq_lens_2d[ctx.num_extends * q_len_per_req :]
            if q_len_per_req > 1
            else seq_lens.unsqueeze(1)
        )
        placement = ctx.attn_backend.cache_placement(self.attn_mqa)
        dcp_index = None
        capturing = False
        owned_placement = None
        gathered_query = None
        if placement is not None and quantized is not None:
            raise RuntimeError(
                "the KV-parallel decode top-k quantizes its own index queries"
            )
        softmax_scale = self.indexer.weights_softmax_scale
        if quantized is None and indexer_output.scaled_query is not None:
            if (
                decode_start != 0
                or q.shape[0] != indexer_output.scaled_query[0].shape[0]
            ):
                raise RuntimeError(
                    "the index-K write quantized rows outside the decode window"
                )
            q, q_scales = indexer_output.scaled_query
            if indexer_output.folded_weights is not None:
                weights = indexer_output.folded_weights
                softmax_scale = 1.0
        elif quantized is None:
            q, q_scales, weights, softmax_scale = self._scorer_index_query_and_weights(
                q, weights, index_k_cache
            )
        else:
            # Unit query scales: the weights carry them and the score scale.
            q_scales, softmax_scale = None, 1.0
        if placement is not None:
            page_size = ctx.token_to_kv_pool.index_k_page_size
            capturing = is_current_stream_capturing(q.device)
            dcp_index = self._reusable_dcp_index(
                ctx,
                metadata,
                placement=placement,
                page_table=page_table,
                q_len_per_req=q_len_per_req,
                rows=q.shape[0],
                capturing=capturing,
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
                    query_group_size=q_len_per_req,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                    logits_dtype=self.indexer_logits_dtype,
                    # The owned decode's scorer and top-k read a row's pages
                    # and positions only up to its length.
                    fill_pages=not (
                        self.owned_decode_topk and current_platform().is_cdna5
                    ),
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
                    rider_ready=rider_ready,
                    q_scales=q_scales,
                    query_group_size=q_len_per_req,
                    out=topk_slice,
                    lens_out=topk_lens_slice,
                    send=score_gather_input,
                    mla_prologue=indexer_output.mla_prologue,
                )
                owned_placement = placement
            else:
                if (
                    score_gather_input is not None
                    or indexer_output.mla_prologue is not None
                ):
                    raise RuntimeError(
                        "an owned decode top-k's score-gather input and MLA "
                        "prologue serve that top-k only"
                    )
                offsets, _ = select_dsa_topk(
                    q,
                    weights,
                    index_k_cache,
                    page_table,
                    dcp_index.query_requests,
                    dcp_index.causal_lens,
                    placement=placement,
                    page_size=page_size,
                    topk=topk,
                    softmax_scale=softmax_scale,
                    initial_tokens=0,
                    local_tokens=0,
                    max_logits_bytes=None,
                    metadata=dcp_index,
                    q_scales=q_scales,
                    query_group_size=q_len_per_req,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                    logits_dtype=self.indexer_logits_dtype,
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
                page_size=ctx.token_to_kv_pool.index_k_page_size,
                topk=topk,
                softmax_scale=softmax_scale,
                batch_invariant=False,
                q_len_per_req=q_len_per_req,
                index_k_cache=index_k_cache,
                q_scales=q_scales,
                seq_lens_2d=seq_lens_2d,
                plan=metadata._dsa_plan,
                out=topk_slice,
                lens_out=topk_lens_slice,
                slot_order=global_server_args_dict["dsa_slot_order"],
                index_k_format=ctx.token_to_kv_pool.index_k_format,
                solution=self.decode_topk_solution,
                logits_dtype=self.indexer_logits_dtype,
                **(indexer_output.mla_prologue or {}),
            )
        return GlmDsaDecodeTopK(
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            dcp_index=dcp_index,
            dcp_source=None if dcp_index is None else metadata,
            dcp_q_len=q_len_per_req,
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
        rows: int,
        capturing: bool,
    ) -> Any:
        """The DCP index metadata of this forward's previous indexer layer.

        The shared top-k is cleared whenever a forward's metadata is built,
        so its decode record is this forward's. Its metadata is reused when
        it was built from the same decode metadata, page table and rows, in
        the same capture state: an eager step followed by a capture on the
        same metadata (as a graph runner's warm-up does when the share is not
        cleared in between) must not bake the eager build into the graph,
        whose replays refresh lengths in place. A draft backend carries the
        share across draft steps whose lengths advance in place, so it always
        rebuilds.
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
            or index.placement != placement
            or index.query_requests.shape[0] != rows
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
    ) -> GlmDsaPrefillTopK | None:
        cached = ctx.attn_backend.sparse_topk.prefill
        if (
            isinstance(cached, GlmDsaPrefillTopK)
            and cached.row_starts is not None
            and cached.row_ends is not None
            and cached.candidate_lens_cpu is not None
            and cached.row_starts.numel() == num_prefill_tokens
        ):
            # Every candidate is the selection whatever the layer: the last layer's stands.
            if ctx.attn_backend.cache_placement(self.attn_mqa) is None and (
                num_prefill_tokens == 0
                or int(cached.candidate_lens_cpu.max()) <= self.index_topk
            ):
                return cached
            return self._compute_prefill_topk_indices_portable(
                indexer_output=indexer_output,
                ctx=ctx,
                seq_lens=cached.seq_lens,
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
                history_row_groups=cached.history_row_groups,
                request_first_rows=cached.request_first_rows,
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
        # A scorer tile over two requests' rows walks both ranges, which only
        # costs where the later request reads a history.
        request_first_rows = None
        if bool((prefix_lens_cpu[1:] > 0).any()):
            request_first_rows = tuple(extend_cu_cpu[1:-1].tolist())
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
            seq_lens=seq_lens,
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
            request_first_rows=request_first_rows,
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
        row_groups: PrefillTopkRowGroups | None = None,
        request_first_rows: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill top-k over the whole index-K plane, rows split over TP.

        Without the split (or with too few rows to pay for the gather) every
        rank selects for every row. With it, rank ``r`` selects for rows
        ``[r * per_rank, (r + 1) * per_rank)`` and the ranks all-gather the
        ``[rows, topk]`` selection and the per-row lengths. A workspace of
        fewer than 65535 rows gathers the selection as int16 (unsigned 16-bit
        indices, ``-1`` where empty), which halves the gathered bytes.
        With ``query_proj`` set, ``q`` holds its input rows and each rank
        projects (and, see :meth:`_scorer_index_query`, quantizes) only the
        rows it selects for. When no row has more than ``topk`` candidates,
        every rank selects all of them by position without scoring.
        ``row_groups`` (:meth:`_plan_prefill_topk_row_groups`) selects each of
        its row ranges as its own call would. ``request_first_rows``: where
        another request's rows begin, for the scorer's row tiles.
        """
        # The host lengths are equal on every rank, so all skip the gather together.
        if q.shape[0] == 0 or int(candidate_lens_cpu.max()) <= topk:
            return _select_every_candidate(row_starts, row_ends, topk)

        def select(
            rows,
            out=None,
            lens_out=None,
            host_rows=None,
            first_rows=None,
            starts=None,
            ends=None,
            lens_cpu=None,
        ):
            # A device index of rows reads the host lengths through host_rows
            # and its request first rows from first_rows, or takes its rows'
            # bounds and lengths already gathered; a slice of rows finds them
            # in request_first_rows.
            if host_rows is None:
                first_rows = _first_rows_within(
                    request_first_rows, rows.start, rows.stop
                )

            def gather(x):
                # index_select takes the int32 index as is; indexing would
                # make it int64 on every call.
                return x[rows] if host_rows is None else x.index_select(0, rows)

            return self._score_prefill_topk_rows(
                query=gather(q) if query_proj is None else query_proj(gather(q)),
                weights=gather(weights),
                kv_workspace_slots=kv_workspace_slots,
                row_starts=gather(row_starts) if starts is None else starts,
                row_ends=gather(row_ends) if ends is None else ends,
                candidate_lens_cpu=(
                    candidate_lens_cpu[rows if host_rows is None else host_rows]
                    if lens_cpu is None
                    else lens_cpu
                ),
                index_k_cache=index_k_cache,
                page_size=page_size,
                max_logits_bytes=max_logits_bytes,
                topk=topk,
                index_k_format=index_k_format,
                out=out,
                lens_out=lens_out,
                request_first_rows=first_rows,
            )

        if row_groups is not None:
            return self._select_prefill_topk_row_groups(
                select,
                row_groups,
                row_starts=row_starts,
                row_ends=row_ends,
                topk=topk,
                gather_dtype=(
                    torch.int16 if kv_workspace_slots.numel() < 0xFFFF else torch.int32
                ),
            )
        num_rows = q.shape[0]
        tp_size = self.mapping.attn.tp_size
        if (
            not self.prefill_topk_tp_split
            or tp_size == 1
            or num_rows < _PREFILL_TOPK_TP_SPLIT_MIN_ROWS
        ):
            return select(slice(0, num_rows))
        # 16-row slices stay 64-byte aligned, so Triton never recompiles during serving.
        per_rank = -(-num_rows // (tp_size * _PREFILL_TOPK_ROW_ALIGN)) * (
            _PREFILL_TOPK_ROW_ALIGN
        )
        begin = min(num_rows, self.mapping.attn.tp_rank * per_rank)
        end = min(num_rows, begin + per_rank)
        gather_dtype = (
            torch.int16 if kv_workspace_slots.numel() < 0xFFFF else torch.int32
        )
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

    def _score_prefill_topk_rows(
        self,
        *,
        query: torch.Tensor,
        weights: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        max_logits_bytes: int,
        topk: int,
        index_k_format: str | None,
        out: torch.Tensor | None,
        lens_out: torch.Tensor | None,
        request_first_rows: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every row of the projected index ``query`` against the
        index-K plane and select its top-k, on this rank alone.
        ``request_first_rows``: where another request's rows begin among
        them, for the scorer's row tiles."""
        query, q_scales, row_weights, softmax_scale = (
            self._scorer_index_query_and_weights(query, weights, index_k_cache)
        )
        return dsa_prefill_topk(
            query,
            row_weights,
            kv_workspace_slots,
            row_starts,
            row_ends,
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
            request_first_rows=request_first_rows,
        )

    def _plan_prefill_topk_row_groups(
        self,
        row_groups: list[slice],
        candidate_lens_cpu: torch.Tensor,
        topk: int,
        device: torch.device,
        request_first_rows: tuple[int, ...] | None = None,
        index_bytes: int = 4,
        row_starts: torch.Tensor | None = None,
        row_ends: torch.Tensor | None = None,
    ) -> PrefillTopkRowGroups:
        """How :meth:`_select_prefill_topk_rows` selects each range of
        ``row_groups`` (consecutive row ranges, together every row) as its
        own call would: by every candidate where no row has more than
        ``topk``, whole on every rank below the TP split, else each rank its
        share; ranges below the split are shared too where the scoring that
        saves pays for their ``index_bytes``-wide selection all-gather (see
        ``_PREFILL_TOPK_SMALL_SPLIT_MARGIN``). Host values only, equal on
        every rank; ``request_first_rows`` where another request's rows
        begin. Given the rows' device bounds ``row_starts``/``row_ends``,
        the plan holds this rank's shared rows' bounds and lengths too."""
        tp_size = self.mapping.attn.tp_size
        align = _PREFILL_TOPK_ROW_ALIGN
        split = self.prefill_topk_tp_split and tp_size > 1

        def share(rows: slice) -> int:
            return -(-(rows.stop - rows.start) // (tp_size * align)) * align

        kinds = []
        for rows in row_groups:
            if int(candidate_lens_cpu[rows].max()) <= topk:
                kinds.append("every")
            elif split and rows.stop - rows.start >= _PREFILL_TOPK_TP_SPLIT_MIN_ROWS:
                kinds.append("shared")
            else:
                kinds.append("whole")
        small = [rows for rows, kind in zip(row_groups, kinds) if kind == "whole"]
        if split and small:
            saved_us = (
                _PREFILL_TOPK_SCORE_US_PER_KEY
                * sum(int(candidate_lens_cpu[rows].sum()) for rows in small)
                * (tp_size - 1)
                / tp_size
            )
            gather_us = tp_size * sum(share(rows) for rows in small) * (
                topk * index_bytes + 4
            ) / _PREFILL_TOPK_GATHER_BYTES_PER_US + (
                0.0 if "shared" in kinds else _PREFILL_TOPK_GATHER_LATENCY_US
            )
            if saved_us >= _PREFILL_TOPK_SMALL_SPLIT_MARGIN * gather_us:
                kinds = ["shared" if kind == "whole" else kind for kind in kinds]
        runs: list[tuple[str, slice]] = []
        for rows, kind in zip(row_groups, kinds):
            if runs and runs[-1][0] == kind:
                runs[-1] = (kind, slice(runs[-1][1].start, rows.stop))
            else:
                runs.append((kind, rows))
        planned_bounds = row_starts is not None and row_ends is not None
        every = None
        if planned_bounds:
            every = tuple(
                _select_every_candidate(row_starts[rows], row_ends[rows], topk)
                for kind, rows in runs
                if kind == "every"
            )
        shared = [rows for rows, kind in zip(row_groups, kinds) if kind == "shared"]
        if not shared:
            return PrefillTopkRowGroups(runs=tuple(runs), every=every)
        shares = [share(rows) for rows in shared]
        per_rank = sum(shares)
        # Rank k's rows, its share of each shared range in range order.
        spans = [
            [
                (
                    min(rows.stop, rows.start + k * s),
                    min(rows.stop, rows.start + (k + 1) * s),
                )
                for rows, s in zip(shared, shares)
            ]
            for k in range(tp_size)
        ]
        mine = torch.cat(
            [torch.arange(a, b) for a, b in spans[self.mapping.attn.tp_rank]]
        )
        # Each share after the first begins another request group's rows.
        mine_first_rows = None
        if request_first_rows is not None:
            firsts, at = [], 0
            for a, b in spans[self.mapping.attn.tp_rank]:
                if b > a:
                    if at:
                        firsts.append(at)
                    firsts += [
                        row - a + at for row in request_first_rows if a < row < b
                    ]
                    at += b - a
            mine_first_rows = tuple(firsts) or None
        # Where the all-gather lands each shared row, in row order.
        landed, positions = [0] * tp_size, []
        for g in range(len(shared)):
            for k in range(tp_size):
                a, b = spans[k][g]
                positions.append(torch.arange(b - a) + k * per_rank + landed[k])
                landed[k] += b - a
        mine_rows, position = _int32_to_device((mine, torch.cat(positions)), device)
        bounds = {}
        if planned_bounds:
            bounds = dict(
                mine_starts=row_starts.index_select(0, mine_rows),
                mine_ends=row_ends.index_select(0, mine_rows),
                mine_lens_cpu=candidate_lens_cpu[mine],
            )
        return PrefillTopkRowGroups(
            runs=tuple(runs),
            per_rank=per_rank,
            mine=mine,
            mine_rows=mine_rows,
            position=position,
            mine_first_rows=mine_first_rows,
            every=every,
            **bounds,
        )

    def _select_prefill_topk_row_groups(
        self,
        select: Callable[..., tuple[torch.Tensor, torch.Tensor]],
        groups: PrefillTopkRowGroups,
        *,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        topk: int,
        gather_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The rows of ``groups`` selected as one call per range would select
        them, in fewer launches: each run of ranges taking every candidate
        or selected whole in one call, and every shared range in one
        selection per rank of its share of each and one all-gather.
        ``select`` is :meth:`_select_prefill_topk_rows`' row selection."""
        if groups.mine is not None:
            count = groups.mine.numel()
            local = torch.empty(
                (groups.per_rank, topk), dtype=torch.int32, device=row_starts.device
            )
            local_lens = torch.zeros(
                (groups.per_rank,), dtype=torch.int32, device=row_starts.device
            )
            if count:
                select(
                    groups.mine_rows,
                    out=local[:count],
                    lens_out=local_lens[:count],
                    host_rows=groups.mine,
                    first_rows=groups.mine_first_rows,
                    starts=groups.mine_starts,
                    ends=groups.mine_ends,
                    lens_cpu=groups.mine_lens_cpu,
                )
            gathered, gathered_lens = self._gather_prefill_topk_rows(
                local, local_lens, gather_dtype
            )
            shared_selected = gathered.index_select(0, groups.position)
            shared_lens = gathered_lens.index_select(0, groups.position)
        indices, lens, at = [], [], 0
        every = iter(groups.every or ())
        for kind, rows in groups.runs:
            if kind == "every":
                selected = next(every, None) or _select_every_candidate(
                    row_starts[rows], row_ends[rows], topk
                )
            elif kind == "whole":
                selected = select(rows)
            else:
                count = rows.stop - rows.start
                selected = (
                    shared_selected[at : at + count],
                    shared_lens[at : at + count],
                )
                at += count
            indices.append(selected[0])
            lens.append(selected[1])
        if len(indices) == 1:
            return indices[0], lens[0]
        return torch.cat(indices), torch.cat(lens)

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
        seq_lens: torch.Tensor,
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
        row_requests: torch.Tensor | None,
        history_row_groups: (
            tuple[Any, tuple[PrefillTopkRowGroups | None, ...]] | None
        ) = None,
        request_first_rows: tuple[int, ...] | None = None,
    ) -> GlmDsaPrefillTopK:
        """Prefill top-k of the round's rows. ``dcp_index`` and
        ``history_row_groups`` are this forward's previous indexer layer's DCP
        index metadata and history prefill row groups, or ``None``;
        ``row_requests`` each row's request, if known;
        ``request_first_rows`` where another request's rows begin."""
        q = indexer_output.query[:num_prefill_tokens].contiguous()
        # Raw BF16 weights view (may be column-split and noncompact); the top-k
        # scorer consumes the row/head strides and upcasts weights in-kernel.
        weights = indexer_output.weights[:num_prefill_tokens]

        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn_mqa.layer_id)
        if index_k_cache is None:
            raise RuntimeError("GLM DSA top-k requires an index-K cache.")

        max_logits_mb = int(global_server_args_dict[_INDEXER_PREFILL_MAX_LOGITS_MB_ARG])
        max_logits_bytes = max(1, max_logits_mb) * 1024 * 1024
        placement = ctx.attn_backend.cache_placement(self.attn_mqa)
        history = None if placement is None else ctx.attn_backend.history_prefill_plan()
        owned_index = None
        slot_page_table = page_table
        slot_page_size = ctx.token_to_kv_pool.index_k_page_size
        # The rows the selection covers: every row, or this rank's rows of a row-sharded history plan.
        slot_rows = slice(None)
        if history is not None:
            kv_workspace_slots = history.slots
            slot_page_table, slot_page_size = history.page_table, history.page_size
            slot_rows = history.rows
            workspace_indices, topk_lens, row_groups = (
                self._select_history_prefill_topk_rows(
                    ctx,
                    history,
                    q=q,
                    weights=weights,
                    row_starts=row_starts,
                    row_ends=row_ends,
                    candidate_lens_cpu=candidate_lens_cpu,
                    max_logits_bytes=max_logits_bytes,
                    topk=topk,
                    query_proj=indexer_output.query_proj,
                    row_groups=(
                        history_row_groups[1]
                        if history_row_groups is not None
                        and history_row_groups[0] is history
                        else None
                    ),
                    request_first_rows=request_first_rows,
                )
            )
            history_row_groups = (history, row_groups)
        elif placement is not None:
            if indexer_output.query_proj is not None:
                q = indexer_output.query_proj(q)
            q, q_scales, weights, softmax_scale = self._scorer_index_query_and_weights(
                q, weights, index_k_cache
            )
            # Both gates read host values equal on every KVP rank, so the ranks issue the same collectives.
            row_owner = q.shape[0] >= _KVP_PREFILL_ROW_OWNER_MIN_ROWS
            global_starts, global_ends = row_starts, row_ends
            owned_index = self._owned_width_dcp_index(
                ctx,
                dcp_index,
                q,
                weights,
                index_k_cache,
                page_table,
                seq_lens,
                row_starts,
                row_ends,
                placement=placement,
            )
            offsets, topk_lens = select_dsa_topk(
                q,
                weights,
                index_k_cache,
                page_table,
                (
                    _prefill_query_requests(seq_lens, row_starts)
                    if owned_index is None
                    else owned_index.query_requests
                ),
                (
                    global_ends - global_starts
                    if owned_index is None
                    else owned_index.causal_lens
                ),
                placement=placement,
                page_size=ctx.token_to_kv_pool.index_k_page_size,
                topk=topk,
                softmax_scale=softmax_scale,
                initial_tokens=0,
                local_tokens=0,
                max_logits_bytes=max_logits_bytes,
                metadata=owned_index,
                row_owner=row_owner,
                q_scales=q_scales,
                index_k_format=ctx.token_to_kv_pool.index_k_format,
                logits_dtype=self.indexer_logits_dtype,
            )
            workspace_indices = torch.where(
                offsets >= 0, offsets + global_starts.unsqueeze(1), -1
            ).to(torch.int32)
        else:
            workspace_indices, topk_lens = self._select_prefill_topk_rows(
                q=q,
                weights=weights,
                kv_workspace_slots=kv_workspace_slots,
                row_starts=row_starts.to(torch.int32).contiguous(),
                row_ends=row_ends.to(torch.int32).contiguous(),
                candidate_lens_cpu=candidate_lens_cpu,
                index_k_cache=index_k_cache,
                page_size=ctx.token_to_kv_pool.index_k_page_size,
                max_logits_bytes=max_logits_bytes,
                topk=topk,
                query_proj=indexer_output.query_proj,
                index_k_format=ctx.token_to_kv_pool.index_k_format,
                request_first_rows=request_first_rows,
            )
        return GlmDsaPrefillTopK(
            workspace_indices=workspace_indices,
            topk_lens=topk_lens,
            page_table=page_table,
            seq_lens=seq_lens.to(device=q.device, dtype=torch.int32),
            kv_seq_lens=kv_seq_lens,
            max_seq_len=max_seq_len,
            kv_workspace_slots=kv_workspace_slots,
            topk_slots=workspace_topk_to_global_slots(
                workspace_indices=workspace_indices,
                kv_workspace_slots=kv_workspace_slots,
                page_table=None if row_requests is None else slot_page_table,
                page_size=slot_page_size,
                row_starts=row_starts[slot_rows],
                row_requests=None if row_requests is None else row_requests[slot_rows],
            ),
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu,
            request_first_rows=request_first_rows,
            dcp_index=owned_index,
            row_requests=row_requests,
            slot_page_table=None if row_requests is None else slot_page_table,
            slot_page_size=slot_page_size,
            history_row_groups=history_row_groups if history is not None else None,
        )

    def _select_history_prefill_topk_rows(
        self,
        ctx: ForwardContext,
        plan: HistoryPrefillPlan,
        *,
        q: torch.Tensor,
        weights: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        max_logits_bytes: int,
        topk: int,
        query_proj: Callable[[torch.Tensor], torch.Tensor] | None,
        row_groups: tuple[PrefillTopkRowGroups | None, ...] | None = None,
        request_first_rows: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[PrefillTopkRowGroups | None, ...]]:
        """Prefill top-k over KVP pages gathered per index group
        (``plan.index_groups``) from their owners, scored as an unsharded
        cache's plane through ``plan``'s index slot map, each request group's
        rows selected as its own call would
        (:meth:`_select_prefill_topk_rows`). Also returns the index groups'
        row groups, which ``row_groups`` passes back from an earlier layer
        of the forward."""
        backend = ctx.attn_backend
        pool = ctx.token_to_kv_pool
        row_starts = row_starts.to(torch.int32).contiguous()
        row_ends = row_ends.to(torch.int32).contiguous()
        indices, lens, planned = [], [], []
        for i, group in enumerate(plan.index_groups):
            # Every rank joins every group's gather.
            plane = backend.gather_history_index_k_pages(
                self.attn_mqa.layer_id, pool, group
            )
            if plan.rows_sharded:
                # Each rank selects its own share of the group's rows; a
                # row-sharded plan joins no request groups.
                planned.append(None)
                selected, selected_lens = self._select_row_share_topk(
                    group,
                    q=q,
                    weights=weights,
                    kv_workspace_slots=plan.index_slots,
                    row_starts=row_starts,
                    row_ends=row_ends,
                    candidate_lens_cpu=candidate_lens_cpu,
                    index_k_cache=plane,
                    page_size=pool.index_k_page_size,
                    max_logits_bytes=max_logits_bytes,
                    topk=topk,
                    query_proj=query_proj,
                    index_k_format=pool.index_k_format,
                )
            else:
                rows = group.query
                first_rows = _first_rows_within(
                    request_first_rows, rows.start, rows.stop
                )
                parts = [
                    slice(part.query.start - rows.start, part.query.stop - rows.start)
                    for part in plan.groups
                    if group.requests.start <= part.requests.start < group.requests.stop
                ]
                if row_groups is not None:
                    groups = row_groups[i]
                elif len(parts) > 1:
                    groups = self._plan_prefill_topk_row_groups(
                        parts,
                        candidate_lens_cpu[rows],
                        topk,
                        row_starts.device,
                        request_first_rows=first_rows,
                        index_bytes=2 if plan.index_slots.numel() < 0xFFFF else 4,
                        row_starts=row_starts[rows],
                        row_ends=row_ends[rows],
                    )
                else:
                    groups = None
                planned.append(groups)
                selected, selected_lens = self._select_prefill_topk_rows(
                    q=q[rows],
                    weights=weights[rows],
                    kv_workspace_slots=plan.index_slots,
                    row_starts=row_starts[rows],
                    row_ends=row_ends[rows],
                    candidate_lens_cpu=candidate_lens_cpu[rows],
                    index_k_cache=plane,
                    page_size=pool.index_k_page_size,
                    max_logits_bytes=max_logits_bytes,
                    topk=topk,
                    query_proj=query_proj,
                    index_k_format=pool.index_k_format,
                    row_groups=groups,
                    request_first_rows=first_rows,
                )
            indices.append(selected)
            lens.append(selected_lens)
        if len(indices) == 1:
            return indices[0], lens[0], tuple(planned)
        return torch.cat(indices), torch.cat(lens), tuple(planned)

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

        The shares already split the rows over the group, so no TP row split
        or gather follows, and ranks may skip the scoring independently. Every
        rank projects ``group.row_width`` rows, the widest share, so the
        projection runs (and is tuned) at one shape across the group; a group
        no row of which has more than ``topk`` candidates skips it on every
        rank.
        """
        rows = group.rows
        # The host lengths are equal on every rank, so all skip the projection together.
        if int(candidate_lens_cpu[group.query].max()) <= topk:
            return _select_every_candidate(row_starts[rows], row_ends[rows], topk)
        start = min(rows.start, q.shape[0] - group.row_width)
        window = q[start : start + group.row_width]
        query = window if query_proj is None else query_proj(window)
        query = query[rows.start - start : rows.stop - start]
        if query.shape[0] == 0 or int(candidate_lens_cpu[rows].max()) <= topk:
            return _select_every_candidate(row_starts[rows], row_ends[rows], topk)
        return self._score_prefill_topk_rows(
            query=query,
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
            out=None,
            lens_out=None,
        )

    def _owned_width_dcp_index(
        self,
        ctx: ForwardContext,
        previous: DCPIndexMetadata | None,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        *,
        placement: CachePlacement,
    ) -> DCPIndexMetadata | None:
        """This forward's DCP index metadata at the leaf's owned width, or
        ``None`` to keep the page table's width.

        The leaf plans the width per forward from the host page table, the
        same on every rank (``prefill_index_columns``). Every indexer layer
        of a forward scores the same rows against the same page table, so the
        first builds the local table, the row geometry and, within the memory
        cap, the owned-width pages; later layers reuse ``previous``, the
        shared prefill record that every forward's metadata build clears.
        """
        columns = ctx.attn_backend.prefill_index_columns()
        if columns is None:
            return None
        if (
            previous is not None
            and previous.placement == placement
            and previous.page_table is page_table
            and previous.query_requests.shape[0] == q.shape[0]
        ):
            return previous
        return build_dcp_index_metadata(
            q,
            weights,
            index_k_cache,
            page_table,
            _prefill_query_requests(seq_lens, row_starts),
            row_ends - row_starts,
            placement=placement,
            page_size=ctx.token_to_kv_pool.index_k_page_size,
            query_group_size=None,
            columns=columns,
            index_k_format=ctx.token_to_kv_pool.index_k_format,
            logits_dtype=self.indexer_logits_dtype,
        )

    def _index_launch_prologue_cache(
        self,
        num_tokens: int,
        dtype: torch.dtype,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
    ) -> LatentKVCache | None:
        """The cache :meth:`_index_launch_prologue` writes for ``num_tokens``
        query rows of ``dtype``, or None where it returns None. Host values
        only."""
        mqa = self.attn_mqa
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
            dtype,
            num_tokens,
            self.num_local_heads,
            expanded=None,
            rotary=None,
            cache=cache,
            solution=None,
            override=None,
        )
        return cache if kernel == "triton_mla_prologue" else None

    def _index_launch_prologue(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        query_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict, bool] | None:
        """``forward_absorb_qkv_proj``'s prologue as a write the index-K
        launch makes: the attention query it fills (in ``query_rows``, uint8
        ``[tokens, bytes]``, where they hold exactly its bytes), the launch's
        ``mla_rope`` / ``mla_absorb`` arguments, and whether the query is
        absorbed by the time the launch has run; None where the prologue runs
        on its own (an exchange, a query shard, RoPE, or another prologue
        solution).

        The rows are this rank's own, every one written, and NoPE, so the
        prologue is ``triton_mla_prologue``'s unrotated
        ``apply_rope_mla_set_kv_buffer_triton`` call. The launch also absorbs
        the query where ``mla_query_absorb_folds`` holds; otherwise an FP8
        cache's query is absorbed here first, and a native one afterwards by
        :meth:`absorb_query`.
        """
        num_tokens = q.shape[0]
        cache = self._index_launch_prologue_cache(
            num_tokens, q.dtype, ctx, out_cache_loc
        )
        if cache is None:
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
            dtype = torch.float8_e4m3fn if fp8 else q.dtype
            if query_rows is not None and query_rows.shape == (
                num_tokens,
                shape[1] * shape[2] * dtype.itemsize,
            ):
                query = query_rows.view(dtype).view(shape)
            else:
                query = torch.empty(shape, dtype=dtype, device=q.device)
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

    def _owned_index_launch_folds(
        self,
        ctx: ForwardContext,
        decode_start: int,
        decode_end: int,
        num_attn_tokens: int,
        written_index_query: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> bool:
        """Whether an owned decode top-k's round makes its query prologue in
        the mxfp4 index-K write's launch on CDNA5, as a round without KV
        placement does: the write packs the round's index queries, every row
        decodes, and no fork runs the absorption beside the indexer. Host
        values only.
        """
        return (
            current_platform().is_cdna5
            and self.index_query_mxfp4
            and written_index_query is None
            and not self.index_k_write_quantizes_query
            and decode_start == 0
            and decode_end == num_attn_tokens
            and self.decode_topk_fork.aux_stream is None
            and ctx.token_to_kv_pool.index_k_format == "mxfp4"
        )

    def _owned_score_gather_args(
        self, rows: int, dtype: torch.dtype, ctx: ForwardContext
    ) -> dict | None:
        """``acquire_owned_dsa_topk_input``'s arguments for the score gather
        that the owned decode top-k of ``rows`` query rows of ``dtype``
        sends, its rider rows sized for the attention query of those rows as
        the backend's ``dcp_decode_query_rider`` sends it; None where no
        query rides it. Host values only."""
        backend = ctx.attn_backend
        metadata = getattr(backend, "forward_decode_metadata", None)
        rider = backend.dcp_decode_query_rider(
            self.attn_mqa,
            torch.empty(
                (
                    rows,
                    self.num_local_heads,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                ),
                dtype=dtype,
                device="meta",
            ),
        )
        if rider is None or metadata is None or metadata.page_table is None:
            return None
        return dict(
            rows=rows,
            page_table=metadata.page_table,
            placement=backend.cache_placement(self.attn_mqa),
            page_size=ctx.token_to_kv_pool.index_k_page_size,
            topk=self.index_topk,
            rider_width=rider.shape[1],
            logits_dtype=self.indexer_logits_dtype,
        )

    def _owned_score_gather_input(
        self, q: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor | None:
        """The input of the score gather that the owned decode top-k of
        ``q``'s rows sends (``acquire_owned_dsa_topk_input``), its rider rows
        sized for the attention query of those rows as the backend's
        ``dcp_decode_query_rider`` sends it; None where no such input is sent
        or no query rides it."""
        args = self._owned_score_gather_args(q.shape[0], q.dtype, ctx)
        return None if args is None else acquire_owned_dsa_topk_input(**args)

    def owned_round_prologue_rides_scorer(
        self,
        ctx: ForwardContext,
        rows: int,
        dtype: torch.dtype,
        out_cache_loc: torch.Tensor,
    ) -> bool:
        """Whether an owned decode top-k's round of ``rows`` decode rows, its
        attention query ``dtype`` rows projected ahead and no written index
        query, folds its MLA prologue into the index-K launch with the query
        in the rider rows of the score gather that top-k sends: whether
        :meth:`forward_dsa_core`'s owned branch takes
        ``_owned_index_launch_folds``, gets an input from
        ``_owned_score_gather_input`` and a prologue from
        ``_index_launch_prologue``. A caller that writes such a round's index
        keys ahead makes the prologue ride the top-k's scorer launch, and
        :meth:`forward_dsa_core` checks the round against this. Host values
        only."""
        backend = ctx.attn_backend
        if not (
            self.owned_decode_topk
            and backend.cache_placement(self.attn_mqa) is not None
            and backend.takes_owned_decode_topk(self.attn_mqa)
            and self._owned_index_launch_folds(ctx, 0, rows, rows, None)
            and self._index_launch_prologue_cache(rows, dtype, ctx, out_cache_loc)
            is not None
        ):
            return False
        args = self._owned_score_gather_args(rows, dtype, ctx)
        return args is not None and owned_dsa_topk_input_sent(**args)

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
        folded_index_query: tuple[torch.Tensor, torch.Tensor] | None = None,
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
                scales, and FP32 folded weights under
                ``index_k_write_quantizes_query``, or MXFP4 codes, int32 UE8M0
                scale words, and folded weights under ``index_query_mxfp4``.
                The core then skips its index-K write. Every row must decode,
                and the keys must be the caller's ``index_key_weights``. Under
                KV placement the launch wrote only this rank's keys and, for
                FP8, the KV-parallel top-k quantizes its own index queries.
                None writes the keys here.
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
            if positions.dim() != 1:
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
        score_gather_input = None
        if (
            should_compute_indexer
            and num_prefill_tokens == 0
            and decode_ctx is not None
            and self.owned_decode_topk
            and backend.takes_owned_decode_topk(self.attn_mqa)
        ):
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
                    if self._owned_index_launch_folds(
                        ctx,
                        decode_start,
                        decode_end,
                        num_attn_tokens,
                        written_index_query,
                    ):
                        # The mxfp4 index-K write's launch makes the prologue
                        # below, its query where the score gather sends it.
                        score_gather_input = self._owned_score_gather_input(q, ctx)
                        folded_prologue = self._index_launch_prologue(
                            q,
                            latent_cache,
                            decode_ctx,
                            decode_locs,
                            query_rows=(
                                None
                                if score_gather_input is None
                                else owned_dsa_topk_rider_rows(
                                    score_gather_input,
                                    q.shape[0],
                                    self.index_topk,
                                    logits_dtype=self.indexer_logits_dtype,
                                )
                            ),
                        )
                        if folded_prologue is None:
                            score_gather_input = None
                    if folded_prologue is None:
                        decode_query = self.forward_absorb_qkv_proj(
                            q[decode_start:decode_end],
                            latent_cache[decode_start:decode_end],
                            positions[decode_start:decode_end],
                            decode_ctx,
                            decode_locs,
                        )
                        query_rider = backend.dcp_decode_query_rider(
                            self.attn_mqa, decode_query
                        )
        if (
            folded_index_query is not None
            and backend.cache_placement(self.attn_mqa) is not None
            and (
                projected_q is None
                or folded_prologue is None
                or score_gather_input is None
                or not self.owned_round_prologue_rides_scorer(
                    ctx, num_attn_tokens, projected_q.dtype, out_cache_loc
                )
            )
        ):
            raise RuntimeError(
                "the projections wrote the index keys of an owned round whose "
                "prologue rides no score gather"
            )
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
            placement = backend.cache_placement(self.attn_mqa)
            if written_index_query is not None:
                if num_prefill_tokens > 0:
                    raise RuntimeError("a written index query needs a decode round")
                q_quant, q_scales, folded_weights = written_index_query
                if self.index_query_mxfp4:
                    indexer_output = replace(
                        indexer_output,
                        scaled_query=(q_quant, q_scales),
                        folded_weights=folded_weights,
                    )
                elif placement is None:
                    # The KV-parallel FP8 top-k quantizes its own index queries.
                    indexer_output = replace(
                        indexer_output, quantized_query=(q_quant, folded_weights)
                    )
            # Decode rounds only (every row decodes); the KV-parallel top-k
            # quantizes its own index queries.
            elif (
                self.index_k_write_quantizes_query
                and num_prefill_tokens == 0
                and placement is None
            ):
                index_slots, index_mask = resolve_write_slots(
                    out_cache_loc, placement, shared_topk
                )
                quantized = ctx.token_to_kv_pool.set_index_k_buffer_and_quantize_query(
                    self.attn_mqa.layer_id,
                    index_slots,
                    indexer_output.key,
                    write_mask=index_mask,
                    key_norm=indexer_output.key_norm,
                    query=indexer_output.query_rows(0, num_attn_tokens),
                    query_weights=indexer_output.weights,
                    softmax_scale=self.indexer.weights_softmax_scale,
                )
                indexer_output = replace(indexer_output, quantized_query=quantized)
            elif (
                self.index_query_mxfp4
                and num_prefill_tokens == 0
                and indexer_output.key_norm is not None
                and ctx.token_to_kv_pool.index_k_format == "mxfp4"
            ):
                # A decode round packs its mxfp4 index queries (and folds head
                # weights) in the write's launch, which also makes the MLA
                # prologue's absorption and write when unsharded and
                # single-stream, or for an owned top-k's round that folds it
                # (its query's prologue, the keys written owner-masked).
                index_slots, index_mask = resolve_write_slots(
                    out_cache_loc, placement, shared_topk
                )
                # Folding the MLA prologue into the index-K write saves one
                # launch on a single stream, but when decode_topk_fork carries
                # an aux stream it would serialize query absorption ahead of
                # the forked top-k instead of overlapping them.
                if (
                    placement is None
                    and folded_prologue is None
                    and projected_q is not None
                    and decode_query is None
                    and decode_ctx is not None
                    and decode_start == 0
                    and decode_end == num_attn_tokens
                    and self.decode_topk_fork.aux_stream is None
                ):
                    folded_prologue = self._index_launch_prologue(
                        projected_q, latent_cache, decode_ctx, decode_locs
                    )
                if folded_index_query is None:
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
                    prologue = None
                else:
                    # The projections wrote the keys and packed the query,
                    # folding no head weights; the prologue rides the top-k's
                    # scorer launch.
                    packed = folded_index_query
                    folded_weights = None
                    prologue = None if folded_prologue is None else folded_prologue[1]
                indexer_output = replace(
                    indexer_output,
                    scaled_query=packed,
                    folded_weights=folded_weights,
                    mla_prologue=prologue,
                )
                if placement is not None and folded_prologue is not None:
                    decode_query, _, absorbed = folded_prologue
                    if not absorbed:
                        self.absorb_query(
                            q.view(-1, self.num_local_heads, self.qk_head_dim)[
                                ..., : self.qk_nope_head_dim
                            ],
                            decode_query,
                        )
                    query_rider = backend.dcp_decode_query_rider(
                        self.attn_mqa, decode_query
                    )
            elif indexer_output.key_rope is not None:
                # The key LayerNorm and the key and query RoPE ride the write.
                index_slots, index_mask = resolve_write_slots(
                    out_cache_loc, placement, shared_topk
                )
                if (
                    self._quantizes_fp8_index_query()
                    and num_prefill_tokens == 0
                    and placement is None
                ):
                    # A decode round's FP8 index query is quantized there too;
                    # the decode top-k reads only scaled_query.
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
                        scaled_query=scaled_query,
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
                index_slots, index_mask = resolve_write_slots(
                    out_cache_loc, placement, shared_topk
                )
                ctx.token_to_kv_pool.set_index_k_buffer(
                    self.attn_mqa.layer_id,
                    index_slots,
                    indexer_output.key,
                    write_mask=index_mask,
                    key_norm=indexer_output.key_norm,
                )
            if (
                placement is not None
                and folded_prologue is not None
                and decode_query is None
            ):
                raise RuntimeError(
                    "an owned decode top-k's folded prologue needs the mxfp4 "
                    "index-K write's launch"
                )
            if (
                folded_index_query is not None
                and indexer_output.scaled_query is not folded_index_query
            ):
                raise RuntimeError(
                    "the projections wrote the index keys of a round the mxfp4 "
                    "index-K write does not make"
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
                            indexer_output, ctx, query_rider=None, rider_ready=None
                        )
                else:
                    # Beside the absorption; a rider joins it after scoring.
                    decode_topk = self._compute_decode_topk_indices(
                        indexer_output,
                        ctx,
                        query_rider=query_rider,
                        rider_ready=(
                            None if query_rider is None else self.decode_topk_fork.join
                        ),
                        score_gather_input=score_gather_input,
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
                positions[:num_prefill_tokens],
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
                    positions[decode_start:decode_end],
                    decode_ctx,
                    decode_locs,
                )
            if decode_query is None:
                decode_query = self.forward_absorb_qkv_proj(
                    q[decode_start:decode_end],
                    latent_cache[decode_start:decode_end],
                    positions[decode_start:decode_end],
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
        prefill_topk: GlmDsaPrefillTopK,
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
            True if is_nextn else _glm_dsa_skip_indexer_topk(config, layer_id)
        )
        if self.skip_indexer_topk and not self.is_nextn:
            self.indexer = None
        else:
            self.indexer = GlmDsaIndexer(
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
        self._retired_decode_workspaces: list[torch.Tensor] = []
        self.decode_topk_fork = StreamFork(None)

    def input_takes_group_fp8_rows(self, rows: int) -> bool:
        """The fused q_a/kv_a projection takes the input norm's quantized rows
        where ``takes_group_fp8_rows`` selects producer quantization."""
        return takes_group_fp8_rows(self.fused_qkv_a_proj_with_mqa, rows)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        block_scale: torch.Tensor | None = None,
        hidden_fp8: GroupFp8Rows | None = None,
    ) -> torch.Tensor:
        """GLM-5 DSA attention with a NARROW prefill-graph break.

        ``hidden_fp8``: ``hidden_states`` as the input norm quantized them,
        or None; see
        :meth:`input_takes_group_fp8_rows`. The indexer still reads the BF16
        rows.

        The token-shaped projections (the fused q_a/kv_a projection and its
        pre-attention communication, the q/kv LayerNorms, ``q_b_proj`` and
        ``o_proj``) stay in the captured prefill graph. Every DSA operation
        -- the indexer and its index-K write, the data-dependent top-k, the
        MLA prologue's cache write and the sparse cores -- runs in the eager
        break :meth:`_sparse_attention`, which narrows a padded replay to its
        live rows (the contract ``ModelConfig.dsa_padded_prefill_replay``
        declares); direct calls otherwise (see ``break_point``).
        """
        # Empty (idle / DP-idle) batch: explicit skip, like the sibling MLP/MoE forwards.
        if hidden_states.shape[0] == 0:
            return hidden_states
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
        q_norm_fp8 = (
            GroupFp8Rows.empty(q_a.shape[0], self.q_lora_rank, q_a.device)
            if takes_group_fp8_rows(self.q_b_proj, q_a.shape[0])
            else None
        )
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

        # Token-shaped, so it may run before the eager break.
        projected_q = apply_on_rows(self.q_b_proj, q_norm, q_norm_fp8)
        # The value projection also quantizes o_proj's input.
        output_fp8 = (
            GroupFp8Rows.empty(
                q_a.shape[0], self.num_local_heads * self.v_head_dim, q_a.device
            )
            if takes_group_fp8_rows(self.o_proj, q_a.shape[0])
            else None
        )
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
        if output_fp8 is not None:
            # A row-parallel linear: E4M3 rows with their scales give BF16.
            return self.o_proj(output_fp8.codes, output_fp8.scales)[0]
        output, _ = self.o_proj(attn_output)
        return output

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


class GlmMoeDsaModel(DeepseekV3Model):
    layer_cls = GlmMoeDsaDecoderLayer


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
            entry["weight" if is_fp8_weight else "scale"] = loaded_weight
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
    ) -> None:
        super().__init__(
            config,
            mapping,
            quant_config=quant_config,
            prefix=prefix,
        )
        self._init_indexer_pairing_state()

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
        self._pad_fused_qkv_a_proj_for_fp8_blockscale()
        return loaded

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
