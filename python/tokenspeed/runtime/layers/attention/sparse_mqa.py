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

"""NemoChonk (Mistral 5) Sparse-MQA mixer and lightning indexer.

Implements the ``*`` sparse attention layers (12 on Flash, 8 on Nano) and the
MTP draft attention layer.

Checkpoint tensor mapping (for layer index ``N``, or ``mtp_layers.0`` for MTP):

* Attention projections (MXFP8 ``weight`` + ``qscale_weight`` on Nano, BF16 on Flash):
  - ``layers.N.attention.wq.weight`` -> ``qkv_proj`` (shard ``"q"``)
  - ``layers.N.attention.wk.weight`` -> ``qkv_proj`` (shard ``"k"``)
  - ``layers.N.attention.wv.weight`` -> ``qkv_proj`` (shard ``"v"``)
  - ``layers.N.attention.wo.weight`` -> ``o_proj``
* Indexer projections and norms:
  - ``layers.N.attention.indexer.q_input_norm.{weight,bias}`` -> ``indexer.q_input_norm``
  - ``layers.N.attention.indexer.wq_b.weight`` (+ ``qscale_weight`` on Nano) -> ``indexer.wq_b``
  - ``layers.N.attention.indexer.wk.weight`` (BF16) -> ``indexer.wk_weights_proj`` (shard ``0``)
  - ``layers.N.attention.indexer.weights_proj.weight`` (BF16) -> ``indexer.wk_weights_proj`` (shard ``1``)
  - ``layers.N.attention.indexer.k_norm.{weight,bias}`` -> ``indexer.k_norm``

No RoPE, no QK norm, no output gate, attention scale ``head_dim ** -0.5``
(``1 / 16`` for ``head_dim = 256``). Every attention layer owns its own indexer
(``dsa.sharing == "full"``), so no top-k state crosses layers.

KV cache storage (through ``PagedAttention.store_latent`` -> attention prologue):

* Target layers (``fp8_kv_cache=True``): 528-byte packed FP8 rows
  ``[K e4m3 (256) | V e4m3 (256) | 4 fp32 ceil-pow2 scales]``.
* MTP layer (``fp8_kv_cache=False``): 1024-byte BF16 ``[K (256) | V (256)]`` rows.
* Indexer K cache: 132-byte ``fp8_scaled`` rows (128 FP8 E4M3 + 4-byte UE8M0/FP32 scale).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import torch
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_decode_topk,
    dsa_index_candidates,
    dsa_prefill_topk,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (
    local_topk_to_global_slots,
    prefill_topk_to_global_slots,
    quantize_index_query_weights_pow2,
)
from tokenspeed_kernel.ops.metadata import expand_k_row_requests
from torch import nn

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import break_point
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.attention.dcp.indexer import (
    DCPIndexMetadata,
    build_dcp_index_metadata,
    select_dsa_topk,
    warmup_index_candidate_merge,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (
    CachePlacement,
    resolve_write_slots,
)
from tokenspeed.runtime.layers.attention.page_table import (
    build_prefill_kv_workspace_slots,
)
from tokenspeed.runtime.layers.layernorm import LayerNorm
from tokenspeed.runtime.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import global_server_args_dict


def _int32_to_device(
    tensors: tuple[torch.Tensor, ...], device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Copy 1-D CPU integer metadata tensors to ``device`` in one async upload."""
    align = 16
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


@dataclass(frozen=True)
class SparseMQAPrefillGeometry:
    """One forward's prefill rows as every sparse MQA layer sees them.

    Built by the forward's first sparse MQA layer from the backend's
    chunked-prefill metadata and published on the backend's sparse top-k share
    (cleared with each forward's metadata), so later layers skip the CPU
    bookkeeping and the upload. Device tensors are int32; ``*_cpu`` stay on the
    host.

    Attributes:
        source: The chunked-prefill metadata it was built from; a share whose
            source differs (another forward, a draft backend) is rebuilt.
        index_topk: The top-k width ``kv_workspace_slots`` was decided for.
        placement: The cache placement it was built for, which scores no
            workspace; ``None`` for an unsharded cache.
        num_tokens: Extend tokens (query rows).
        max_seq_len: Longest per-request visible length, prefix plus extend.
        row_starts: Per-row start of its request in the flattened history.
        row_ends: Per-row end (exclusive) of its visible candidates.
        kv_seq_lens: Per-row visible candidates (causal).
        row_requests: Per-row request index.
        candidate_lens_cpu: ``kv_seq_lens`` on the host.
        page_table: Index-K page table cut to ``max_seq_len``.
        selection: On an unsharded cache where every row has at most
            ``index_topk`` candidates, every row's top-k slots and counts,
            which are the same for every layer; ``None`` otherwise.
        kv_workspace_slots: Per-history-token slots when the layers score
            their top-k on an unsharded cache; ``None`` otherwise.
        dcp_index: Under a placement, the rows' KVP index metadata, which is
            layer-invariant (:class:`DCPIndexMetadata`); ``None`` otherwise.
    """

    source: object
    index_topk: int
    placement: CachePlacement | None
    num_tokens: int
    max_seq_len: int
    row_starts: torch.Tensor
    row_ends: torch.Tensor
    kv_seq_lens: torch.Tensor
    row_requests: torch.Tensor
    candidate_lens_cpu: torch.Tensor
    page_table: torch.Tensor
    selection: tuple[torch.Tensor, torch.Tensor] | None
    kv_workspace_slots: torch.Tensor | None
    dcp_index: DCPIndexMetadata | None


def _build_prefill_geometry(
    chunk_meta,
    *,
    num_extends: int,
    num_tokens: int,
    page_size: int,
    index_topk: int,
    placement: CachePlacement | None,
    device: torch.device,
) -> SparseMQAPrefillGeometry:
    prefix_lens = chunk_meta.extend_prefix_lens_cpu
    if prefix_lens is None:
        prefix_lens = chunk_meta.extend_prefix_lens
    prefix_lens_cpu = torch.as_tensor(
        prefix_lens[:num_extends], dtype=torch.int64, device="cpu"
    )
    extend_lens_cpu = torch.as_tensor(
        chunk_meta.extend_seq_lens_cpu[:num_extends],
        dtype=torch.int64,
        device="cpu",
    )
    metadata_tokens = int(extend_lens_cpu.sum().item())
    if metadata_tokens != num_tokens:
        raise RuntimeError(
            "Mistral5SparseMQAAttention prefill token count mismatch: "
            f"metadata={metadata_tokens}, tokens={num_tokens}"
        )

    seq_lens_cpu = prefix_lens_cpu + extend_lens_cpu
    max_seq_len = int(seq_lens_cpu.max().item())
    req_ids_cpu = torch.arange(seq_lens_cpu.numel(), dtype=torch.int64)
    token_req_cpu = torch.repeat_interleave(
        req_ids_cpu, extend_lens_cpu, output_size=num_tokens
    )
    extend_cu_cpu = torch.zeros(extend_lens_cpu.numel() + 1, dtype=torch.int64)
    torch.cumsum(extend_lens_cpu, dim=0, out=extend_cu_cpu[1:])
    token_offsets_cpu = torch.arange(num_tokens, dtype=torch.int64)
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
    max_pages = (max_seq_len + page_size - 1) // page_size
    page_table = chunk_meta.page_table[:, :max_pages].to(
        device=device, dtype=torch.int32
    )
    every_candidate = int(candidate_lens_cpu.max().item()) <= index_topk
    workspace = partial(
        build_prefill_kv_workspace_slots,
        page_table=page_table,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        page_size=page_size,
        device=device,
        num_tokens=int(seq_lens_cpu.sum().item()),
    )
    selection = None
    kv_workspace_slots = None
    if placement is None and every_candidate:
        # Every candidate is the selection whatever the layer. Positions map
        # through the page table alone when the top-k width admits
        # prefill_topk_to_global_slots's paged path (a multiple of 64).
        positions, topk_lens = _select_every_candidate(row_starts, row_ends, index_topk)
        topk_slots = prefill_topk_to_global_slots(
            positions=positions,
            kv_workspace_slots=None if index_topk % 64 == 0 else workspace(),
            row_starts=row_starts,
            page_table=page_table,
            page_size=page_size,
            row_requests=row_requests,
        )
        selection = (topk_slots, topk_lens)
    elif placement is None:
        # Scoring reads the history's slots; a placement maps its positions
        # through the page table.
        kv_workspace_slots = workspace()
    return SparseMQAPrefillGeometry(
        source=chunk_meta,
        index_topk=index_topk,
        placement=placement,
        num_tokens=num_tokens,
        max_seq_len=max_seq_len,
        row_starts=row_starts,
        row_ends=row_ends,
        kv_seq_lens=kv_seq_lens,
        row_requests=row_requests,
        candidate_lens_cpu=candidate_lens_cpu,
        page_table=page_table,
        selection=selection,
        kv_workspace_slots=kv_workspace_slots,
        dcp_index=None,
    )


@dataclass(frozen=True)
class SparseMQADecodeIndex:
    """KVP decode index metadata one forward's sparse MQA layers share.

    The first layer under a cache placement builds it; later layers reuse it
    when it came from the same decode metadata, page table and rows, in the
    same capture state, as GLM DSA's decode does (``GlmMoeDsaAttention.
    _reusable_dcp_index``): an eager build must not be baked into a captured
    graph, whose replays refresh lengths in place.
    """

    dcp_index: DCPIndexMetadata
    source: object
    q_len_per_req: int
    capturing: bool


def _reusable_decode_index(
    record: object,
    *,
    is_draft: bool,
    metadata: object,
    placement: CachePlacement,
    page_table: torch.Tensor,
    rows: int,
    q_len_per_req: int,
    capturing: bool,
) -> DCPIndexMetadata | None:
    """The forward's earlier layer's KVP decode index, when it fits this layer.

    A draft backend carries the share across draft steps whose lengths advance
    in place, so it always rebuilds.
    """
    if is_draft or not isinstance(record, SparseMQADecodeIndex):
        return None
    index = record.dcp_index
    if (
        record.source is not metadata
        or record.capturing != capturing
        or record.q_len_per_req != q_len_per_req
        or index.placement != placement
        or index.query_requests.shape[0] != rows
        or index.page_table.data_ptr() != page_table.data_ptr()
        or index.page_table.shape != page_table.shape
        or index.page_table.stride() != page_table.stride()
    ):
        return None
    return index


def _select_every_candidate(
    row_starts: torch.Tensor, row_ends: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select every visible candidate by position when all rows have <= ``topk`` keys.

    Returns the ``[rows, topk]`` request-relative positions, ``-1`` past each
    row's candidates, and the per-row lengths, as ``dsa_prefill_topk`` does.
    """
    lens = (row_ends - row_starts).clamp_min(0)
    offsets = torch.arange(topk, dtype=row_starts.dtype, device=row_starts.device)
    selected = torch.where(offsets < lens.unsqueeze(1), offsets, -1)
    return selected, lens


class Mistral5SparseMQAIndexer(nn.Module):
    """Lightning indexer for NemoChonk Sparse MQA (NoPE, 4 or 8 heads).

    Computes:
    * ``q = wq_b(LayerNorm(x))``
    * ``k = wk(x)`` (pre-norm; ``k_norm`` runs fused inside ``index_k_layernorm_fp8_scatter``)
    * ``weights = weights_proj(x)``

    With ``fp8_indexer=True``, ``q`` and ``k`` quantize to FP8 E4M3 with
    ceil-pow2 scales, and ``weights`` are scaled by
    ``q_scale * (index_head_dim ** -0.5) * (index_n_heads ** -0.5)``.

    Checkpoint tensor mapping (under ``<layer>.attention.indexer``):
    * ``q_input_norm.{weight,bias}`` -> ``q_input_norm``
    * ``wq_b.weight`` (+ ``qscale_weight`` on Nano) -> ``wq_b``
    * ``wk.weight`` -> ``wk_weights_proj`` (shard ``0``)
    * ``weights_proj.weight`` -> ``wk_weights_proj`` (shard ``1``)
    * ``k_norm.{weight,bias}`` -> ``k_norm``
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        norm_eps: float,
        fp8_indexer: bool,
        q_amax_floor: float,
        quant_config: QuantizationConfig | None,
        prefix: str,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size: int = int(hidden_size)
        self.index_n_heads: int = int(index_n_heads)
        self.index_head_dim: int = int(index_head_dim)
        self.index_topk: int = int(index_topk)
        self.fp8_indexer: bool = bool(fp8_indexer)
        self.q_amax_floor: float = float(q_amax_floor)
        self.weights_softmax_scale: float = (self.index_head_dim**-0.5) * (
            self.index_n_heads**-0.5
        )

        self.q_input_norm = LayerNorm(self.hidden_size, eps=norm_eps)
        self.wq_b = ReplicatedLinear(
            self.hidden_size,
            self.index_n_heads * self.index_head_dim,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        # wk and weights_proj stay unquantized BF16 in both Flash and Nano checkpoints.
        self.wk_weights_proj = MergedColumnParallelLinear(
            self.hidden_size,
            [self.index_head_dim, self.index_n_heads],
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            tp_rank=0,
            tp_size=1,
            prefix=add_prefix("wk_weights_proj", prefix),
        )
        self.k_norm = LayerNorm(self.index_head_dim, eps=norm_eps)

    def project(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Project index query, head weights, and pre-norm index key.

        Returns ``(q, weights, k_pre_norm, softmax_scale)``. When
        ``fp8_indexer=True``, ``q`` is E4M3 quantized with ceil-pow2 scales,
        ``weights`` already carry ``q_scale * weights_softmax_scale`` in
        FP32, and ``softmax_scale`` is ``1.0``.
        """
        q_in = self.q_input_norm(hidden_states)
        q, _ = self.wq_b(q_in)
        q = q.view(-1, self.index_n_heads, self.index_head_dim)
        kw, _ = self.wk_weights_proj(hidden_states)
        k_pre_norm, weights = kw.split(
            [self.index_head_dim, self.index_n_heads], dim=-1
        )
        if not self.fp8_indexer:
            return q, weights, k_pre_norm, self.weights_softmax_scale
        # FP32 whatever the logits dtype: the weights fold each query's scale,
        # and the E4M3-query scorers take FP32 weights only.
        weights_out = torch.empty(
            weights.shape, dtype=torch.float32, device=hidden_states.device
        )
        q_fp8, scaled_weights = quantize_index_query_weights_pow2(
            q,
            weights,
            self.weights_softmax_scale,
            amax_floor=self.q_amax_floor,
            weights_out=weights_out,
        )
        return q_fp8, scaled_weights, k_pre_norm, 1.0


class Mistral5SparseMQAAttention(nn.Module):
    """NemoChonk (Mistral 5) Sparse-MQA mixer: QKV + indexer + DSA attention + Wo.

    All constructor parameters are explicit and typed (no model config object).
    Takes normed hidden states ``[tokens, hidden_size]`` and returns
    ``[tokens, hidden_size]`` after ``o_proj``.

    Checkpoint tensor mapping (for layer ``N``, or ``mtp_layers.0`` for MTP):
    * ``layers.N.attention.wq.weight`` -> ``qkv_proj`` (shard ``"q"``)
    * ``layers.N.attention.wk.weight`` -> ``qkv_proj`` (shard ``"k"``)
    * ``layers.N.attention.wv.weight`` -> ``qkv_proj`` (shard ``"v"``)
    * ``layers.N.attention.wo.weight`` -> ``o_proj``
    * ``layers.N.attention.indexer.*`` -> ``indexer.*`` (see :class:`Mistral5SparseMQAIndexer`)
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        index_topk: int,
        index_n_heads: int,
        index_head_dim: int,
        indexer_norm_eps: float,
        fp8_indexer: bool,
        fp8_kv_cache: bool,
        has_indexer: bool,
        layer_id: int,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        prefix: str,
        indexer_q_amax_floor: float = 0.0,
        params_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if num_kv_heads != 1:
            raise ValueError(
                f"Mistral5SparseMQAAttention requires num_kv_heads=1, got {num_kv_heads}"
            )
        if not has_indexer:
            raise ValueError(
                "Mistral5SparseMQAAttention requires has_indexer=True "
                "(every NemoChonk attention layer has dsa.sharing='full')"
            )

        self.hidden_size: int = int(hidden_size)
        self.total_num_heads: int = int(num_heads)
        self.total_num_kv_heads: int = int(num_kv_heads)
        self.head_dim: int = int(head_dim)
        self.index_topk: int = int(index_topk)
        self.fp8_indexer: bool = bool(fp8_indexer)
        self.fp8_kv_cache: bool = bool(fp8_kv_cache)
        self.layer_id: int = int(layer_id)
        self.scaling: float = self.head_dim**-0.5
        # The indexer settings the DSA backend plans with, from the same
        # server arguments (``DSAConfig``, ``DSABackend``).
        self.indexer_logits_dtype: torch.dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[global_server_args_dict["indexer_logits_dtype"]]
        self.batch_invariant: bool = (
            global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        )
        self.slot_order: str = global_server_args_dict["dsa_slot_order"]

        tp_rank = mapping.attn.tp_rank
        tp_size = mapping.attn.tp_size
        tp_group = mapping.attn.tp_group

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
        )
        self.num_local_heads: int = self.qkv_proj.num_heads
        self.num_local_kv_heads: int = self.qkv_proj.num_kv_heads
        self.q_size: int = self.num_local_heads * self.head_dim

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=True,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
        )

        self.indexer = Mistral5SparseMQAIndexer(
            hidden_size=self.hidden_size,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            norm_eps=indexer_norm_eps,
            fp8_indexer=fp8_indexer,
            q_amax_floor=indexer_q_amax_floor,
            quant_config=quant_config,
            prefix=add_prefix("indexer", prefix),
            params_dtype=params_dtype,
        )

        self.attn = PagedAttention(
            num_heads=self.num_local_heads,
            head_dim=self.head_dim,
            scaling=self.scaling,
            num_kv_heads=self.num_local_kv_heads,
            layer_id=self.layer_id,
            v_head_dim=self.head_dim,
            rotary_emb=None,
            qk_norm=None,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Run Sparse-MQA projections, KV/index-K cache writes, top-k, and attention."""
        del positions  # NoPE: positions are unused by both attention and indexer.
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0 or ctx.forward_mode.is_idle():
            return hidden_states.new_empty((num_tokens, self.hidden_size))

        qkv, _ = self.qkv_proj(hidden_states)
        q = qkv[:, : self.q_size].view(num_tokens, self.num_local_heads, self.head_dim)
        # QKVParallelLinear lays out [Q | K | V], so qkv[:, q_size:] is [K | V] zero-copy.
        kv = qkv[:, self.q_size :]

        q_idx, w_idx, k_idx, idx_scale = self.indexer.project(hidden_states)

        attn_output = self._attend_sparse(
            q=q,
            kv=kv,
            q_idx=q_idx,
            w_idx=w_idx,
            k_idx=k_idx,
            idx_scale=idx_scale,
            ctx=ctx,
        )
        output, _ = self.o_proj(attn_output)
        return output

    @break_point
    def _attend_sparse(
        self,
        *,
        q: torch.Tensor,
        kv: torch.Tensor,
        q_idx: torch.Tensor,
        w_idx: torch.Tensor,
        k_idx: torch.Tensor,
        idx_scale: float,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        # Write [K | V] through the attention prologue and index-K through the pool.
        slots = ctx.attn_backend.padded_write_locations(
            self.attn, ctx.forward_mode, num_tokens
        )
        self.attn.store_latent(kv, slots=slots, ctx=ctx)
        placement = ctx.attn_backend.cache_placement(self.attn)
        local_slots, owned = resolve_write_slots(
            slots, placement, ctx.attn_backend.sparse_topk
        )
        ctx.token_to_kv_pool.set_index_k_buffer(
            self.attn.layer_id,
            local_slots,
            k_idx,
            write_mask=owned,
            key_norm=self.indexer.k_norm,
            # NemoChonk's FP8 indexer uses ceil power-of-two scales for q and k.
            scale_pow2=self.indexer.fp8_indexer,
        )

        if ctx.forward_mode.is_decode():
            return self._forward_decode(
                q=q,
                q_idx=q_idx,
                w_idx=w_idx,
                idx_scale=idx_scale,
                ctx=ctx,
            )

        num_decode_tokens = self._resolve_num_decode_tokens(ctx, num_tokens)
        num_prefill_tokens = num_tokens - num_decode_tokens
        if num_decode_tokens == 0:
            return self._forward_prefill(
                q=q,
                q_idx=q_idx,
                w_idx=w_idx,
                idx_scale=idx_scale,
                ctx=ctx,
            )

        prefill_out = self._forward_prefill(
            q=q[:num_prefill_tokens],
            q_idx=q_idx[:num_prefill_tokens],
            w_idx=w_idx[:num_prefill_tokens],
            idx_scale=idx_scale,
            ctx=ctx,
        )
        decode_out = self._forward_decode(
            q=q[num_prefill_tokens:],
            q_idx=q_idx[num_prefill_tokens:],
            w_idx=w_idx[num_prefill_tokens:],
            idx_scale=idx_scale,
            ctx=ctx,
        )
        return torch.cat((prefill_out, decode_out), dim=0)

    @staticmethod
    def _resolve_num_decode_tokens(ctx: ForwardContext, total_tokens: int) -> int:
        metadata = ctx.attn_backend.forward_decode_metadata
        if metadata is None or metadata.seq_lens_k is None:
            return 0
        num_extends = int(metadata.num_extends or 0)
        num_decode_reqs = min(
            max(0, int(ctx.bs) - int(ctx.num_extends)),
            max(0, int(metadata.seq_lens_k.shape[0]) - num_extends),
        )
        if num_decode_reqs <= 0:
            return 0
        spec_width = int(ctx.attn_backend.spec_num_tokens or 1)
        return min(total_tokens, num_decode_reqs * spec_width)

    def _forward_decode(
        self,
        *,
        q: torch.Tensor,
        q_idx: torch.Tensor,
        w_idx: torch.Tensor,
        idx_scale: float,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        metadata = ctx.attn_backend.forward_decode_metadata
        if (
            metadata is None
            or metadata.page_table is None
            or metadata.seq_lens_k is None
        ):
            raise RuntimeError(
                "Mistral5SparseMQAAttention decode requires decode metadata"
            )

        num_tokens = q.shape[0]
        num_extends = int(metadata.num_extends or 0)
        available_reqs = max(0, int(metadata.seq_lens_k.shape[0]) - num_extends)
        num_reqs = min(max(0, int(ctx.bs) - int(ctx.num_extends)), available_reqs)
        if num_reqs <= 0:
            return q.new_empty((0, self.num_local_heads * self.head_dim))
        if num_tokens % num_reqs != 0:
            raise RuntimeError(
                f"decode tokens ({num_tokens}) must be divisible by requests ({num_reqs})"
            )
        q_len_per_req = num_tokens // num_reqs

        seq_lens = metadata.seq_lens_k[num_extends : num_extends + num_reqs]
        page_table = metadata.page_table[num_extends : num_extends + num_reqs]
        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn.layer_id)
        page_size = ctx.token_to_kv_pool.index_k_page_size
        placement = ctx.attn_backend.cache_placement(self.attn)

        if placement is not None:
            capturing = is_current_stream_capturing(q.device)
            share = ctx.attn_backend.sparse_topk
            dcp_index = _reusable_decode_index(
                share.decode,
                is_draft=ctx.attn_backend.is_draft,
                metadata=metadata,
                placement=placement,
                page_table=page_table,
                rows=num_tokens,
                q_len_per_req=q_len_per_req,
                capturing=capturing,
            )
            if dcp_index is None:
                requests = torch.empty(num_tokens, device=q.device, dtype=torch.int32)
                causal_lens = torch.empty_like(requests)
                expand_k_row_requests(
                    seq_lens,
                    k=q_len_per_req,
                    requests_out=requests,
                    ends_out=causal_lens,
                )
                dcp_index = build_dcp_index_metadata(
                    q_idx,
                    w_idx,
                    index_k_cache,
                    page_table,
                    requests,
                    causal_lens,
                    query_group_size=q_len_per_req,
                    logits_dtype=self.indexer_logits_dtype,
                    placement=placement,
                    page_size=page_size,
                    topk=self.index_topk,
                    max_logits_bytes=None,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                )
                share.decode = SparseMQADecodeIndex(
                    dcp_index=dcp_index,
                    source=metadata,
                    q_len_per_req=q_len_per_req,
                    capturing=capturing,
                )
            offsets, _ = select_dsa_topk(
                q_idx,
                w_idx,
                index_k_cache,
                dcp_index,
                page_size=page_size,
                topk=self.index_topk,
                softmax_scale=idx_scale,
                initial_tokens=0,
                local_tokens=0,
                max_logits_bytes=None,
                row_owner=False,
            )
            topk_slots, topk_lens = local_topk_to_global_slots(
                local_topk_offsets=offsets,
                block_table=page_table,
                block_size=page_size,
                seq_lens=seq_lens,
                q_len_per_req=q_len_per_req,
            )
        else:
            seq_lens_2d = (
                metadata._dsa_seq_lens_2d[num_extends * q_len_per_req :]
                if q_len_per_req > 1 and metadata._dsa_seq_lens_2d is not None
                else seq_lens.unsqueeze(1)
            )
            # The backend's dsa_plan fixed the scorer, page size, top-k and
            # slot order for this forward's [requests, q_len_per_req] rows.
            topk_slots, topk_lens = dsa_decode_topk(
                q_idx,
                w_idx,
                seq_lens,
                page_table,
                plan=metadata._dsa_plan,
                softmax_scale=idx_scale,
                index_k_cache=index_k_cache,
                seq_lens_2d=seq_lens_2d,
            )

        return ctx.attn_backend.forward_sparse_decode(
            q=q,
            layer=self.attn,
            token_to_kv_pool=ctx.token_to_kv_pool,
            bs=num_reqs,
            topk_indices=topk_slots,
            topk_lens=topk_lens,
        )

    def _forward_prefill(
        self,
        *,
        q: torch.Tensor,
        q_idx: torch.Tensor,
        w_idx: torch.Tensor,
        idx_scale: float,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        num_tokens = q.shape[0]
        if ctx.attn_backend.history_prefill_plan() is not None:
            # dsa_kvp_history_prefill keeps sparse MQA on the sharded arm.
            raise NotImplementedError(
                "sparse MQA has no KVP prefill over gathered histories"
            )
        chunk_meta = ctx.attn_backend.chunked_prefill_metadata
        if chunk_meta is None or chunk_meta.page_table is None:
            raise RuntimeError(
                "Mistral5SparseMQAAttention prefill requires chunked_prefill_metadata"
            )
        page_size = ctx.token_to_kv_pool.index_k_page_size
        placement = ctx.attn_backend.cache_placement(self.attn)
        # Every layer of the forward reads the same rows: the first builds them.
        share = ctx.attn_backend.sparse_topk
        geometry = share.prefill
        if not (
            isinstance(geometry, SparseMQAPrefillGeometry)
            and geometry.source is chunk_meta
            and geometry.index_topk == self.index_topk
            and geometry.placement == placement
        ):
            geometry = _build_prefill_geometry(
                chunk_meta,
                num_extends=ctx.num_extends,
                num_tokens=num_tokens,
                page_size=page_size,
                index_topk=self.index_topk,
                placement=placement,
                device=q.device,
            )
            if placement is not None:
                geometry = replace(
                    geometry,
                    dcp_index=build_dcp_index_metadata(
                        q_idx,
                        w_idx,
                        ctx.token_to_kv_pool.get_index_k_buffer(self.attn.layer_id),
                        geometry.page_table,
                        geometry.row_requests,
                        geometry.kv_seq_lens,
                        query_group_size=None,
                        logits_dtype=self.indexer_logits_dtype,
                        placement=placement,
                        page_size=page_size,
                        index_k_format=ctx.token_to_kv_pool.index_k_format,
                    ),
                )
            share.prefill = geometry
        elif geometry.num_tokens != num_tokens:
            raise RuntimeError(
                "Mistral5SparseMQAAttention prefill token count mismatch: "
                f"metadata={geometry.num_tokens}, tokens={num_tokens}"
            )
        page_table = geometry.page_table
        row_requests = geometry.row_requests
        kv_seq_lens = geometry.kv_seq_lens
        row_starts = geometry.row_starts
        row_ends = geometry.row_ends
        # The indexer tiles its query rows so their FP32 logits fit this budget.
        max_logits_bytes = (
            max(
                1,
                int(
                    global_server_args_dict["deepseek_v4_indexer_prefill_max_logits_mb"]
                ),
            )
            * 1024
            * 1024
        )

        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn.layer_id)
        if placement is not None:
            positions, topk_lens = select_dsa_topk(
                q_idx,
                w_idx,
                index_k_cache,
                geometry.dcp_index,
                page_size=page_size,
                topk=self.index_topk,
                softmax_scale=idx_scale,
                initial_tokens=0,
                local_tokens=0,
                max_logits_bytes=max_logits_bytes,
                row_owner=False,
            )
            # Map each row's positions through its request's page-table row
            # (no per-token copy of the table).
            topk_slots = prefill_topk_to_global_slots(
                positions=positions,
                kv_workspace_slots=None,
                row_starts=None,
                page_table=page_table,
                page_size=page_size,
                row_requests=row_requests,
            )
        else:
            if geometry.selection is not None:
                topk_slots, topk_lens = geometry.selection
            else:
                positions, topk_lens = self._score_prefill_topk_rows(
                    q_idx,
                    w_idx,
                    idx_scale,
                    kv_workspace_slots=geometry.kv_workspace_slots,
                    row_starts=row_starts,
                    row_ends=row_ends,
                    candidate_lens_cpu=geometry.candidate_lens_cpu,
                    index_k_cache=index_k_cache,
                    page_size=page_size,
                    max_logits_bytes=max_logits_bytes,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                )
                topk_slots = prefill_topk_to_global_slots(
                    positions=positions,
                    kv_workspace_slots=geometry.kv_workspace_slots,
                    row_starts=row_starts,
                    page_table=page_table,
                    page_size=page_size,
                    row_requests=row_requests,
                )

        return ctx.attn_backend.forward_sparse_prefill(
            q=q,
            layer=self.attn,
            token_to_kv_pool=ctx.token_to_kv_pool,
            kv_seq_lens=kv_seq_lens,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seq_len=geometry.max_seq_len,
        )

    def _score_prefill_topk_rows(
        self,
        q_idx: torch.Tensor,
        w_idx: torch.Tensor,
        idx_scale: float,
        *,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        max_logits_bytes: int | None,
        index_k_format: str | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score each projected index row against its workspace candidates
        and select its top-k positions, on this rank alone."""
        return dsa_prefill_topk(
            q_idx,
            w_idx,
            kv_workspace_slots,
            row_starts,
            row_ends,
            logits_dtype=self.indexer_logits_dtype,
            topk=self.index_topk,
            softmax_scale=idx_scale,
            batch_invariant=self.batch_invariant,
            index_k_cache=index_k_cache,
            page_size=page_size,
            candidate_lens_cpu=candidate_lens_cpu,
            max_logits_bytes=max_logits_bytes,
            slot_order=self.slot_order,
            index_k_format=index_k_format,
        )

    def warmup_prefill_index_topk(
        self,
        pool,
        *,
        activation_dtype: torch.dtype,
        placement: CachePlacement | None,
    ) -> None:
        """Compile, under kernel warmup, the index top-k of a prefill row with
        more than ``index_topk`` candidates.

        The startup's extends never give a row more than ``index_topk``
        candidates, and such rows take every candidate without scoring, so
        the prefill top-k (and under KVP the candidate scoring and merge)
        would otherwise compile in the first longer served prompt. One zero
        hidden row is projected through the indexer, so the query and weights
        have the forward's dtypes and layout; its ``index_topk + 1``
        candidates of the null page are scored as a served prefill scores
        them. Under KVP the row scores the whole local table, as
        ``build_dcp_index_metadata`` without an owned width plans it, and
        ``placement``'s group merge runs without the exchange.
        """
        index_k_cache = pool.get_index_k_buffer(self.attn.layer_id)
        page_size = pool.index_k_page_size
        index_k_format = pool.index_k_format
        device = index_k_cache.device
        keys = self.index_topk + 1
        hidden = torch.zeros(
            (1, self.hidden_size), dtype=activation_dtype, device=device
        )
        q_idx, w_idx, _, idx_scale = self.indexer.project(hidden)
        candidate_lens_cpu = torch.full((1,), keys, dtype=torch.int32)
        causal_lens = candidate_lens_cpu.to(device)
        if placement is None:
            self._score_prefill_topk_rows(
                q_idx,
                w_idx,
                idx_scale,
                kv_workspace_slots=torch.zeros(keys, dtype=torch.int64, device=device),
                row_starts=torch.zeros(1, dtype=torch.int32, device=device),
                row_ends=causal_lens,
                candidate_lens_cpu=candidate_lens_cpu,
                index_k_cache=index_k_cache,
                page_size=page_size,
                max_logits_bytes=None,
                index_k_format=index_k_format,
            )
            return
        offsets, scores = dsa_index_candidates(
            q_idx,
            w_idx,
            index_k_cache,
            torch.zeros((1, -(-keys // page_size)), dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            causal_lens,
            page_size=page_size,
            topk=self.index_topk,
            softmax_scale=idx_scale,
            initial_tokens=0,
            local_tokens=0,
            solution=None,
            pages=None,
            q_scales=None,
            index_k_format=index_k_format,
            logits_dtype=self.indexer_logits_dtype,
        )
        warmup_index_candidate_merge(
            offsets, scores, topk=self.index_topk, degree=len(placement.group)
        )
