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

"""Kimi-K3.1: Kimi-K3 plus a DSA lightning indexer on every MLA layer.

Everything but the MLA layers is Kimi-K3 (``kimi_k3.py``). An MLA layer keeps
K3's gated NoPE MLA projections and output gate, and attends only the
``index_topk`` history rows its own indexer selects (DeepSeek-V3.2 style
sparse attention). The indexer scores, for query token ``t`` and history token
``s <= t``::

    q_I = wq_b(c_q)                  # [index_n_heads, index_head_dim]
    k_I = LayerNorm(wk(x_s))         # [index_head_dim], weight and bias
    w   = weights_proj(x_t)          # [index_n_heads]
    I   = d^-0.5 * H^-0.5 * sum_h w_h * relu(q_I,h . k_I)

with ``c_q`` the normalized MLA q latent and ``x`` the attention input the
MLA a-projection reads. There is no RoPE part and no Hadamard rotation, and
every DSA layer selects its own top-k. The checkpoint ships no modeling code,
so these semantics follow DeepSeek-V3.2/GLM-5 prior art and the tensor shapes.

The selection and the sparse prefill/decode cores are GLM-DSA's
(:class:`GlmDsaSparseAttentionMixin`); the index keys live in the K3 cache
family's index-K planes (``KimiK3Recipe``, ``HybridKDADSATokenToKVPool``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.attention.dsa import cute_dsl as dsa_cute_dsl
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_decode_dcp_records_workspace_bytes,
)
from tokenspeed_kernel.ops.attention.mla import mla_project_value
from tokenspeed_kernel.ops.attention.prologue import KVCacheFormat, LatentKVCache
from tokenspeed_kernel.ops.gemm import (
    _try_gluon_largem_gfx1250,
    kimi3_mla_gate_projection,
    mm,
    mv_rmsnorm,
    mv_rmsnorm_supported,
    plan_dense_gemm,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import (
    NoKernelFoundError,
    resolve_kernel_override,
    select_kernel,
)
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from torch import nn

from tokenspeed.runtime.configs.kimi_k3_config import KimiLinearConfig
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import DenseLayerMapping, Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    break_point,
    is_breakable_capture_active,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.dcp.placement import resolve_write_slots
from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows
from tokenspeed.runtime.layers.layernorm import LayerNorm
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.models.glm5 import (
    GlmDsaIndexerOutput,
    GlmDsaSparseAttentionMixin,
    scorers_take_quantized_index_queries,
)
from tokenspeed.runtime.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiLinearMLAAttention,
    _decode_graph_rows,
    _decode_verify_width,
)
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.dsa.query_gather import DcpQueryGather
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import K3IrisState

    from tokenspeed.runtime.execution.context import ForwardContext

# q_a + kv_a + RoPE-key width the Iris MoE tail projects ahead (MLA_QKV_A_WIDTH).
_PRECOMPUTED_QKV_A_WIDTH = 2112

# The checkpoint names no epsilon for the index-key LayerNorm; 1e-6 is DeepSeek-V3.2's.
_INDEX_K_NORM_EPS = 1e-6

# GB300 AL8: the front saves 2 us/DSA layer at 8-32 rows and costs 7 at 64.
_DECODE_FRONT_MAX_ROWS = 32

# K3.1's TP8 packed [q_a | kv_a | gate | wk | weights_proj] projection, the
# shape at which CDNA5's packed GEMM also writes a decode round's index keys
# (``_index_folds_round``).
_PACKED_DECODE_K31_SHAPE = (3808, 7168)


class KimiK31Indexer(nn.Module):
    """K3.1 lightning indexer: projections only, no RoPE, no Hadamard.

    The weights are replicated on every attention rank (the score sums over
    all index heads before the top-k, so a head shard would need a
    collective of full score rows). The checkpoint stores them in BF16:
    ``self_attn.*`` is in its quantization ignore list.
    """

    def __init__(self, config: KimiLinearConfig, *, prefix: str) -> None:
        super().__init__()
        self.index_topk = config.index_topk
        self.index_n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        # The positive score scale; the top-k scorer multiplies by it.
        self.weights_softmax_scale = (
            self.index_head_dim**-0.5 * self.index_n_heads**-0.5
        )
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            bias=False,
            quant_config=None,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.index_head_dim,
            bias=False,
            quant_config=None,
            prefix=add_prefix("wk", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.index_n_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.k_norm = LayerNorm(self.index_head_dim, eps=_INDEX_K_NORM_EPS)
        # [wk; weights_proj] stacked after load: one GEMM over the attention input.
        self.wk_weights_proj_weight: torch.Tensor | None = None

    def fuse_key_weight_projections(self) -> None:
        """Stack ``wk`` and ``weights_proj`` into one weight.

        The weight is ``[index_head_dim + index_n_heads, hidden]``. The two
        parameters become views of its rows, so later in-place weight loads keep
        it current, and a repeated call (a weight update's) keeps it. Bitwise
        numerics keep the two planned GEMMs.
        """
        if (
            global_server_args_dict["numerics"] in BITWISE_ENVELOPES
            or self.wk_weights_proj_weight is not None
        ):
            return
        fused = torch.cat((self.wk.weight.data, self.weights_proj.weight.data))
        self.wk.weight.data = fused[: self.index_head_dim]
        self.weights_proj.weight.data = fused[self.index_head_dim :]
        self.wk_weights_proj_weight = fused

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        q_lora_fp8: GroupFp8Rows | None = None,
    ) -> GlmDsaIndexerOutput:
        """Project the index query, key and head weights.

        Args:
            hidden_states: ``[T, hidden]`` attention input.
            q_lora: ``[T, q_lora_rank]`` normalized MLA q latent.
            positions: Unused: the indexer has no positional part.
            q_lora_fp8: ``q_lora`` as its producer quantized it; the shared
                DSA attention passes it to every indexer. K3.1 projects the
                BF16 latent, and no K3.1 producer quantizes it, so it must be
                None.

        Returns:
            The index query (``q_lora`` with ``query_proj`` to project it on
            demand, outside bitwise numerics), the pre-norm ``key``
            ``[T, index_head_dim]`` with ``key_norm`` for the index-K write to
            apply, and raw ``weights`` ``[T, index_n_heads]``.
        """
        del positions
        if q_lora_fp8 is not None:
            raise ValueError("the K3.1 indexer takes its q latent in BF16 only")
        if self.wk_weights_proj_weight is not None:
            return self.from_key_weights(
                q_lora, mm(hidden_states, self.wk_weights_proj_weight)
            )
        query, query_proj = self._query(q_lora)
        return GlmDsaIndexerOutput(
            query=query,
            key=self.wk(hidden_states)[0],
            weights=self.weights_proj(hidden_states)[0],
            key_norm=self.k_norm,
            query_proj=query_proj,
        )

    def from_key_weights(
        self, q_lora: torch.Tensor, key_weights: torch.Tensor
    ) -> GlmDsaIndexerOutput:
        """``forward`` over index keys and head weights already projected.

        Args:
            q_lora: ``[T, q_lora_rank]`` normalized MLA q latent.
            key_weights: ``[T, index_head_dim + index_n_heads]`` attention
                input times ``[wk; weights_proj]^T`` with unit inner stride;
                columns of a wider projection's output are fine.

        Returns:
            As ``forward``, with ``key`` and ``weights`` views of
            ``key_weights``.
        """
        query, query_proj = self._query(q_lora)
        # Strided views; the index-K writes and the top-k scorers take strided rows.
        key, weights = key_weights.split(
            (self.index_head_dim, self.index_n_heads), dim=-1
        )
        return GlmDsaIndexerOutput(
            query=query,
            key=key,
            weights=weights,
            key_norm=self.k_norm,
            query_proj=query_proj,
        )

    def _query(
        self, q_lora: torch.Tensor
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor] | None]:
        """The index query, and the projection still to apply to it or None.

        Under bitwise numerics the query is projected now; otherwise it is
        ``q_lora`` with the projection to apply on demand.
        """
        if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
            # One GEMM over all rows: a row's bits must not depend on its batch.
            return self._project_query(q_lora), None
        return q_lora, self._project_query

    def _project_query(self, q_lora: torch.Tensor) -> torch.Tensor:
        return self.wq_b(q_lora)[0].view(-1, self.index_n_heads, self.index_head_dim)


def _scorers_take_quantized_index_queries(
    indexer: KimiK31Indexer, index_k_format: str, logits_dtype: torch.dtype
) -> bool:
    """Whether both paged top-k scorers (prefill and decode) of an
    ``index_k_format`` plane are registered for this indexer's quantized
    queries on this platform: mxfp4 over an mxfp4 plane, else FP8 E4M3."""
    return scorers_take_quantized_index_queries(
        index_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        topk=indexer.index_topk,
        index_k_format=index_k_format,
        logits_dtype=logits_dtype,
    )


def _fused_decode_topk_solution(
    indexer: KimiK31Indexer, logits_dtype: torch.dtype
) -> str | None:
    """``"cute_dsl"`` where the fused decode top-k serves this indexer, else None.

    It serves BF16 queries, and the E4M3 ones the index-K write quantizes, over
    a packed ``fp8_scaled`` plane, 1-8 rows per request, and is pinned only
    where ``max_num_seqs`` fits the requests one of its rounds schedules. It scores
    bit-identically to the DeepGEMM leaf and gives exact ties at the threshold
    the lowest positions.
    """
    signatures = (
        format_signature(
            q=dense_tensor_format(torch.bfloat16),
            weights=dense_tensor_format(torch.bfloat16),
        ),
        format_signature(
            q=dense_tensor_format(torch.float8_e4m3fn),
            weights=dense_tensor_format(torch.float32),
        ),
    )
    traits = {
        "logits_dtype": logits_dtype,
        "q_len": frozenset(range(1, 9)),
        "index_heads": indexer.index_n_heads,
        "head_dim": indexer.index_head_dim,
        "page_size": 64,
        "topk": indexer.index_topk,
        "index_k_format": "fp8_scaled",
        "index_k_layout": "packed",
    }
    try:
        for signature in signatures:
            select_kernel(
                "attention",
                "dsa_decode_topk",
                signature,
                traits=traits,
                solution="cute_dsl",
            )
    except NoKernelFoundError:
        return None
    max_requests = int(global_server_args_dict["max_num_seqs"] or 0)
    if max_requests > dsa_cute_dsl.FUSED_DECODE_TOPK_MAX_REQUESTS:
        return None
    return "cute_dsl"


def _decode_front_kernel(
    indexer: KimiK31Indexer,
    q_lora_rank: int,
    kv_lora_rank: int,
    q_b_rows: int,
    index_k_format: str,
) -> Callable | None:
    """The fused decode front (``dsa_decode_front``) serving this layer, or None.

    One launch replaces a decode round's q_a / kv_a RMSNorm, its stacked
    [q_b; wq_b] projection and its index-K write with query quantization.
    """
    signature = format_signature(
        q_a=dense_tensor_format(torch.bfloat16),
        weight=dense_tensor_format(torch.bfloat16),
    )
    traits = {
        "q_lora_rank": q_lora_rank,
        "kv_lora_rank": kv_lora_rank,
        "q_b_rows": q_b_rows,
        "index_heads": indexer.index_n_heads,
        "head_dim": indexer.index_head_dim,
        "page_size": 64,
        "index_k_format": index_k_format,
        "index_k_layout": "packed",
    }
    try:
        return select_kernel(
            "attention",
            "dsa_decode_front",
            signature,
            traits=traits,
            solution="cute_dsl",
        )
    except NoKernelFoundError:
        return None


class KimiK31SparseMLAAttention(GlmDsaSparseAttentionMixin, KimiLinearMLAAttention):
    """K3's gated NoPE MLA attending its own indexer's top-k (DSA).

    The a-projection, output gate and ``o_proj`` are K3's. The q latent is
    normalized unfused (``fused_qk_layernorm`` then ``q_b_proj``) because the
    indexer reads the normalized latent, which K3's fused query projection
    does not expose. The 64-wide unrotated slice stays in the latent row
    (576 values) and in the absorbed query, and the DSA cores take its dot
    product like any other key channel.

    A decode round of the K3 decode chain runs its norms, the stacked
    [q_b; wq_b] projection and the index-K write with query quantization in
    one launch where the platform registers ``dsa_decode_front``
    (``_takes_decode_front``).
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        mapping: Mapping,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        max_position_embeddings: int,
        quant_config: QuantizationConfig | None,
        layer_id: int,
        prefix: str,
        reduce_attn_results: bool,
        alt_stream: torch.cuda.Stream | None,
        *,
        qkv_parallel: DenseLayerMapping | None,
        output_parallel: DenseLayerMapping | None,
    ) -> None:
        if not config.mla_use_output_gate:
            raise ValueError("Kimi-K3.1 DSA layers require the gated MLA layout")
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
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=prefix,
            reduce_attn_results=reduce_attn_results,
            alt_stream=alt_stream,
            qkv_parallel=qkv_parallel,
            output_parallel=output_parallel,
            indexer_output_size=config.index_head_dim + config.index_n_heads,
        )
        self.index_topk = config.index_topk
        self.indexer_logits_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[global_server_args_dict["indexer_logits_dtype"]]
        # Every K3.1 DSA layer computes its own top-k (index_topk_freq=1).
        self.is_nextn = False
        self.skip_indexer_topk = False
        # The replicated indexer lets ranks split prefill top-k rows and all-gather.
        self.prefill_topk_tp_split = True
        # No K3.1 drafter reads the target's top-k, so KVP decode can select
        # each rank's share as local slots.
        self.owned_decode_topk = True
        # K-major w_kc/w_vc take the grouped GEMM unless a bitwise plan is pinned.
        self.absorbed_weights_k_major = self.absorption_kernel_plan is None
        self.indexer = KimiK31Indexer(config, prefix=add_prefix("indexer", prefix))
        # Quantized index queries where the platform registers the plane's
        # scorers: mxfp4 over an mxfp4 plane (its only scorers), else FP8.
        index_k_format = global_server_args_dict["dsa_index_k_format"] or "fp8_scaled"
        quantized = _scorers_take_quantized_index_queries(
            self.indexer, index_k_format, self.indexer_logits_dtype
        )
        self.index_query_mxfp4 = index_k_format == "mxfp4"
        self.index_query_fp8 = quantized and not self.index_query_mxfp4
        if self.index_query_mxfp4 and not quantized:
            raise ValueError(
                "--dsa-index-k-format mxfp4 has no mxfp4-query scorer on this platform"
            )
        # The fused decode top-k takes BF16 or unit-scale E4M3 index queries.
        self.decode_topk_solution = (
            None
            if quantized
            else _fused_decode_topk_solution(self.indexer, self.indexer_logits_dtype)
        )
        # A decode round quantizes its index query in the index-K write's launch.
        self.index_k_write_quantizes_query = self.decode_topk_solution is not None
        # Decode norms, q_b / wq_b projection and index-K write in one launch.
        self.decode_front = (
            _decode_front_kernel(
                self.indexer,
                self.q_lora_rank,
                self.kv_lora_rank,
                self.q_b_proj.weight.shape[0],
                index_k_format,
            )
            if self.index_k_write_quantizes_query or self.index_query_mxfp4
            else None
        )
        self._decode_topk_indices_buffer: torch.Tensor | None = None
        self._decode_topk_lens_buffer: torch.Tensor | None = None
        self._retired_decode_workspaces: list[torch.Tensor] = []
        # NVIDIA only: on AMD the forked round was not bit-identical to one stream.
        self.decode_topk_fork = StreamFork(
            alt_stream if current_platform().is_nvidia else None
        )
        # The attention group's K3 Iris state, once communication is prepared.
        self.topk_iris_state: K3IrisState | None = None
        # [q_b_proj; indexer wq_b] stacked after load: one GEMM over q_norm.
        self.q_b_wq_b_weight: torch.Tensor | None = None
        # [q_a | kv_a | gate | wk | weights_proj], sharded for projection TP.
        self.qkv_gate_indexer_weight: torch.Tensor | None = None
        self.qkv_gate_indexer_plan = None
        # The KVP group's query gather and every rank's K-major W_UK [ranks *
        # heads, kv_lora_rank, qk_nope_head_dim], once communication is prepared.
        self.query_gather: DcpQueryGather | None = None
        self.w_uk_all_heads: torch.Tensor | None = None
        # This rank's q_b_proj in the fused gather's operand order, which
        # projects the gathered decode query itself (gather_fused).
        self.packed_q_b: torch.Tensor | None = None

    def _gather_prefill_topk_rows(
        self, local: torch.Tensor, local_lens: torch.Tensor, gather_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the int16 selection through Iris where the K3 state takes it."""
        state = self.topk_iris_state
        if state is not None and gather_dtype == torch.int16:
            gathered = state.gather_prefill_topk(local, local_lens)
            if gathered is not None:
                return gathered
        return super()._gather_prefill_topk_rows(local, local_lens, gather_dtype)

    def kvp_decode_exchange_bytes(self, max_rows: int) -> int:
        """Bytes one rank sends in this layer's largest KVP decode exchange of
        up to ``max_rows`` rows: the owned top-k's score gather with the
        query heads riding it (at most two bytes a value), the projected
        decode's records on gfx1250, or, where gfx950's
        records core runs, its key splits, which lead with the records. Zero
        off CDNA4 and CDNA5."""
        degree = self.mapping.attn.kvp_size
        platform = current_platform()
        if max_rows <= 0 or not (platform.is_cdna4 or platform.is_cdna5):
            return 0
        gather = self._kvp_query_bytes(max_rows)
        if platform.is_cdna5:
            # The group reuses its score exchange after the query gather.
            if (
                degree == 8
                and self.mapping.attn.kvp_group == self.mapping.attn.tp_group
                and _decode_verify_width() == 6
                and self.absorbed_weights_k_major
                and not self.o_proj.supports_fp8_group128_input
                and self.num_local_heads == 12
                and self.index_topk == 2048
                and self.kv_lora_rank == 512
                and self.qk_rope_head_dim == 64
                and 96 <= max_rows <= 288
            ):
                words = self.kv_lora_rank // 2 + 1
                records = max_rows * degree * self.num_local_heads * words * 4
                return max(gather, records)
            return gather
        records = max(
            dsa_decode_dcp_records_workspace_bytes(
                tokens=rows,
                heads=degree * self.num_local_heads,
                topk=self.index_topk,
                q_dtype=dtype,
                kv_dtype=dtype,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
            )
            for rows in range(1, max_rows + 1)
            for dtype in (torch.float8_e4m3fn, torch.bfloat16)
        )
        return max(gather, records)

    def _bind_decode_records(self, max_rows: int) -> None:
        """Bind the extra pull capacity only to this layer's KVP verify path."""
        self.attn_mqa.decode_record_input = None
        if not current_platform().is_cdna5 or self.topk_iris_state is None:
            return
        exchange = self.topk_iris_state.pull_exchange
        if exchange is None or max_rows <= 0:
            return
        ordinary = self._kvp_query_bytes(max_rows)
        required = self.kvp_decode_exchange_bytes(max_rows)
        if required > ordinary and exchange.max_bytes == required:
            self.attn_mqa.decode_record_input = (
                tuple(self.mapping.attn.kvp_group),
                exchange.reserve_record_input(ordinary),
            )

    def _kvp_query_bytes(self, max_rows: int) -> int:
        head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        return max_rows * (self.index_topk * 4 + self.num_local_heads * head_dim * 2)

    def kvp_decode_topk_merge_capacity(self, max_rows: int) -> tuple[int, int]:
        """Rows of this layer's owned KVP decode top-k, up to ``max_rows``,
        that the K3 state's gather-merge holds, and the bytes of the query
        heads riding each (at most two bytes a value); zeros where it serves
        none."""
        # Only gfx950 merges through Iris, which is packaged for ROCm only.
        if not current_platform().is_cdna4:
            return 0, 0
        from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
            IrisTopkGatherMerge,
        )

        if (
            max_rows <= 0
            or not self.owned_decode_topk
            or not IrisTopkGatherMerge.supported(self.mapping.attn.kvp_size)
        ):
            return 0, 0
        rows = IrisTopkGatherMerge.max_rows_for(max_rows, self.index_topk)
        head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        return rows, (self.num_local_heads * head_dim * 2 if rows else 0)

    def precomputable_qkv_a_weight(self) -> torch.Tensor | None:
        """The BF16 q_a/kv_a rows a caller may project ahead of ``forward``.

        Returns None unless ``forward(precomputed_qkv_a=...)`` would otherwise
        take the split TP projection, whose QKV-a rows ignore the gate.
        """
        weight = self.fused_qkv_a_proj_with_mqa.weight
        if (
            self.qkv_parallel is not None
            or weight.dtype != torch.bfloat16
            or self._fused_qkv_a_pad_rows
            or self._qkv_a_width != _PRECOMPUTED_QKV_A_WIDTH
        ):
            return None
        return weight[: self._qkv_a_width]

    def fuse_query_projections(self) -> None:
        """Stack ``q_b_proj`` and the indexer's ``wq_b`` into one ``[q_b rows +
        index_heads * index_head_dim, q_lora_rank]`` weight, as
        ``KimiK31Indexer.fuse_key_weight_projections`` stacks ``wk``, for
        decode rounds to project both from ``q_norm`` in one GEMM. The two
        parameters become views of its rows, so later in-place weight loads keep
        it current, and a repeated call (a weight update's) keeps it. Bitwise
        numerics and a quantized ``q_b_proj`` keep the separate GEMMs."""
        q_b, wq_b = self.q_b_proj.weight, self.indexer.wq_b.weight
        if (
            global_server_args_dict["numerics"] in BITWISE_ENVELOPES
            or q_b.dtype != torch.bfloat16
            or wq_b.dtype != torch.bfloat16
            or self.q_b_wq_b_weight is not None
        ):
            return
        rows = q_b.shape[0]
        fused = torch.cat((q_b.data, wq_b.data))
        q_b.data = fused[:rows]
        wq_b.data = fused[rows:]
        self.q_b_wq_b_weight = fused

    def _project_writing_index_keys(
        self, hidden_states: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        """The packed [q_a | kv_a | gate | wk | weights_proj] projection of a
        decode round's gathered rows through ``mm``'s gfx1250 kernel at these
        rows, its split-K reduction also writing the round's index keys where
        ``forward_dsa_core``'s write would (``_index_folds_round``)."""
        from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
            IndexKeyWrite,
            gluon_wmma_tdm_dense_gfx1250,
        )

        backend = ctx.attn_backend
        if isinstance(backend, HybridLinearAttnBackend):
            backend = backend.full_attn_backend
        slots, write_mask = resolve_write_slots(
            backend.write_locations(self.attn_mqa, ForwardMode.DECODE),
            backend.cache_placement(self.attn_mqa),
            backend.sparse_topk,
        )
        pool = ctx.token_to_kv_pool
        norm = self.indexer.k_norm
        return gluon_wmma_tdm_dense_gfx1250(
            hidden_states,
            self.qkv_gate_indexer_weight,
            split_k=None,
            index_key=IndexKeyWrite(
                column=self.q_lora_rank
                + self.kv_lora_rank
                + self.qk_rope_head_dim
                + self._gate_width,
                buf=pool.get_index_k_buffer(self.attn_mqa.layer_id),
                norm_weight=norm.weight,
                norm_bias=norm.bias,
                loc=slots,
                eps=norm.variance_epsilon,
                page_size=pool.index_k_page_size,
                write_mask=write_mask,
            ),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        block_scale: torch.Tensor | None = None,
        attnres_partial_args: tuple | None = None,
        *,
        projection_out: torch.Tensor | None,
        precomputed_qkv_a: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``precomputed_qkv_a`` holds ``hidden_states @ precomputable_qkv_a_weight().T``."""
        if hidden_states.shape[0] == 0:
            # The parent joins QKV/O collectives without local attention work.
            return super().forward(
                positions,
                hidden_states,
                ctx,
                comm_manager,
                block_scale=block_scale,
                attnres_partial_args=attnres_partial_args,
                projection_out=projection_out,
            )
        index_key_weights = None
        index_fold = False
        if precomputed_qkv_a is not None:
            if block_scale is not None or attnres_partial_args is not None:
                raise ValueError("precomputed QKV-a rows take the plain BF16 path")
            qkv = comm_manager.pre_attn_comm(precomputed_qkv_a, ctx)
            q_a, latent_cache = qkv.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                dim=-1,
            )
            gate = kimi3_mla_gate_projection(
                hidden_states,
                self.fused_qkv_a_proj_with_mqa.weight,
                self._qkv_a_width,
            )
        elif (
            self.qkv_gate_indexer_weight is not None
            and block_scale is None
            and attnres_partial_args is None
        ):
            # The rows the projection reads are the round's own where no
            # attention gather replaces them.
            index_fold = (
                not comm_manager.needs_pre_attn_all_gather()
                and self._index_folds_round(ctx, hidden_states.shape[0])
            )
            q_a, latent_cache, gate, index_key_weights = self._project_qkv_gate_indexer(
                hidden_states, ctx, comm_manager, index_fold=index_fold
            )
        else:
            q_a, latent_cache, gate = self._project_qkv_gate_a(
                hidden_states, ctx, comm_manager, block_scale, attnres_partial_args
            )
        attn_output, gate = self._attend(
            positions,
            hidden_states,
            q_a,
            latent_cache,
            gate,
            ctx,
            comm_manager,
            index_key_weights=index_key_weights,
            **({"index_fold": True} if index_fold else {}),
        )
        return self._gate_project_output(
            attn_output, gate, ctx, projection_out=projection_out
        )

    def o_proj_input(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        *,
        projection,
    ) -> torch.Tensor:
        """This rank's gated o-projection input, as the K3 decode chain takes it.

        It follows ``KimiLinearMLAAttention.o_proj_input``, attending the
        indexer's top-k like ``forward``. The indexer takes its keys and head
        weights from the packed projection instead of projecting them itself,
        and a decode round runs the fused decode front where
        ``_takes_decode_front`` admits it.

        Args:
            positions: The token positions.
            hidden_states: The attention input [T, hidden].
            ctx: The forward context.
            comm_manager: The layer's communication manager.
            projection: Computes the packed [q_a | kv_a | gate | wk |
                weights_proj] projection (``pack_input_projection``).
        """
        packed = comm_manager.pre_attn_comm(projection(hidden_states), ctx)
        q_a, latent_cache, gate, index_key_weights = self._split_qkv_gate_indexer(
            packed
        )
        attn_output, gate = self._attend(
            positions,
            hidden_states,
            q_a,
            latent_cache,
            gate,
            ctx,
            comm_manager,
            index_key_weights=index_key_weights,
        )
        return attn_output if gate is None else sigmoid_mul(attn_output, gate)

    def _project_qkv_gate_indexer(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        index_fold: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``index_fold``: the projection also writes the round's index keys
        (``_index_folds_round``, CDNA5's unsharded projection only)."""
        if self.qkv_parallel is None:
            # Gather input rows first so each TP rank applies its own gate shard.
            hidden_states = comm_manager.pre_attn_comm(hidden_states, ctx)
            if index_fold:
                packed = self._project_writing_index_keys(hidden_states, ctx)
            else:
                packed = None
                if (
                    self.qkv_gate_indexer_plan is None
                    and resolve_kernel_override("gemm", "mm", None) is None
                ):
                    # CDNA5's own tiles for prefill batches; None elsewhere.
                    packed = _try_gluon_largem_gfx1250(
                        hidden_states, self.qkv_gate_indexer_weight
                    )
                if packed is None:
                    packed = mm(
                        hidden_states,
                        self.qkv_gate_indexer_weight,
                        plan=self.qkv_gate_indexer_plan,
                    )
        elif index_fold:
            raise RuntimeError("a sharded projection writes no index keys")
        else:
            packed = self.fused_qkv_a_proj_with_mqa.forward_intermediate(
                hidden_states, ctx=ctx
            )
        return self._split_qkv_gate_indexer(packed)

    def _split_qkv_gate_indexer(
        self, packed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return packed.split(
            [
                self.q_lora_rank,
                self.kv_lora_rank + self.qk_rope_head_dim,
                self._gate_width,
                self._indexer_output_size,
            ],
            dim=-1,
        )

    def prepare_indexer_projections(self) -> None:
        """Pack the projections before capture and refresh sharded rows on reload."""
        self.indexer.fuse_key_weight_projections()
        self.fuse_query_projections()
        parts = self.input_projection_parts()
        if any(w.dtype != torch.bfloat16 for w in parts):
            return
        if self.qkv_parallel is None:
            packed = self.pack_input_projection()
            if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
                self.qkv_gate_indexer_plan = plan_dense_gemm(
                    mode="mm",
                    input_size=packed.shape[1],
                    output_size=packed.shape[0],
                    dtype=packed.dtype,
                    batch_size=None,
                    batch_invariant=True,
                )
        else:
            projection = self.fused_qkv_a_proj_with_mqa
            offset = projection.qkv_gate_rows
            for weight in parts[1:]:
                projection.weight_loader(projection.weight, weight, begin_size=offset)
                offset += weight.shape[0]
            self.qkv_gate_indexer_weight = projection.weight.data

    def input_projection_parts(self) -> tuple[torch.Tensor, ...]:
        """The weights stacked row-wise into the attention input projection.

        The indexer's ``wk`` and ``weights_proj`` follow K3's [q_a | kv_a | gate]
        and read the same attention input.
        """
        indexer = self.indexer
        return (
            self.fused_qkv_a_proj_with_mqa.weight,
            indexer.wk.weight,
            indexer.weights_proj.weight,
        )

    def pack_input_projection(self) -> torch.Tensor:
        """The unsharded attention input projection weight, packed on the first call.

        It stacks ``input_projection_parts`` into one ``[rows, hidden]`` tensor.
        The parameters (and the indexer's stacked ``[wk; weights_proj]``)
        become views of its rows, so the values, the steady-state memory and
        every other path's GEMM operands stay as loaded, and in-place weight
        loads keep it current. Call it before graph capture and before
        anything records the weights' addresses.
        """
        if self.qkv_gate_indexer_weight is not None:
            return self.qkv_gate_indexer_weight
        parts = self.input_projection_parts()
        if len({part.dtype for part in parts}) != 1:
            raise ValueError(
                "the QKV, gate and indexer projection packs one dtype, got "
                f"{[part.dtype for part in parts]}"
            )
        packed = torch.cat([part.data for part in parts])
        offset = 0
        for part in parts:
            rows = part.shape[0]
            part.data = packed[offset : offset + rows]
            offset += rows
        indexer = self.indexer
        if indexer.wk_weights_proj_weight is not None:
            indexer.wk_weights_proj_weight = packed[parts[0].shape[0] :]
        self.qkv_gate_indexer_weight = packed
        return packed

    def decode_weights(self) -> tuple[torch.Tensor, ...]:
        """The weights one decode step reads, in reading order.

        The packed [q_a | kv_a | gate] projection, q_b with the index query
        projection, the index key and head-weight projections (inside the first
        once packed), the absorbed key and value
        projections (once derived) and the o-projection.
        """
        indexer = self.indexer
        queries = (self.q_b_wq_b_weight,)
        if self.q_b_wq_b_weight is None:
            queries = (self.q_b_proj.weight, indexer.wq_b.weight)
        keys = (indexer.wk_weights_proj_weight,)
        if indexer.wk_weights_proj_weight is None:
            keys = (indexer.wk.weight, indexer.weights_proj.weight)
        absorbed = tuple(w for w in (self.w_kc, self.w_vc) if w is not None)
        projection = self.fused_qkv_a_proj_with_mqa.weight
        if self.qkv_gate_indexer_weight is not None:
            projection, keys = self.qkv_gate_indexer_weight, ()
        return (projection, *queries, *keys, *absorbed, self.o_proj.weight)

    def _attend(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        q_a: torch.Tensor,
        latent_cache: torch.Tensor,
        gate: torch.Tensor | None,
        ctx: ForwardContext,
        comm_manager: CommManager,
        *,
        index_key_weights: torch.Tensor | None,
        index_fold: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Sparse attention from the raw a-projection rows.

        ``index_key_weights`` holds the indexer's keys and head weights the
        caller projected with the a-projection, or None for the indexer to
        project them. ``index_fold``: the packed projection wrote the round's
        index keys (``_index_folds_round``), and q_b's projection packs its
        index queries.

        Returns:
            The attention output and the output gate still to apply (None
            when the value projection applied it).
        """
        kv_a = latent_cache[..., : self.kv_lora_rank]
        # An FP8 o_proj gates in its input quant; BF16 gates in the value projection.
        fuse_value_gate = (
            gate is not None
            and self.absorbed_weights_k_major
            and not self.o_proj.supports_fp8_group128_input
        )
        if self._takes_decode_front(ctx, q_a, kv_a, index_key_weights):
            # The decode front normalizes, projects and writes the index keys in the break.
            attn_output = self._sparse_attention(
                positions,
                hidden_states,
                q_a,
                latent_cache,
                ctx,
                comm_manager,
                gate if fuse_value_gate else None,
                None,
                None,
                index_key_weights,
                normalized=False,
            )
            return attn_output, None if fuse_value_gate else gate
        # Normalizes the latent in place and the q latent into q_norm.
        q_norm = torch.empty_like(q_a)
        projected_q = index_query = folded_index_query = None
        # Decode rounds only: a prefill projects wq_b for its rank's top-k share of rows.
        if self.q_b_wq_b_weight is not None and ctx.num_extends == 0:
            # Token-shaped, so it may run before the eager break.
            if self.dcp_gather_projects_query(q_norm, ctx):
                if index_fold:
                    raise RuntimeError(
                        "a folded round's q_b packs its own index queries"
                    )
                # The gather projects q_b itself (dcp_gathered_decode_query).
                index_query = self._normalize_project_query(
                    q_a, kv_a, q_norm, self.indexer.wq_b.weight
                )
            else:
                pack = None
                if index_fold:
                    from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
                        IndexQueryPack,
                    )

                    heads = self.indexer.index_n_heads
                    folded_index_query = (
                        q_a.new_empty((q_a.shape[0], heads, 64), dtype=torch.uint8),
                        q_a.new_empty((q_a.shape[0], heads), dtype=torch.int32),
                    )
                    pack = IndexQueryPack(
                        self.q_b_proj.weight.shape[0], *folded_index_query
                    )
                projected_q, index_query = self._normalize_project_query(
                    q_a, kv_a, q_norm, self.q_b_wq_b_weight, index_query=pack
                ).split(
                    (self.q_b_proj.weight.shape[0], self.indexer.wq_b.weight.shape[0]),
                    dim=-1,
                )
            index_query = index_query.view(
                -1, self.indexer.index_n_heads, self.indexer.index_head_dim
            )
        elif index_fold:
            raise RuntimeError("a folded round projects q_b with the stacked weight")
        else:
            self.fused_qk_layernorm(input_q_a=q_a, input_kv_a=kv_a, output_q_a=q_norm)
        attn_output = self._sparse_attention(
            positions,
            hidden_states,
            q_norm,
            latent_cache,
            ctx,
            comm_manager,
            gate if fuse_value_gate else None,
            projected_q,
            index_query,
            index_key_weights,
            normalized=True,
            folded_index_query=folded_index_query,
        )
        return attn_output, None if fuse_value_gate else gate

    def _normalize_project_query(
        self,
        q_a: torch.Tensor,
        kv_a: torch.Tensor,
        q_norm: torch.Tensor,
        weight: torch.Tensor,
        index_query=None,
    ) -> torch.Tensor:
        """``fused_qk_layernorm`` into ``q_norm`` (``kv_a`` in place), then
        ``q_norm``'s projection through ``weight`` (the stacked [q_b; wq_b] or
        its wq_b rows); one launch, bit for bit, where ``mv_rmsnorm`` serves
        the rows. ``index_query`` (an ``IndexQueryPack``) makes the same
        kernels' calls directly, packing the index queries in them."""
        norms = self.fused_qk_layernorm
        if index_query is not None:
            from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
                gluon_wmma_tdm_dense_gfx1250,
                gluon_wmma_tdm_rmsnorm_dense_gfx1250,
            )

            out = q_a.new_empty((q_a.shape[0], weight.shape[0]))
            if mv_rmsnorm_supported(
                q_a, norms.weight_q_a, weight, kv_a, norms.weight_kv_a
            ):
                return gluon_wmma_tdm_rmsnorm_dense_gfx1250(
                    q_a,
                    norms.weight_q_a,
                    weight,
                    out,
                    q_norm,
                    norms.q_a_norm.variance_epsilon,
                    kv_a,
                    norms.weight_kv_a,
                    index_query=index_query,
                )
            norms(input_q_a=q_a, input_kv_a=kv_a, output_q_a=q_norm)
            return gluon_wmma_tdm_dense_gfx1250(
                q_norm, weight, out=out, split_k=None, index_query=index_query
            )
        if mv_rmsnorm_supported(q_a, norms.weight_q_a, weight, kv_a, norms.weight_kv_a):
            return mv_rmsnorm(
                q_a,
                norms.weight_q_a,
                weight,
                norms.q_a_norm.variance_epsilon,
                q_a.new_empty((q_a.shape[0], weight.shape[0])),
                q_norm,
                kv_a,
                norms.weight_kv_a,
            )
        norms(input_q_a=q_a, input_kv_a=kv_a, output_q_a=q_norm)
        return mm(q_norm, weight)

    def _index_folds_round(self, ctx: ForwardContext, rows: int) -> bool:
        """Whether this decode round's projections write its index keys and
        pack its index queries on CDNA5 (the packed projection's split-K
        reduction and q_b's epilogue), and ``forward_dsa_core`` hands the
        round's MLA prologue to the top-k's scorer launch, where its mxfp4
        branch would otherwise make all three in the fused index-K write.

        That branch runs on every decode round of an mxfp4 plane with key
        LayerNorm and no quantizing write; the projections take it on rounds
        of 8-row requests (the scorers' TDM ring launches, the only ones the
        prologue is checked riding) and 8-64 rows (the counts at which the
        direct calls are checked against mm's and mv_rmsnorm's kernels)
        through the packed projection and the stacked [q_b; wq_b], outside
        breakable captures: rounds without KV placement, and an owned
        top-k's rounds whose prologue rides that top-k's scorer
        (``owned_round_prologue_rides_scorer``), the keys written
        owner-masked. Host values only."""
        if not (
            current_platform().is_cdna5
            and self.qkv_parallel is None
            and self.qkv_gate_indexer_weight is not None
            # A batch-invariant plan keeps mm's planned kernel.
            and self.qkv_gate_indexer_plan is None
            and not self._fused_qkv_a_pad_rows
            and tuple(self.qkv_gate_indexer_weight.shape) == _PACKED_DECODE_K31_SHAPE
            and self.q_b_wq_b_weight is not None
            and self.index_query_mxfp4
            and not self.index_k_write_quantizes_query
            # The fused decode front writes the keys and packs the query itself.
            and self.decode_front is None
            and not self.skip_indexer_topk
            and self.indexer.k_norm is not None
            and rows == 8 * ctx.bs
            and 8 <= rows <= 64
            and ctx.num_extends == 0
        ):
            return False
        backend = ctx.attn_backend
        if isinstance(backend, HybridLinearAttnBackend):
            backend = backend.full_attn_backend
        if (
            ctx.token_to_kv_pool.index_k_format != "mxfp4"
            or is_breakable_capture_active()
        ):
            return False
        if backend.cache_placement(self.attn_mqa) is None:
            return True
        # No fused query gather projects q_b in place of the stacked weight.
        return self.query_gather is None and self.owned_round_prologue_rides_scorer(
            ctx,
            rows,
            self.q_b_wq_b_weight.dtype,
            backend.write_locations(self.attn_mqa, ForwardMode.DECODE),
        )

    def _takes_decode_front(
        self,
        ctx: ForwardContext,
        q_a: torch.Tensor,
        kv_a: torch.Tensor,
        index_key_weights: torch.Tensor | None,
    ) -> bool:
        """Whether this round runs the fused decode front (``_decode_front``).

        A decode round with packed keys and head weights qualifies when
        the front was selected, the layer computes its own top-k,
        the stacked [q_b; wq_b] weight exists,
        the round's index-K write quantizes its query, the front addresses
        the rows, there are at most ``_DECODE_FRONT_MAX_ROWS`` of them, and no
        breakable capture records the round (its eager break would replay the
        capture-time choice over padded rows). A KVP placement's rows are
        written by their owner (``_index_slot_owner``).
        """
        if (
            ctx.num_extends != 0
            or q_a.shape[0] > _DECODE_FRONT_MAX_ROWS
            or self.skip_indexer_topk
            or self.decode_front is None
            or self.q_b_wq_b_weight is None
            or not (self.index_k_write_quantizes_query or self.index_query_mxfp4)
            or index_key_weights is None
            or is_breakable_capture_active()
        ):
            return False
        key, weights = index_key_weights.split(
            (self.indexer.index_head_dim, self.indexer.index_n_heads), dim=-1
        )
        return dsa_cute_dsl.decode_front_rows_supported(q_a, kv_a, key, weights)

    def _decode_front(
        self,
        q_a: torch.Tensor,
        latent_cache: torch.Tensor,
        index_key_weights: torch.Tensor,
        ctx: ForwardContext,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor],
    ]:
        """A decode round's front in one launch, inside the eager break.

        It normalizes ``q_a`` into ``q_norm`` and the latent in place exactly as
        ``fused_qk_layernorm`` does, projects ``q_norm`` through the stacked
        [q_b; wq_b] weight (FP32 accumulation in its own K order), writes the
        round's index keys and quantizes the index query with folded head weights.

        Returns:
            ``(q_norm, projected_q, index_query, written_index_query)``: the
            BF16 ``q_norm``, ``q_b_proj`` rows, ``[T, index_heads,
            index_head_dim]`` index query (views of one projection, as the
            unfused GEMM's split gives them), and the unified
            ``(q_quant, q_scales, folded_weights)`` triple for
            ``forward_dsa_core``.
        """
        indexer = self.indexer
        key, head_weights = index_key_weights.split(
            (indexer.index_head_dim, indexer.index_n_heads), dim=-1
        )
        pool = ctx.token_to_kv_pool
        norms = self.fused_qk_layernorm
        q_b_rows = self.q_b_proj.weight.shape[0]
        q_norm, projected, q_quant, q_scales, folded_weights = self.decode_front(
            q_a,
            latent_cache[..., : self.kv_lora_rank],
            key,
            head_weights,
            q_norm_weight=norms.weight_q_a,
            kv_norm_weight=norms.weight_kv_a,
            norm_eps=norms.q_a_norm.variance_epsilon,
            query_weight=self.q_b_wq_b_weight,
            q_b_rows=q_b_rows,
            key_norm_weight=indexer.k_norm.weight,
            key_norm_bias=indexer.k_norm.bias,
            key_norm_eps=indexer.k_norm.variance_epsilon,
            index_k_cache=pool.get_index_k_buffer(self.attn_mqa.layer_id),
            slots=ctx.attn_backend.write_locations(self.attn_mqa, ForwardMode.DECODE),
            slot_owner=self._index_slot_owner(ctx),
            page_size=pool.index_k_page_size,
            softmax_scale=indexer.weights_softmax_scale,
            index_k_format="mxfp4" if self.index_query_mxfp4 else "fp8_scaled",
            weights_dtype=(
                self.indexer_logits_dtype if self.index_query_mxfp4 else torch.float32
            ),
        )
        projected_q, index_query = projected.split(
            (q_b_rows, self.indexer.wq_b.weight.shape[0]), dim=-1
        )
        index_query = index_query.view(
            -1, indexer.index_n_heads, indexer.index_head_dim
        )
        return (
            q_norm,
            projected_q,
            index_query,
            (q_quant, q_scales, folded_weights),
        )

    def owned_decode_value_weight(self) -> torch.Tensor | None:
        """The absorbed k-major ``w_vc``, or None.

        The KVP combine projects with it as it merges; None while the decode
        weights are not absorbed k-major.
        """
        return self.w_vc if self.absorbed_weights_k_major else None

    def dcp_gather_projects_query(
        self, q_norm: torch.Tensor, ctx: ForwardContext
    ) -> bool:
        """Whether a decode round's gathered query comes from ``q_norm`` in
        the fused gather (``DcpQueryGather.gather_fused``), which projects
        q_b itself. Host values only; ``dcp_gathered_decode_query`` still
        checks the rest and the caller projects q_b where it declines."""
        gather = self.query_gather
        return (
            gather is not None
            and self.packed_q_b is not None
            and self.w_uk_all_heads is not None
            and ctx.num_extends == 0
            and self.attn_mqa.rotary_emb is None
            and not self.head_tp_exchanges(ctx)
            and ctx.query_shard is None
            and gather.serves_fused(q_norm)
        )

    def dcp_gathered_decode_query(
        self,
        q: torch.Tensor | None,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        q_norm: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The fused KVP8 query gather where it serves the round, including
        the prologue's latent write; ``None`` keeps the score-gather rider."""
        if (
            q is not None
            or q_norm is None
            or not self.dcp_gather_projects_query(q_norm, ctx)
        ):
            return None
        gather, w_uk = self.query_gather, self.w_uk_all_heads
        assert gather is not None and w_uk is not None and self.packed_q_b is not None
        rows = q_norm.shape[0]
        query_shape = (
            rows,
            self.num_local_heads,
            self.kv_lora_rank + self.qk_rope_head_dim,
        )
        rider = ctx.attn_backend.dcp_decode_query_rider(
            self.attn_mqa,
            torch.empty(query_shape, dtype=torch.float8_e4m3fn, device="meta"),
        )
        if rider is None or rider.shape != (rows, query_shape[1] * query_shape[2]):
            return None
        cache = self.attn_mqa._local_target(out_cache_loc[:rows], ctx)
        if (
            not isinstance(cache, LatentKVCache)
            or cache.format is not KVCacheFormat.FP8
        ):
            return None
        kv_buffer = cache.kv_cache.squeeze(-2)
        if kv_buffer.dim() == 2:
            kv_buffer = kv_buffer.unsqueeze(1)
        latent_write = dict(
            latent=latent_cache,
            kv_buffer=kv_buffer,
            slots=cache.slots,
            write_mask=cache.write_mask,
            sanitize=cache.sanitize,
        )
        gathered = gather.gather_fused(q_norm, self.packed_q_b, w_uk, **latent_write)
        local = gathered[gather.rank]
        return local, gathered.view(torch.uint8).view(gathered.shape[0], rows, -1)

    def prepare_query_gather(
        self, gather: DcpQueryGather, group: torch.distributed.ProcessGroup
    ) -> bool:
        """Bind the KVP group's query gather and replicate every rank's W_UK
        for it over ``group`` (the KVP group's device process group); a weight
        update re-running it refreshes the replica in place. Collective, before
        graph capture. False where the layer's absorbed query is not the
        gather's."""
        w_kc = self.w_kc
        q_b = self.q_b_proj.weight
        world = gather.world_size
        if (
            w_kc is None
            or w_kc.dtype != torch.bfloat16
            or q_b.dtype != torch.bfloat16
            or world * self.num_local_heads != self.num_heads
            or (self.num_local_heads, self.qk_nope_head_dim, self.kv_lora_rank)
            != (12, 128, 512)
            or self.qk_rope_head_dim != 64
        ):
            return False
        local = w_kc.transpose(1, 2).contiguous()
        saver = TorchMemorySaverAdapter.create(
            enable=global_server_args_dict["enable_memory_saver"],
            device=global_server_args_dict["device"],
        )
        if self.w_uk_all_heads is None:
            with saver.named_region("runtime_states"):
                self.w_uk_all_heads = local.new_empty(
                    (world * local.shape[0], *local.shape[1:])
                )
        torch.distributed.all_gather_into_tensor(
            self.w_uk_all_heads, local, group=group
        )
        self.query_gather = gather
        packed, _ = gather.pack_fused_weights(q_b, self.w_uk_all_heads)
        if self.packed_q_b is None:
            with saver.named_region("runtime_states"):
                self.packed_q_b = torch.empty_like(packed)
        self.packed_q_b.copy_(packed)
        return True

    def _index_slot_owner(
        self, ctx: ForwardContext
    ) -> tuple[int, int, int, int] | None:
        """Return the front's ``slot_owner``, or None for an unplaced cache.

        That is this rank's KVP placement of the round's virtual slots.
        """
        backend = ctx.attn_backend
        if isinstance(backend, HybridLinearAttnBackend):
            backend = backend.full_attn_backend
        placement = backend.cache_placement(self.attn_mqa)
        if placement is None:
            return None
        return (
            placement.block_granularity,
            placement.virtual_block_count,
            len(placement.group),
            placement.rank,
        )

    def project_latent_values(
        self,
        attn_output: torch.Tensor,
        output: torch.Tensor,
        gate: torch.Tensor | None,
    ) -> None:
        if not self.absorbed_weights_k_major:
            return super().project_latent_values(attn_output, output, gate)
        mla_project_value(attn_output, self.w_vc, gate=gate, out=output)

    @break_point
    def _sparse_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        q_latent: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        output_gate: torch.Tensor | None,
        projected_q: torch.Tensor | None,
        index_query: torch.Tensor | None,
        index_key_weights: torch.Tensor | None,
        *,
        normalized: bool,
        folded_index_query: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The eager break: index-K write, top-k, and the sparse cores.

        The cache writes and the data-dependent top-k read the live ``ctx``,
        so every DSA operation stays here, and ``forward_dsa_core`` narrows a
        padded prefill-graph replay to its live rows: the contract
        ``ModelConfig.dsa_padded_prefill_replay`` declares. Anything moved out
        of the break must be token-shaped and read no backend metadata. The
        DSA leaf is the hybrid wrapper's full-attention child.

        ``q_latent`` is ``q_norm`` when ``normalized``; otherwise it is the raw
        q_a rows of a round ``_takes_decode_front`` admitted, the latent is
        still unnormalized, and ``_decode_front`` produces the normalized rows,
        the projections and the index-K write here.
        """
        backend = ctx.attn_backend
        if isinstance(backend, HybridLinearAttnBackend):
            backend = backend.full_attn_backend
        ctx = replace(ctx, attn_backend=backend)
        written_index_query = None
        if not normalized:
            q_latent, projected_q, index_query, written_index_query = (
                self._decode_front(q_latent, latent_cache, index_key_weights, ctx)
            )
        with self.decode_topk_fork.scope(enable=ctx.num_extends == 0):
            return self.forward_dsa_core(
                positions,
                hidden_states,
                q_latent,
                latent_cache,
                ctx,
                comm_manager,
                output_gate=output_gate,
                projected_q=projected_q,
                index_query=index_query,
                index_key_weights=index_key_weights,
                written_index_query=written_index_query,
                folded_index_query=folded_index_query,
            )


class KimiK31ForConditionalGeneration(KimiK3ForConditionalGeneration):
    """Kimi-K3.1 top-level model: the K3 model over a DSA text config."""

    supports_expert_placement: ClassVar[bool] = True

    def __init__(self, config, mapping: Mapping, **kwargs) -> None:
        if not config.text_config.dsa_layer_ids:
            raise ValueError(
                "KimiK31ForConditionalGeneration requires text_config.dsa_config"
            )
        super().__init__(config, mapping, **kwargs)
        # The KVP group's device process group, once the query gather is bound.
        self._query_gather_group: torch.distributed.ProcessGroup | None = None

    def load_weights(self, weights) -> None:
        super().load_weights(weights)
        self._prepare_derived_weights()

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        prepared = super().prepare_communication_runtime(max_num_tokens)
        if self.language_model is not None:
            attn = self.mapping.attn
            reserve_records = (
                attn.kvp_size == 8
                and current_platform().is_cdna5
                and attn.kvp_group == attn.tp_group
                and _decode_verify_width() == 6
            )
            max_rows = max(_decode_graph_rows(), default=0) if reserve_records else 0
            for layer in self.language_model.model.layers:
                if isinstance(layer.self_attn, KimiK31SparseMLAAttention):
                    layer.self_attn.topk_iris_state = layer.k3_comm.iris_state
                    if reserve_records:
                        layer.self_attn._bind_decode_records(max_rows)
        return self._prepare_query_gather() or prepared

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self._prepare_derived_weights()

    def _prepare_derived_weights(self) -> None:
        """Fuse the indexer projections and, after a weight update, refresh
        the KVP group's W_UK and packed q_b replicas in place, which captured
        graphs read. Collective over the KVP group once bound."""
        for attention in self._dsa_attentions():
            attention.prepare_indexer_projections()
            if attention.query_gather is not None:
                attention.prepare_query_gather(
                    attention.query_gather, self._query_gather_group
                )

    def _dsa_attentions(self) -> list[KimiK31SparseMLAAttention]:
        if self.language_model is None:
            return []
        return [
            layer.self_attn
            for layer in self.language_model.model.layers
            if isinstance(layer.self_attn, KimiK31SparseMLAAttention)
        ]

    def _prepare_query_gather(self) -> bool:
        """Create the KVP group's query gather where the decode gathers every
        rank's heads over the attention TP group (a KVP group that is that
        group, on CDNA4) and bind it to the DSA layers with their replicated
        W_UK. Collective over that group, before graph capture."""
        attn = self.mapping.attn
        attentions = self._dsa_attentions()
        if (
            not current_platform().is_cdna4
            or attn.kvp_size != 8
            or attn.kvp_group != attn.tp_group
            or not attentions
            or self._query_gather_group is not None
        ):
            return False
        from tokenspeed_kernel.ops.attention.dsa.query_gather import DcpQueryGather

        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager,
        )

        saver = TorchMemorySaverAdapter.create(
            enable=global_server_args_dict["enable_memory_saver"],
            device=global_server_args_dict["device"],
        )
        with saver.named_region("runtime_states"):
            gather = DcpQueryGather(
                process_group_manager.get_process_group("gloo", attn.kvp_group),
                attn.kvp_rank,
                attn.kvp_size,
                torch.device("cuda", torch.cuda.current_device()),
            )
        group = process_group_manager.get_process_group("nccl", attn.kvp_group)
        bound = [
            attention.prepare_query_gather(gather, group) for attention in attentions
        ]
        self._query_gather_group = group
        return any(bound)


EntryClass = [KimiK31ForConditionalGeneration]
