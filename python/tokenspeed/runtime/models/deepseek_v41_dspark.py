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

"""Checkpoint-local V4.1 DSpark, using the existing fixed-block drafter.

The target supplies HC-mean layer inputs. Three text-only stages share its
embedding/head but have their own 128-expert MoEs and shared experts. Single-pass
HC and FP8 projections use the target implementation; draft attention is dense
within its small context window plus the entire non-causal proposal block, and
runs through the same ``selected_attention`` workspace kernel as the target's
prefill (FlashMLA on sm90+, Triton elsewhere); the fp32 arithmetic stays as the
CPU reference.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import torch
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import rope_inplace
from tokenspeed_kernel.ops.gemm import (
    MV_FP8_WEIGHT_MAX_M,
    dsv4_linear_fp32,
    mv_fp8_weight,
    warmup_fp8_projection,
)
from tokenspeed_kernel.ops.moe import MEGA_GATE_MIN_TOKENS
from tokenspeed_kernel.ops.quantization import (
    plan_rmsnorm_quantize_fp8_group32,
    quantize_fp8_group32_packed_concat,
    rmsnorm_quantize_fp8_group32,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.selection import KernelPlan
from torch import nn
from typing_extensions import override

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_PREFILL_QUERY_TILE,
)
from tokenspeed.runtime.layers.dense.fp8 import fp8_activation_scale_layouts
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.models.deepseek_v41 import (
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
    V41HCJoined,
    _max_forward_tokens,
    _merged,
    _norm,
    _ReferenceFp8LinearMethod,
    _replicated,
    _use_ascend_fp32_vocab_projection,
    _v41_hc_input,
    v41_hc_pre,
    v41_mxfp8_config,
    v41_quantize_fp8,
)
from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
    DSparkVanillaMarkov,
    uses_sampled_dspark_proposals,
)
from tokenspeed.runtime.models.target_capture import TargetCaptureConfigurator
from tokenspeed.runtime.sampling.registry import resolve_sampling_backend_class
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import graph_branches_overlap
from tokenspeed.runtime.utils.env import global_server_args_dict


def _quantized_kv(x: torch.Tensor) -> torch.Tensor:
    """Materialize the reference all-channel FP8/E8M0 KV round trip as BF16."""
    codes, scales = v41_quantize_fp8(x.reshape(-1, x.shape[-1]))
    values = codes.float().unflatten(-1, (-1, 32))
    values = values * scales.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return values.flatten(-2).reshape_as(x).to(x.dtype)


@dataclass(frozen=True)
class _WindowSelection:
    """Stage-invariant addressing of one draft forward's window attention.

    ``page``/``row`` gather the history rows of a paged window field by SWA
    slot (negative slots resolve to the null page's first row and are masked
    through ``indices``). ``indices`` is the int32 ``[batch * block, width]``
    selection into the compact per-request workspace ``[history rows, block
    rows]``: history columns are -1 where the slot is invalid, the block's own
    rows are always visible. Optional ``rope_positions`` holds pre-clamped
    contiguous int32 positions reused by fused attention across every stage.
    All fields come from ``dsv41.dspark_block`` and are shared by every stage.

    Attributes:
        page: Int64 ``[batch, history_width]`` SWA history page indices.
        row: Int64 ``[batch, history_width]`` SWA history row offsets.
        indices: Int32 ``[batch * block, width]`` workspace selection indices.
        rope_positions: Optional prepared int32 RoPE positions for fused
            decode attention.
    """

    page: torch.Tensor
    row: torch.Tensor
    indices: torch.Tensor
    rope_positions: dsv41.PreparedRoPEPositions | None = None


def _write_window_rows(
    window: torch.Tensor, slots: torch.Tensor, values: torch.Tensor
) -> None:
    """Scatter rows into a paged window field, leaving invalid slots untouched.

    Negative slots (padding rows, nonresident positions) resolve to the null
    page, which the cache contract keeps zero; those rows write back the bytes
    already there, so the write stays graph-safe without a data-dependent
    branch and the sentinel page keeps its contents.
    """
    rows_per_page = window.shape[1]
    valid = (slots >= 0).unsqueeze(-1)
    slots = slots.clamp_min(0).long()
    page, row = slots // rows_per_page, slots % rows_per_page
    window[page, row] = torch.where(valid, values.to(window.dtype), window[page, row])


def _fp8_window(window: torch.Tensor) -> torch.Tensor:
    """Return a DSpark window field's FP8 SWA-record view.

    Under the decode monokernel a stage's window holds the target's SWA
    records instead of BF16 rows: uint8 ``[pages, 64, 528]`` (a page's
    ``[64, 512]`` E4M3 codes, then its ``[64, 16]`` E8M0 scales) in the first
    bytes of each BF16 page.
    """
    raw = window.view(torch.uint8)
    return raw.as_strided(
        (window.shape[0], window.shape[1], 528), (raw.stride(0), 528, 1)
    )


@dataclass(frozen=True)
class _PendingWorkspaceHistory:
    """In-flight auxiliary-stream history copy awaiting stream join.

    Attributes:
        buffer: Preallocated ``[batch, history + block, head_dim]`` BF16
            workspace whose history prefix is populated on ``aux_stream``.
        event: Stream event recorded after history copy finishes on
            ``aux_stream``.
        device_module: Accelerator module owning ``event`` and the streams.
        keep_alive: Main-stream tensors read by ``aux_stream``, retained
            until after the main stream waits on ``event``.
    """

    buffer: torch.Tensor
    event: Any
    device_module: Any
    keep_alive: tuple[torch.Tensor, ...]


class _WindowAttention:
    """Borrow one stage's LCM window pages for one forward; no state survives.

    With ``fp8_window`` the window holds FP8 SWA records (:func:`_fp8_window`).
    With ``draft_core`` (the block rows' int64 write slots on the window's
    null page, every row's int32 ``[history, block]`` read slots and their
    lengths) a decode monokernel launches the stage's layer.
    """

    def __init__(
        self,
        positions,
        window,
        history_slots,
        block_size,
        selection,
        request_indices,
        fp8_window=None,
        draft_core=None,
        *,
        pending_history: _PendingWorkspaceHistory | None = None,
    ):
        self.meta = SimpleNamespace(
            positions=positions, request_indices=request_indices
        )
        self.window = window
        self.history_slots = history_slots
        self.block_size = block_size
        self.selection: _WindowSelection = selection
        self.fp8_window = fp8_window
        self.draft_core = draft_core
        self.cache_pool = SimpleNamespace(swa=lambda layer_id: fp8_window)
        self._pending_history: _PendingWorkspaceHistory | None = pending_history

    def decode_swa_slots(self, positions, request_indices, forward_mode):
        return self.draft_core[0]

    def decode_core_inputs(self, layer_id, positions, request_indices, forward_mode):
        return (*self.draft_core[1:], None, None, None)

    def join_pending_history(self) -> None:
        """Order the current stream after any unconsumed history copy."""
        self._consume_pending_history()

    def _consume_pending_history(self) -> torch.Tensor | None:
        """Join an in-flight history copy once and return its workspace."""
        pending = self._pending_history
        if pending is None:
            return None
        self._pending_history = None
        pending.device_module.current_stream().wait_event(pending.event)
        return pending.buffer

    def query_metadata(self, mode):
        return self.meta

    @property
    def supports_fused_attention(self) -> bool:
        return True

    @property
    def supports_mxfp8_output(self) -> bool:
        return False

    @property
    def supports_canonical_fused_decode(self) -> bool:
        # The draft supplies a BF16 window to the workspace attention kernel.
        return True

    @property
    def pads_decode_query_heads(self) -> bool:
        # AMD's workspace kernels take any head count: the gfx950 and gfx1250
        # Gluon dsv41_dense_prefill mask query heads in 16-head groups, and the
        # portable Triton kernel runs one program per head. There the draft's
        # local heads (16 at TP4) skip padding to 64 heads of which 3/4 are
        # zeros. Elsewhere padding stays the default, as before.
        return not current_platform().is_amd

    @property
    def supports_fused_prefill(self) -> bool:
        # The drafter runs its window attention as decode rows only, and
        # forward_v41 below serves the fused path for decode alone. Declaring
        # prefill support here would raise instead of falling back.
        return False

    def write_decode_swa_with_q_norm(self, *args, **kwargs):
        """Decline the fused q norm + SWA write and return None.

        The draft's SWA rows feed its window workspace, not a cache, so the
        layer normalizes the q latent and rotates the query as before.
        """
        return None

    def _workspace(self, swa, positions, swa_rope_cache, swa_norm_weight, swa_norm_eps):
        """Per-request ``[batch, window + block, head_dim]`` BF16 rows.

        History rows are gathered straight from the strided paged field; the
        block rows carry the reference all-channel FP8 round trip, exactly as
        the target writes its own SWA rows.
        """
        batch, block = self.history_slots.shape[0], self.block_size
        workspace = self._consume_pending_history()
        if self.fp8_window is not None:
            history = dsv41.cache_gather(
                self.fp8_window, self.history_slots, "swa", None
            )
            rows = dsv41.dspark_rows(
                swa,
                swa_norm_weight,
                swa_norm_eps if swa_norm_weight is not None else None,
                positions if swa_rope_cache is not None else None,
                swa_rope_cache,
                None,
                None,
                torch.empty_like(swa),
            )
            return torch.cat((history, rows.view(batch, block, -1)), dim=1)
        if swa.device.type in ("cuda", "npu") and swa.shape[-1] == 512:
            if workspace is not None:
                return dsv41.dspark_workspace_current(
                    swa,
                    swa_norm_weight,
                    swa_norm_eps if swa_norm_weight is not None else None,
                    positions if swa_rope_cache is not None else None,
                    swa_rope_cache,
                    workspace,
                    self.selection.page.shape[1],
                    block,
                )
            return dsv41.dspark_workspace(
                swa,
                swa_norm_weight,
                swa_norm_eps if swa_norm_weight is not None else None,
                positions if swa_rope_cache is not None else None,
                swa_rope_cache,
                self.window,
                self.selection.page,
                self.selection.row,
                block,
            )
        if swa_norm_weight is not None:
            raise ValueError("A deferred SWA norm requires 512-wide CUDA rows")
        history = (
            workspace[:, : self.selection.page.shape[1]]
            if workspace is not None
            else self.window[self.selection.page, self.selection.row]
        )
        if swa_rope_cache is not None:
            swa = rope_inplace(swa.clone(), positions, swa_rope_cache, None)
        rows = _quantized_kv(swa)
        return torch.cat((history, rows.reshape(batch, block, -1)), dim=1)

    def forward_v41(
        self,
        q,
        swa,
        *,
        layer_id,
        positions,
        request_indices,
        forward_mode,
        index_q,
        index_weights,
        attn_sink,
        softmax_scale,
        index_process_group,
        swa_rope_cache,
        swa_norm_weight,
        swa_norm_eps,
        fused_decode_groups,
        out_rope_cache=None,
        key_rows,
        fp8_out=None,
        prefill_query_rope_cache=None,
        query_rope_cache=None,
        grouped_decode=None,
    ):
        if grouped_decode is not None:
            raise ValueError("DSpark window attention cannot use a paged decode plan")
        if prefill_query_rope_cache is not None:
            raise ValueError("DSpark window attention only serves decode")
        if query_rope_cache is not None:
            # An unrotated query (deferred by the layer) is rotated in place.
            rope_inplace(q, positions, query_rope_cache, None)
        if key_rows is not None:
            raise ValueError("DSpark window attention does not accept query sharding")
        if index_q is not None or index_weights is not None:
            raise ValueError("DSpark window attention has no indexer")
        if fp8_out is not None and fused_decode_groups is None:
            raise ValueError("An FP8 destination requires fused DSpark attention")
        if fused_decode_groups is not None and (
            not forward_mode.is_decode()
            or swa_rope_cache is None
            or out_rope_cache is not None
        ):
            raise ValueError(
                "Fused DSpark attention requires decode with its RoPE table"
            )
        kv = self._workspace(
            swa, positions, swa_rope_cache, swa_norm_weight, swa_norm_eps
        )
        if fused_decode_groups is not None:
            return dsv41.selected_attention_fp8(
                q,
                None,
                None,
                None,
                None,
                None,
                None,
                attn_sink,
                softmax_scale,
                (
                    self.selection.rope_positions
                    if positions is self.meta.positions
                    and self.selection.rope_positions is not None
                    else positions
                ),
                swa_rope_cache,
                fused_decode_groups,
                kv.view(-1, 1, kv.shape[-1]),
                self.selection.indices,
                positions_nonnegative=False,
                out=fp8_out,
            )
        if q.is_cuda and q.shape[-1] == 512:
            out = self._kernel_forward(q, kv, attn_sink, softmax_scale)
        else:
            out = self._reference_forward(q, kv, attn_sink, softmax_scale)
        if out_rope_cache is not None:
            rope_inplace(out, positions, out_rope_cache, None)
        return out

    def _kernel_forward(self, q, kv, attn_sink, softmax_scale):
        """The target's prefill workspace kernel over ``[history, block]`` rows.

        ``q`` arrives 64/128-head padded from ``rope_pad_query`` with a
        matching ``-inf``-padded sink (only the real heads on AMD, see
        ``pads_decode_query_heads``); the caller slices the real heads. No
        paged cache is involved, so the SWA/global arguments are all None.
        """
        return dsv41.selected_attention(
            q,
            None,
            None,
            None,
            None,
            None,
            None,
            attn_sink,
            softmax_scale,
            None,
            V41_PREFILL_QUERY_TILE,
            None,
            kv.view(-1, 1, kv.shape[-1]),
            self.selection.indices,
            lse=None,
        )

    def _reference_forward(self, q, kv, attn_sink, softmax_scale):
        """FP32 reference arithmetic for CPU and non-512 head dims."""
        batch, block = self.history_slots.shape[0], self.block_size
        queries = q.reshape(batch, block, q.shape[-2], q.shape[-1])
        scores = torch.einsum("bqhd,bkd->bhqk", queries.float(), kv.float())
        scores *= softmax_scale
        visible = self.history_slots >= 0
        valid = torch.cat((visible, visible.new_ones((batch, block))), dim=1)
        scores.masked_fill_(~valid[:, None, None, :], -torch.inf)
        sink = attn_sink[None, :, None, None].expand(batch, -1, block, 1)
        probs = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
        out = torch.einsum("bhqk,bkd->bqhd", probs, kv.float())
        return out.reshape_as(q).to(q.dtype)


class DeepseekV41DSparkModel(DeepseekV41Model):
    def local_base_logits(
        self,
        hidden_states: torch.Tensor,
        head: torch.Tensor,
        fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute local-shard base logits from the shared BF16 LM head.

        Non-CDNA5 CUDA paths emit BF16 logits outside ``BITWISE_ENVELOPES``
        to halve base-logit memory bandwidth while keeping FP32 tensor-core
        accumulation inside the GEMM and Markov softmax kernels. Bitwise
        envelopes, DeepInfer, Ascend, CDNA5, and the CPU reference keep FP32
        outputs, including the Markov bias before it is added to base logits.
        With ``fp8`` (an E4M3 copy of ``head`` and its row scales) up to
        ``MV_FP8_WEIGHT_MAX_M`` rows read the copy instead (``mv_fp8_weight``,
        FP32 sums and output): half the bytes.

        Args:
            hidden_states: Draft hidden activations ``[..., hidden_size]``.
            head: Rank-2 vocabulary shard weight matching
                ``hidden_states.dtype``.
            fp8: Optional E4M3 copy of ``head`` and its FP32 row scales.

        Returns:
            Base logits tensor ``[..., local_vocab]`` in BF16 (CUDA outside
            ``BITWISE_ENVELOPES`` and DeepInfer with BF16 inputs, unless
            ``fp8`` serves the rows) or FP32 otherwise.
        """
        if head.ndim != 2 or head.dtype != hidden_states.dtype:
            raise ValueError(
                "DSpark base logits need a rank-2 head in the hidden dtype; got "
                f"{tuple(head.shape)} {head.dtype} for {hidden_states.dtype}."
            )
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        if _use_ascend_fp32_vocab_projection(head) or (
            flat.is_cuda and current_platform().is_cdna5
        ):
            logits = dsv4_linear_fp32(flat, head, override=None, solution=None)
        elif flat.is_cuda and fp8 is not None and flat.shape[0] <= MV_FP8_WEIGHT_MAX_M:
            logits = flat.new_empty(flat.shape[0], head.shape[0], dtype=torch.float32)
            mv_fp8_weight(flat, fp8[0], fp8[1], logits)
        elif flat.is_cuda:
            # dsv4_linear_fp32's NVIDIA kernels are router GEMMs sized for
            # expert counts, not a vocabulary shard. DeepInfer and bitwise
            # envelopes retain FP32; other paths halve logits memory traffic.
            if (
                global_server_args_dict["numerics"] in BITWISE_ENVELOPES
                or resolve_sampling_backend_class(
                    global_server_args_dict["sampling_backend"]
                ).dspark_requires_fp32_base_logits
                or flat.dtype != torch.bfloat16
            ):
                logits = torch.mm(flat, head.T, out_dtype=torch.float32)
            else:
                logits = torch.mm(flat, head.T)
        else:
            logits = flat.float() @ head.float().T
        return logits.view(*hidden_states.shape[:-1], head.shape[0])

    def __init__(self, config, mapping, quant_config, prefix):
        if mapping.pp_size != 1:
            raise NotImplementedError("V4.1 DSpark requires PP=1")
        stages = int(config.dspark_num_stages)
        block_size = int(config.dspark_block_size)
        taps = tuple(config.dspark_target_layer_ids)
        if (
            stages != config.num_nextn_predict_layers
            or stages < 1
            or block_size < 1
            or block_size >= config.sliding_window
            or not taps
            or tuple(sorted(set(taps))) != taps
            or taps[0] < 0
            or taps[-1] >= config.num_hidden_layers
        ):
            raise ValueError("Invalid V4.1 DSpark stage/block/capture configuration")
        if not 0 <= config.dspark_noise_token_id < config.vocab_size:
            raise ValueError("DSpark noise token must belong to the target vocabulary")
        if config.dspark_markov_rank < 1:
            raise ValueError("DSpark requires a positive Markov rank")
        draft = copy(config)
        draft.num_hidden_layers = stages
        draft.n_routed_experts = config.dspark_n_routed_experts
        draft.num_experts_per_tok = config.dspark_num_experts_per_tok

        draft.engram_layer_ids = []
        draft.kv_source_layer_ids = []
        draft.index_source_layer_ids = []
        draft.compress_ratios = [0] * stages
        super().__init__(draft, mapping, quant_config, prefix, host_table=False)
        self.num_stages = stages
        self.block_size = block_size
        self.target_layer_ids = taps
        self.hidden_size = config.hidden_size
        self.noise_token_id = config.dspark_noise_token_id
        self.attention_params = {"head_dim": config.head_dim}
        self.main_proj = _replicated(
            len(taps) * config.hidden_size,
            config.hidden_size,
            torch.bfloat16,
            v41_mxfp8_config(quant_config),
            add_prefix("main_proj", prefix),
        )
        self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._main_norm_quant_plan: KernelPlan | None = None
        # Every stage's wkv shard side by side: the context write needs only
        # the KV columns of each stage's wq_a_wkv, so one GEMM serves all
        # stages without computing their wq_a columns.
        self.context_wkv = _merged(
            config.hidden_size,
            [config.head_dim] * stages,
            torch.bfloat16,
            v41_mxfp8_config(quant_config),
            add_prefix("context_wkv", prefix),
        )
        # Every rank looks up the previous token locally.
        self.markov_embedding = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.dspark_markov_rank,
            params_dtype=torch.bfloat16,
            org_num_embeddings=None,
            padding_size=64,
            quant_config=None,
            prefix=add_prefix("markov_embedding", prefix),
        )
        # Sampled drafts apply the Markov correction over the full vocabulary.
        backend_name = global_server_args_dict["sampling_backend"]
        replicated = mapping.attn.tp_size > 1 and uses_sampled_dspark_proposals(
            resolve_sampling_backend_class(backend_name)
        )
        self.markov_projection = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.dspark_markov_rank,
            bias=False,
            params_dtype=torch.bfloat16,
            org_num_embeddings=None,
            # DP owners receive only real vocabulary columns, even with a sharded head.
            padding_size=1 if mapping.attn.has_dp else 64,
            quant_config=None,
            prefix=add_prefix("markov_projection", prefix),
            tp_rank=None if replicated else mapping.attn.tp_rank,
            tp_size=None if replicated else mapping.attn.tp_size,
            tp_group=None if replicated else mapping.attn.tp_group,
            use_presharded_weights=False,
        )
        self.markov_head = DSparkVanillaMarkov(
            self.markov_embedding, self.markov_projection
        )
        # Static verify-all loads this head but does not use confidence truncation.
        self.confidence_projection = nn.Linear(
            config.hidden_size + config.dspark_markov_rank,
            1,
            bias=False,
            device=self.norm.weight.device,
            dtype=torch.float32,
        )
        self._workspace_device_module: Any | None = (
            torch.get_device_module(self.aux_stream.device)
            if self.aux_stream is not None
            else None
        )
        self._workspace_fork_event: Any | None = (
            self._workspace_device_module.Event()
            if self._workspace_device_module is not None
            else None
        )
        self._workspace_join_event: Any | None = (
            self._workspace_device_module.Event()
            if self._workspace_device_module is not None
            else None
        )

    @torch.no_grad()
    def prepare_context_projection(self) -> None:
        """Plan fused ``main_norm`` FP8 quantization after weights are final."""
        if (
            self.context_wkv.weight.is_cuda
            and isinstance(self.context_wkv.quant_method, _ReferenceFp8LinearMethod)
            and self.context_wkv.weight.dtype == torch.float8_e4m3fn
            and self.main_norm.weight.dtype == torch.bfloat16
            and (
                current_platform().is_nvidia
                or current_platform().is_cdna4
                or current_platform().is_cdna5
            )
        ):
            self._main_norm_quant_plan = plan_rmsnorm_quantize_fp8_group32(
                torch.bfloat16, solution="triton"
            )
        else:
            self._main_norm_quant_plan = None

    def _context_wkv_scale_layout(self) -> str:
        """Return the group-32 activation scale layout ``context_wkv`` reads."""
        method = self.context_wkv.quant_method
        if (
            isinstance(method, _ReferenceFp8LinearMethod)
            and method.projection_weight_scales is not None
            and method.projection_weight_scales.dtype == torch.int16
            and self.hidden_size % 64 == 0
        ):
            return "packed_int16"
        layouts = fp8_activation_scale_layouts(self.context_wkv)
        if "packed" in layouts and self.hidden_size % 128 == 0:
            return "packed"
        return "swizzled" if "swizzled" in layouts else "canonical"

    def _uses_fused_main_norm_fp8(self, projected: torch.Tensor) -> bool:
        """Whether ``main_norm`` fuses with ``context_wkv`` FP8 quantization."""
        return (
            projected.device.type in ("cuda", "npu")
            and projected.dtype == torch.bfloat16
            and projected.stride(-1) == 1
            and projected.shape[-1] > 0
            and projected.shape[-1] % 32 == 0
            and self.main_norm.weight.dtype == torch.bfloat16
            and self.main_norm.weight.is_contiguous()
            and isinstance(self.context_wkv.quant_method, _ReferenceFp8LinearMethod)
            and self.context_wkv.weight.dtype == torch.float8_e4m3fn
        )

    def _uses_packed_main_proj(self, sample: torch.Tensor) -> bool:
        """Return whether ``main_proj`` uses packed-scale ``fp8_projection``."""
        return (
            sample.is_cuda
            and sample.dtype == torch.bfloat16
            and sample.stride(-1) == 1
            and self.hidden_size > 0
            and self.hidden_size % 128 == 0
            and isinstance(self.main_proj.quant_method, _ReferenceFp8LinearMethod)
            and self.main_proj.weight.dtype == torch.float8_e4m3fn
            and "packed" in fp8_activation_scale_layouts(self.main_proj)
        )

    def _project_main_taps(
        self, captured: torch.Tensor | Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Run ``main_proj`` from a packed tensor or raw per-layer tap sequence.

        When ``main_proj`` holds packed DeepGEMM scales, quantizes directly into
        MN-major packed UE8M0 FP8 (writing multi-tap inputs straight into their
        column slices without an intermediate ``torch.cat``) and dispatches
        ``fp8_projection`` instead of FlashInfer swizzled quantization + GEMM.

        Args:
            captured: Captured target hidden taps ``[..., taps * hidden_size]``
                or a sequence of ``[tokens, hidden_size]`` tap tensors.

        Returns:
            Projected tensor ``[tokens, hidden_size]`` before ``main_norm``.
        """
        expected_width = len(self.target_layer_ids) * self.hidden_size
        if isinstance(captured, torch.Tensor):
            if captured.shape[-1] != expected_width:
                raise ValueError("V4.1 DSpark capture width does not match target taps")
            taps: tuple[torch.Tensor, ...] = (captured.reshape(-1, expected_width),)
        else:
            taps = tuple(captured)
            if len(taps) != len(self.target_layer_ids):
                raise ValueError("V4.1 DSpark capture count does not match target taps")
            rows = taps[0].shape[0]
            for tap in taps:
                if tap.ndim != 2 or tap.shape != (rows, self.hidden_size):
                    raise ValueError(
                        "V4.1 DSpark capture width does not match target taps"
                    )
        if all(self._uses_packed_main_proj(tap) for tap in taps):
            codes, scales = quantize_fp8_group32_packed_concat(
                taps,
                enable_pdl=pdl_enabled(),
            )
            projected, _ = self.main_proj(
                codes,
                block_scale=scales,
                output_dtype=taps[0].dtype,
            )
            return projected
        packed = taps[0] if len(taps) == 1 else torch.cat(taps, dim=-1)
        projected, _ = self.main_proj(
            packed.reshape(-1, expected_width),
            block_scale=None,
            output_dtype=None,
        )
        return projected

    def _context_kv(
        self, captured: torch.Tensor | Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Project captured target taps into concatenated per-stage KV rows.

        Args:
            captured: Captured target hidden taps ``[..., taps * hidden_size]``
                or a sequence of ``[tokens, hidden_size]`` tap tensors.

        Returns:
            Projected context KV tensor ``[tokens, stages * head_dim]``.
        """
        projected = self._project_main_taps(captured)
        if self._uses_fused_main_norm_fp8(projected):
            _, codes, scales = rmsnorm_quantize_fp8_group32(
                projected,
                self.main_norm.weight,
                self.main_norm.variance_epsilon,
                scale_layout=self._context_wkv_scale_layout(),
                return_normalized=False,
                override=None,
                solution="triton" if projected.is_cuda else None,
                plan=self._main_norm_quant_plan,
            )
            kv, _ = self.context_wkv(
                codes,
                block_scale=scales,
                output_dtype=projected.dtype,
            )
            return kv
        main_x = _norm(projected, self.main_norm)
        kv, _ = self.context_wkv(main_x, block_scale=None, output_dtype=None)
        return kv

    def _main_input(self, captured):
        if captured.shape[-1] != len(self.target_layer_ids) * self.hidden_size:
            raise ValueError("V4.1 DSpark capture width does not match target taps")
        projected, _ = self.main_proj(
            captured.reshape(-1, captured.shape[-1]),
            block_scale=None,
            output_dtype=None,
        )
        return _norm(projected, self.main_norm)

    def _main_kv(self, attention, kv, positions):
        """Reference chain for one stage's context rows: kv_norm, RoPE, FP8 round trip."""
        return _quantized_kv(
            attention.rotary_emb(_norm(kv, attention.kv_norm), positions, False)
        )

    def prepare_context_rope_tables(
        self, device: torch.device
    ) -> tuple[torch.Tensor, ...]:
        """Prepare and return each stage's RoPE cosine/sine table on ``device``.

        Args:
            device: Target CUDA or NPU device for the context-write tables.

        Returns:
            Tuple of FP32 RoPE tables, one per draft stage.
        """
        tables = []
        for layer in self.layers:
            rotary = layer.attn.rotary_emb
            if device.type == "npu":
                tables.append(rotary.prepare_prefill_table(device))
            else:
                rotary._prepare_cache(device)
                tables.append(rotary.cos_sin_cache)
        return tuple(tables)

    def write_context_kv(
        self,
        captured_hidden_states: torch.Tensor | Sequence[torch.Tensor],
        positions: torch.Tensor,
        slots: torch.Tensor,
        cache_pool,
        *,
        windows: Sequence[torch.Tensor] | None = None,
        rope_tables: Sequence[torch.Tensor] | None = None,
    ) -> None:
        """Write every stage's window row for the target rows at ``slots``.

        Rows are position-pure functions of the captured hidden state, so the
        same call seeds prefill chunks and refreshes verify rows; the target's
        SWA slots address them.

        Args:
            captured_hidden_states: Target tap rows ``[tokens, taps * hidden]``
                or a sequence of ``[tokens, hidden]`` per-tap tensors.
            positions: Token positions ``[tokens]``.
            slots: Physical SWA write slots ``[tokens]``.
            cache_pool: Cache pool exposing ``dspark_kv(stage)`` views.
            windows: Optional pre-resolved per-stage window views from
                ``cache_pool`` (resolved on the main stream before side-stream
                execution so layerwise load waits stay on the main stream).
            rope_tables: Optional pre-resolved per-stage RoPE tables.

        Returns:
            None; updates each stage's context window in place.
        """
        if isinstance(captured_hidden_states, torch.Tensor):
            if captured_hidden_states.numel() == 0:
                return
        elif not captured_hidden_states or captured_hidden_states[0].numel() == 0:
            return
        positions = positions.reshape(-1)
        slots = slots.reshape(-1)
        stage_windows = (
            tuple(cache_pool.dspark_kv(stage) for stage in range(len(self.layers)))
            if windows is None
            else tuple(windows)
        )
        if len(stage_windows) != len(self.layers):
            raise ValueError("DSpark window count must match draft stage count")
        if self.config.decode_monokernel:
            # Each stage's window holds the target's FP8 SWA records: one
            # launch writes them all when the context launch serves the rows,
            # else each stage runs its own row chain.
            records = tuple(_fp8_window(window) for window in stage_windows)
            monokernel = self.monokernel
            if monokernel is not None and monokernel.draft_context(
                captured_hidden_states.reshape(-1, captured_hidden_states.shape[-1]),
                positions,
                slots,
                records,
            ):
                return
            kv = self._context_kv(captured_hidden_states)
            head_dim = self.attention_params["head_dim"]
            for stage, (layer, record) in enumerate(
                zip(self.layers, records, strict=True)
            ):
                stage_kv = kv[:, stage * head_dim : (stage + 1) * head_dim]
                rotary = layer.attn.rotary_emb
                rotary._prepare_cache(kv.device)
                dsv41.swa_rope_scatter(
                    stage_kv,
                    positions,
                    rotary.cos_sin_cache,
                    record,
                    slots,
                    "swa",
                    None,
                    layer.attn.kv_norm.weight,
                    layer.attn.kv_norm.variance_epsilon,
                )
            return
        kv = self._context_kv(captured_hidden_states)
        head_dim = self.attention_params["head_dim"]
        if kv.device.type in ("cuda", "npu") and head_dim == 512:
            tables = (
                self.prepare_context_rope_tables(kv.device)
                if rope_tables is None
                else tuple(rope_tables)
            )
            if len(tables) != len(self.layers):
                raise ValueError("DSpark RoPE table count must match draft stage count")
            norm_weights = tuple(layer.attn.kv_norm.weight for layer in self.layers)
            norm_eps = self.layers[0].attn.kv_norm.variance_epsilon
            if any(
                layer.attn.kv_norm.variance_epsilon != norm_eps for layer in self.layers
            ):
                raise ValueError("DSpark stages must share kv_norm epsilon")
            rope_table = tables[0]
            if any(
                table.data_ptr() != rope_table.data_ptr()
                or table.shape != rope_table.shape
                or table.stride() != rope_table.stride()
                or table.dtype != rope_table.dtype
                or table.device != rope_table.device
                for table in tables[1:]
            ):
                raise ValueError("DSpark stages must share one RoPE table")
            dsv41.dspark_rows_multi(
                kv,
                norm_weights,
                norm_eps,
                positions,
                rope_table,
                stage_windows,
                slots,
            )
            return
        for stage, (layer, window) in enumerate(
            zip(self.layers, stage_windows, strict=True)
        ):
            stage_kv = kv[:, stage * head_dim : (stage + 1) * head_dim]
            _write_window_rows(
                window, slots, self._main_kv(layer.attn, stage_kv, positions)
            )

    def _start_workspace_history(
        self,
        window: torch.Tensor,
        selection: _WindowSelection,
        block_size: int,
    ) -> _PendingWorkspaceHistory | None:
        """Fork one stage's history copy onto ``aux_stream`` when eligible.

        History rows depend only on ``window`` (already written by
        ``write_context_kv``) and ``selection.page``/``selection.row`` (from
        ``dspark_block``), so the copy can overlap with the stage's mHC and
        QKV projections on the main stream and join before attention.

        Args:
            window: Stage context window ``[pages, page_rows, head_dim]``.
            selection: Shared draft-block history addressing.
            block_size: Current-block row count per request.

        Returns:
            Pending history handle when launched on ``aux_stream``, or
            ``None`` when inline workspace assembly should be used instead.
        """
        aux_stream = self.aux_stream
        device_module = self._workspace_device_module
        fork_event = self._workspace_fork_event
        join_event = self._workspace_join_event
        batch, history = selection.page.shape
        if (
            aux_stream is None
            or device_module is None
            or fork_event is None
            or join_event is None
            or batch == 0
            or history == 0
            or window.device != aux_stream.device
            or window.shape[-1] != 512
            or window.dtype != torch.bfloat16
            or not graph_branches_overlap()
        ):
            return None
        workspace = torch.empty(
            (batch, history + block_size, window.shape[-1]),
            dtype=window.dtype,
            device=window.device,
        )
        main_stream = device_module.current_stream()
        fork_event.record(main_stream)
        # Keep_alive holds every main-stream operand until forward_backbone
        # joins join_event (including on error), so neither eager nor captured
        # runs need record_stream (matching _share_hc_residual's eager policy).
        with device_module.stream(aux_stream):
            aux_stream.wait_event(fork_event)
            dsv41.dspark_workspace_history(
                window,
                selection.page,
                selection.row,
                workspace,
            )
            join_event.record(aux_stream)
        return _PendingWorkspaceHistory(
            buffer=workspace,
            event=join_event,
            device_module=device_module,
            keep_alive=(window, selection.page, selection.row, workspace),
        )

    def forward_backbone(
        self,
        bonus_token_ids,
        start_pos,
        history_slots,
        cache_pool,
        ctx,
        *,
        confidence_hidden_out: torch.Tensor | None = None,
    ):
        """Return normalized [batch, proposals, hidden] for a DSpark block.

        ``history_slots`` addresses positions ``start_pos-127..start_pos`` in
        every stage's window; the anchor row at ``start_pos`` was written as a
        verify row before this call. Optional ``confidence_hidden_out`` captures
        the HC-combined features before final normalization for the checkpoint
        confidence head; the returned drafting features remain normalized.
        """
        batch = bonus_token_ids.numel()
        block_size = ctx.output_layout.decode_width
        if not 1 <= block_size <= self.block_size:
            raise ValueError("DSpark proposal count exceeds the trained block")
        monokernel = self.monokernel
        core = (
            monokernel is not None
            and block_size == monokernel.draft_block
            and batch * block_size in monokernel.rows
        )
        # The monokernel's cache reads: every row reads its request's
        # history, then its block rows (written with the block's inputs).
        reads = (
            torch.empty(
                (batch * block_size, history_slots.shape[1] + block_size),
                dtype=torch.int32,
                device=history_slots.device,
            )
            if core
            else None
        )
        # Every stage's window field shares the SWA page geometry, so the
        # history addressing, prepared RoPE positions, and workspace selection
        # are built once and shared across all stages.
        rope_positions = torch.empty(
            (batch * block_size,), dtype=torch.int32, device=bonus_token_ids.device
        )
        ids, positions, pre_mix, request_indices, page, row, indices = (
            dsv41.dspark_block(
                bonus_token_ids,
                start_pos,
                history_slots,
                self.noise_token_id,
                cache_pool.dspark_kv(0).shape[1],
                self.config.hc_mult,
                block_size,
                # The monokernel's cache reads, when its launches run the block.
                **({"reads": reads} if reads is not None else {}),
                rope_positions=rope_positions,
            )
        )
        selection = _WindowSelection(
            page, row, indices, dsv41.PreparedRoPEPositions(rope_positions)
        )
        rows = batch * block_size
        gate_rows = None
        live_token_mask = None
        if self.random_decode_gate:
            # Short windows have trailing padding. A live window contains its
            # anchor, whereas a filler request has no valid slot at all.
            valid = (history_slots >= 0).any(dim=1).repeat_interleave(block_size)
            gate_rows = self._make_gate_rows(valid, random=True)
        elif (
            rows >= MEGA_GATE_MIN_TOKENS
            and bonus_token_ids.is_cuda
            and torch.cuda.is_current_stream_capturing()
            and self.layers
            and self.layers[0]._admits_mega_moe_fp8_staging(
                rows,
                decode_hc=ctx.forward_mode.is_decode(),
                is_cuda=bonus_token_ids.is_cuda,
                device=bonus_token_ids.device,
            )
            and self.layers[0].ffn.gate.weight.device == bonus_token_ids.device
            and self.layers[0].ffn._fused_router_kwargs(None) is not None
        ):
            live_token_mask = (
                (history_slots >= 0)
                .any(dim=1)
                .repeat_interleave(block_size)
                .contiguous()
            )
        h = None
        if self.config.decode_monokernel and self.monokernel is not None:
            # Every row read from its owner's shard, repeated a stream.
            h = self.monokernel.embed(ids, self.config.hc_mult)
        if h is None:
            h = self.embed_tokens(ids)
            h = h[:, None, :].repeat(1, self.config.hc_mult, 1)
        pending_post = None
        draft_core = None
        if core:
            slots, _, lens = (
                t[: batch * block_size] for t in monokernel.draft_geometry
            )
            draft_core = (slots, reads, lens)
            monokernel.start_step()
        fp8 = self.config.decode_monokernel
        # The last launch ends with the final norm, unless the confidence head
        # reads the features before it.
        join_last = draft_core is not None and confidence_hidden_out is None
        for stage, layer in enumerate(self.layers):
            window = cache_pool.dspark_kv(stage)
            backend = _WindowAttention(
                positions,
                window,
                history_slots,
                block_size,
                selection,
                request_indices,
                _fp8_window(window) if fp8 else None,
                draft_core,
                # An FP8 record window has no BF16 history rows to copy ahead.
                pending_history=(
                    None
                    if fp8
                    else self._start_workspace_history(window, selection, block_size)
                ),
            )
            try:
                h, pre_mix, pending_post, _, _ = layer(
                    h,
                    pre_mix,
                    positions,
                    image_mask=None,
                    ctx=replace(ctx, attn_backend=backend),
                    pending_post=pending_post,
                    allow_ffn_reduce_fusion=stage + 1 < len(self.layers) or join_last,
                    capture_input=False,
                    # The draft has no Engram layers.
                    engram_prefetch=None,
                    **({"gate_rows": gate_rows} if gate_rows is not None else {}),
                    **(
                        {"live_token_mask": live_token_mask}
                        if live_token_mask is not None
                        else {}
                    ),
                )
            finally:
                backend.join_pending_history()
        if draft_core is not None:
            monokernel.finish_step()
        if isinstance(pending_post, V41HCJoined):
            # The last launch ended with the final norm.
            return pending_post.x.reshape(batch, block_size, -1)
        if pending_post is not None:
            h = pending_post.finish(h)
        if confidence_hidden_out is None:
            return _v41_hc_input(h, pre_mix, self.norm).reshape(batch, block_size, -1)
        combined = v41_hc_pre(h, pre_mix)
        features = combined.reshape(batch, block_size, -1)
        if (
            confidence_hidden_out.shape != features.shape
            or confidence_hidden_out.dtype != combined.dtype
            or confidence_hidden_out.device != combined.device
        ):
            raise ValueError("DSpark confidence capture must match pre-norm features")
        confidence_hidden_out.copy_(features)
        return _norm(combined, self.norm).reshape(batch, block_size, -1)

    def confidence_logits(
        self, hidden_before_norm: torch.Tensor, previous_token_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return the checkpoint's FP32 confidence scores, without calibration.

        Features are [batch, block, hidden] from ``confidence_hidden_out``.
        Predecessor IDs are [batch, block]: anchor followed by all sampled draft
        tokens except the last. They address the replicated Markov embedding,
        so this projection needs no vocabulary gather. The scores are raw logits,
        not normalized token probabilities or permission to bypass verification.
        """
        if (
            hidden_before_norm.ndim != 3
            or not 1 <= hidden_before_norm.shape[1] <= self.block_size
            or hidden_before_norm.shape[2] != self.config.hidden_size
            or previous_token_ids.shape != hidden_before_norm.shape[:2]
            or previous_token_ids.dtype not in (torch.int32, torch.int64)
            or previous_token_ids.device != hidden_before_norm.device
        ):
            raise ValueError(
                "DSpark confidence requires aligned block features and predecessor IDs"
            )
        markov = self.markov_embedding(previous_token_ids)
        features = torch.cat(
            (hidden_before_norm, markov.to(hidden_before_norm.dtype)), dim=-1
        )
        return self.confidence_projection(features.float()).squeeze(-1)


class DeepseekV41ForCausalLMDSpark(DeepseekV41ForCausalLM, TargetCaptureConfigurator):
    """Strict mtp-only adapter sharing embedding/head with its V4.1 target."""

    # Match the target-only blacklist: proposals stay unmasked; target verify
    # still rejects them through the target's masked distribution.
    logits_processor_cls = LogitsProcessor
    # It shares the target head's E4M3 copy (set_embed_and_head_module).
    fp8_head = False

    supports_draft_eplb = True

    def configure_target(self, target_model, target_config) -> None:
        """Install the checkpoint's target taps before draft execution exists."""
        del target_config
        target_model.set_dspark_layers_to_capture(list(self.model.target_layer_ids))

    def __init__(self, config, mapping, quant_config):
        super().__init__(
            config=config,
            mapping=mapping,
            quant_config=quant_config,
            is_multimodal_active=False,
            mm_attention_backend=None,
        )

    def resolve_model(self, config, mapping, quant_config, prefix):
        return DeepseekV41DSparkModel(
            config.text_config,
            mapping,
            quant_config,
            add_prefix("model", prefix),
        )

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        location = super().get_model_config_for_expert_location(config)
        location.num_layers = config.text_config.dspark_num_stages
        location.num_logical_experts = config.text_config.dspark_n_routed_experts
        return location

    @classmethod
    @override
    def get_routed_expert_shape(cls, config):
        """The DSpark draft's routed-expert shape: the target's widths with
        ``dspark_n_routed_experts`` experts and ``dspark_num_experts_per_tok``
        per token."""
        return replace(
            super().get_routed_expert_shape(config),
            num_experts=config.text_config.dspark_n_routed_experts,
            top_k=config.text_config.dspark_num_experts_per_tok,
        )

    def get_hot_token_id(self):
        return None

    def set_embed_and_head(self, embed, head) -> None:
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head

    def set_embed_and_head_module(self, embed, lm_head) -> None:
        if lm_head.weight is None:
            raise ValueError("Draft model requires the target's lm_head weight.")
        self.set_embed_and_head(embed, lm_head.weight)
        # Share the target head's E4M3 copy; the target refreshes it in place.
        if isinstance(lm_head, ParallelLMHead) and isinstance(
            self.lm_head, ParallelLMHead
        ):
            self.lm_head.fp8_weight = lm_head.fp8_weight
            self.lm_head.fp8_scale = lm_head.fp8_scale

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        return name.removeprefix("model.").startswith("mtp.")

    def _checkpoint_targets(self):
        targets = super()._checkpoint_targets()
        # These tensors are bound from the target before the drafter is constructed.
        del targets["embed.weight"]
        del targets["head.weight"]
        # context_wkv gathers one shard per stage; load_weights presents each
        # stage's checkpoint wkv tensor under a stage-qualified name.
        for field in ("weight", "scale"):
            merged = targets.pop(f"context_wkv.{field}", None)
            if merged is not None:
                for stage in range(self.model.num_stages):
                    targets[f"context_wkv.{stage}.{field}"] = (merged[0], stage)
        return targets

    def load_weights(self, weights, **kwargs) -> None:
        """Load all local mtp constituents through V4.1's exact FP8/FP4 loader."""

        def mapped():
            for raw_name, tensor in weights:
                name = raw_name.removeprefix("model.")
                match = re.fullmatch(r"mtp\.(\d+)\.(.+)", name)
                if match is None or int(match[1]) >= self.model.num_stages:
                    raise ValueError(
                        f"Unexpected V4.1 DSpark checkpoint tensor: {raw_name}"
                    )
                stage, suffix = int(match[1]), match[2]
                wkv = re.fullmatch(r"attn\.wkv\.(weight|scale)", suffix)
                if wkv is not None:
                    # The context write's merged projection loads the same
                    # shard as this stage's own wq_a_wkv.
                    yield f"context_wkv.{stage}.{wkv[1]}", tensor
                if stage == 0 and suffix.startswith(("main_proj.", "main_norm.")):
                    name = suffix
                elif stage == self.model.num_stages - 1 and suffix == "norm.weight":
                    name = suffix
                elif stage == self.model.num_stages - 1 and suffix in (
                    "markov_head.embed.weight",
                    "markov_head.head.weight",
                    "confidence_head.proj.weight",
                ):
                    name = {
                        "markov_head.embed.weight": "markov_embedding.weight",
                        "markov_head.head.weight": "markov_projection.weight",
                        "confidence_head.proj.weight": "confidence_projection.weight",
                    }[suffix]
                else:
                    name = f"layers.{stage}.{suffix}"
                yield name, tensor

        super().load_weights(mapped(), **kwargs)

    @override
    def post_load_weights(self) -> None:
        """Prepare DSpark linear scales and the fused ``main_norm`` plan."""
        super().post_load_weights()
        self.model.prepare_context_projection()

    @override
    def post_quant_warmup(self) -> None:
        """Warm base V4.1 and DSpark's packed context projections."""
        super().post_quant_warmup()
        max_tokens = _max_forward_tokens()
        main_proj = self.model.main_proj
        if (
            main_proj.weight.is_cuda
            and isinstance(main_proj.quant_method, _ReferenceFp8LinearMethod)
            and main_proj.weight.dtype == torch.float8_e4m3fn
            and self.model.hidden_size % 128 == 0
            and "packed" in fp8_activation_scale_layouts(main_proj)
        ):
            # Compile the single size-agnostic packed quantizer before serving.
            dummy = torch.zeros(
                (16, 128), dtype=torch.bfloat16, device=main_proj.weight.device
            )
            quantize_fp8_group32_packed_concat((dummy,), enable_pdl=pdl_enabled())
            warmup_fp8_projection(
                main_proj.weight,
                main_proj.quant_method.projection_weight_scales,
                max_tokens,
            )
        wkv = self.model.context_wkv
        if (
            wkv.weight.is_cuda
            and isinstance(wkv.quant_method, _ReferenceFp8LinearMethod)
            and wkv.weight.dtype == torch.float8_e4m3fn
            and self.model._context_wkv_scale_layout() == "packed"
        ):
            warmup_fp8_projection(
                wkv.weight,
                wkv.quant_method.projection_weight_scales,
                max_tokens,
            )


EntryClass = DeepseekV41ForCausalLMDSpark
