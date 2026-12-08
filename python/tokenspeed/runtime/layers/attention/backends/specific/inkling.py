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

"""Inkling attention backend wrapper: dense MHA + engine-side sconv state.

The C++ scheduler sees Inkling as a plain dense GQA model (KV pages only). The
sconv working state — four short-causal-conv streams per decoder block, a
ring of the last ``R`` input rows per request — is managed entirely
engine-side. The ring row of absolute position ``p`` is ``p % R``; positions
derive from the through-chunk ``seq_lens``, so there is no stored cursor and
rejected speculative rows are overwritten when their positions recur.

* ``InklingConvStatePool`` holds one channel-concatenated conv buffer per layer,
  sized by the request-pool capacity and indexed by ``req_pool_indices``
  (rank-local, 1-based, stable for a request's lifetime, reused only after
  completion — the same indices the dense KV path already uses).
* ``InklingAttnBackend`` wraps the dense ``CacheGroupRouter``: every attention
  call is delegated unchanged, while ``init_forward_metadata`` additionally
  derives the conv metadata (``InklingConvMetadata``) the model's sconv modules
  consume.

The conv windows are also checkpointed in state groups (kvconv, plus one
hiddenconv group per attention group), each a two-slot block table per
request: slot 0 holds the input checkpoint a chunk resumes from (a prefix hit,
or the previous chunk's window the scheduler rotated there), slot 1 the live
block that receives the window at the chunk end. A fresh prefill runs with
``has_initial_state=False`` so a reused ring slot's previous contents are
ignored and overwritten.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypedDict

import torch
from tokenspeed_kernel.ops.attention.rmha import (
    rel_mha_decode_with_kvcache,
    rel_mha_extend_with_kvcache,
    rel_mha_gate_sink,
    rel_mha_plan,
    rel_mha_prefill,
)
from tokenspeed_kernel.ops.conv import (
    InklingCommitTable,
    inkling_commit_tables,
    inkling_ring_commit,
    seq_idx_from_cu_seqlens,
)

from tokenspeed.runtime.configs.inkling_config import inkling_conv_total_dim
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    break_point,
    scrub_padding_tail,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    reject_bounded_replay,
    reject_query_shard,
)
from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.inkling import (
    HIDDENCONV_GROUP_ID,
    KVCONV_GROUP_ID,
    inkling_kv_dequant_scratch_shape,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    STATE_INPUT_SLOT,
    STATE_LIVE_SLOT,
    STATE_TABLE_SLOTS,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.inkling_config import InklingModelConfig
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool

logger = logging.getLogger(__name__)

# Matches the runtime causal_conv1d kernels' padded-slot sentinel.
PAD_SLOT_ID = -1


def rel_mha_extend_mxfp8(
    leaf,
    layer,
    token_to_kv_pool,
    scratch: tuple[torch.Tensor, torch.Tensor],
    q: torch.Tensor,
    rel_logits: torch.Tensor,
    tau: torch.Tensor | None,
    *,
    output_dtype: torch.dtype | None,
    return_lse: bool,
):
    """``rel_mha_extend_with_kvcache`` over an MXFP8 KV cache.

    The extend kernel reads BF16 pages, so each group of requests first has
    the pages it reads dequantized into ``scratch`` (``[rows, width]`` BF16
    key and value buffers, ``inkling_kv_dequant_scratch_shape``), then runs
    the kernel on its query rows. A group holds as many requests as fit
    when each is as long as the batch's longest. ``leaf`` is the layer's
    paged MHA backend with its extend metadata; rows past the batch's last
    query (padding) are zero.
    """
    metadata = leaf.forward_extend_metadata
    kp = leaf.kernel_page_size
    cu_q, cu_kv = metadata.cu_extend_seq_lens, metadata.cu_seqlens_kv
    cu_q_cpu = metadata.cu_extend_seq_lens_cpu
    num_reqs = len(cu_q_cpu) - 1
    longest_pages = max(1, -(-metadata.max_seqlen_k // kp))
    per_group = (scratch[0].shape[0] // kp) // longest_pages
    if per_group == 0:
        raise ValueError(
            f"a {metadata.max_seqlen_k}-token request does not fit the "
            f"{scratch[0].shape[0]}-token MXFP8 KV dequant scratch"
        )
    query_lens = cu_q[1:] - cu_q[:-1]
    whole = per_group >= num_reqs
    parts = []
    for first in range(0, num_reqs, per_group):
        last = min(first + per_group, num_reqs)
        reqs = slice(None) if whole else slice(first, last)
        rows = slice(None) if whole else slice(cu_q_cpu[first], cu_q_cpu[last])
        k_cache, v_cache, page_table = token_to_kv_pool.dequant_kv_view(
            layer.layer_id,
            metadata.page_table[reqs],
            metadata.seq_lens[reqs],
            query_lens[reqs],
            layer.sliding_window_size,
            kp,
            scratch=scratch,
        )
        parts.append(
            rel_mha_extend_with_kvcache(
                q=q[rows],
                cu_seqlens_q=cu_q if whole else cu_q[first : last + 1] - cu_q[first],
                cu_seqlens_kv=(
                    cu_kv if whole else cu_kv[first : last + 1] - cu_kv[first]
                ),
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                cache_seqlens=metadata.seq_lens[reqs],
                max_seqlen_q=metadata.max_extend_seq_len,
                max_seqlen_k=leaf.max_context_len,
                rel_logits=rel_logits[rows],
                window_left=layer.sliding_window_size,
                softmax_scale=layer.scaling,
                tau=None if tau is None else tau[rows],
                solution=leaf.kernel_solution,
                output_dtype=output_dtype,
                return_lse=return_lse,
            )
        )
    if whole:
        return parts[0]
    results = []
    for pieces in zip(*parts) if return_lse else (parts,):
        full = pieces[0].new_zeros((q.shape[0], *pieces[0].shape[1:]))
        torch.cat(pieces, out=full[: cu_q_cpu[num_reqs]])
        results.append(full)
    return tuple(results) if return_lse else results[0]


@dataclass
class InklingConvMetadata:
    """Per-forward metadata for the sconv state kernels.

    Attributes:
        query_start_loc: ``[bs + 1]`` int32 cumulative token offsets of the
            batch's sequences (decode: ``arange(bs + 1)``).
        cache_indices: ``[bs]`` int32 conv-pool slot per request
            (``req_pool_indices``; ``PAD_SLOT_ID`` marks padded rows).
        has_initial_state: ``[bs]`` bool; False for fresh prefills so stale
            slot contents are ignored.
        seq_idx: ``[total_tokens]`` int32 sequence id per token (decode:
            the cached arange — token t belongs to request t).
        seq_lens: ``[bs]`` int32 lengths THROUGH the chunk; the source of
            every ring position (chunk token ``t`` of request ``si`` sits at
            absolute position ``seq_lens[si] - (eos - t)``).
    """

    query_start_loc: torch.Tensor
    cache_indices: torch.Tensor
    has_initial_state: torch.Tensor
    seq_idx: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    # Extend rows in the batch: 0 (decode-family rounds) or the batch's
    # extend count. Selects the kernel (> 0 -> prefill: checkpoint taps,
    # gated ring writes; 0 -> decode: ring taps, write-all). True mixes are
    # rejected at metadata init; a future MIXED implementation would
    # partition two launches at this count.
    num_extends: int = 0
    # Target decode graphs keep endpoint restoration captured. This mask is
    # armed for exactly the first decode after a successful remote transfer.
    remote_restore_mask: torch.Tensor | None = None
    # Checkpoint groups: per-group two-slot tables {group: [bs, >= 2]},
    # populated by every metadata build.
    col_block_table: dict[str, torch.Tensor] | None = None
    # Decode metadata: ``[groups, bs]`` live blocks in ``col_block_table``'s
    # group order, the tables the post-verify commit publishes into.
    col_live_pages: torch.Tensor | None = None


class InklingConvStatePool:
    """Engine-side working state (ring) for all sconv streams of all layers.

    Memory layout: ``[num_layers, num_slots, R, conv_dim]`` — the feature dim
    is contiguous (the ``tokenspeed_kernel.ops.conv`` kernels' contract). Ring
    row of absolute position ``p`` is ``p % R``; ``R >= (W-1) + K``
    so a round's pre-chunk tap reads and chunk-row writes never alias. The
    four streams of a block live at fixed channel offsets given by
    ``inkling_conv_stream_layout``; modules take channel slices.
    """

    def __init__(
        self,
        num_layers: int,
        num_slots: int,
        conv_dim: int,
        ring_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ):
        self.num_slots = num_slots
        self.conv_state = torch.zeros(
            (num_layers, num_slots, ring_size, conv_dim),
            dtype=dtype,
            device=device,
        )
        # Request slots are reused. Admission clears this bit before RDMA and
        # a successful transfer arms it for the first target decode only.
        self.remote_restore_pending = torch.zeros(
            num_slots,
            dtype=torch.bool,
            device=device,
        )

    def layer_state_wd(self, layer_id: int) -> torch.Tensor:
        """One layer's ring in the native ``[num_slots, R, conv_dim]``
        layout (the tokenspeed_kernel ops/conv sconv kernels' contract)."""
        return self.conv_state[layer_id]

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        """One slot's ring across every layer and its pending-hydration bit."""
        return [self.conv_state[:, slot], self.remote_restore_pending[slot]]

    def mem_usage_bytes(self) -> int:
        return self.conv_state.nbytes + self.remote_restore_pending.nbytes


_ConvGeometry = tuple[tuple[str, ...], bool]


class InklingConvColumns(TypedDict):
    groups: tuple[str, ...]
    pd_endpoint_snapshots: bool


def conv_columns_for_pool(pool: CachePool) -> InklingConvColumns:
    """The ShortConv checkpoint groups a backend derives from its bound pool."""
    published = {spec.group_id: spec for spec in pool.arena.cache_group_specs}
    groups = tuple(
        gid
        for gid in published
        if gid == KVCONV_GROUP_ID or gid.startswith(f"{HIDDENCONV_GROUP_ID}_")
    )
    return InklingConvColumns(
        groups=groups,
        pd_endpoint_snapshots=all(
            published[gid].transfer_policy == "latest_snapshot" for gid in groups
        ),
    )


class InklingAttnBackend(AttentionBackend):
    """Thin wrapper over the dense MHA backend adding conv metadata.

    All attention forwards and CUDA-graph hooks delegate to the wrapped
    backend; this class only derives ``InklingConvMetadata`` from the same
    arguments the dense path already receives, so the scheduler and executor
    are unaware anything beyond dense attention exists.
    """

    @classmethod
    def from_config(
        cls,
        inner: AttentionBackend,
        text_config: InklingModelConfig,
        attn_config: AttnConfig,
        *,
        num_layers: int,
        is_draft: bool,
        enable_layerwise_cache_ready: bool,
    ) -> InklingAttnBackend:
        """Construct the wrapper and its ring before the common pool binding.

        The configs provide convolution geometry, TP and serving capacity;
        ``num_layers`` is this view's layer count. ``is_draft`` labels the
        allocation log. ``enable_layerwise_cache_ready`` selects layerwise
        transfer notification and is passed through to the wrapper.
        """
        spec_tokens = attn_config.speculative_num_draft_tokens
        # Keep pre-chunk taps and chunk writes disjoint modulo the ring size.
        ring_size = text_config.sconv_kernel_size - 1 + spec_tokens
        conv_pool = InklingConvStatePool(
            num_layers=num_layers,
            # Row 0 is reserved; the additional slot covers padding.
            num_slots=attn_config.max_resident_requests + 2,
            conv_dim=inkling_conv_total_dim(
                text_config, attn_config.component(SoftmaxAttnConfig).attn_tp_size
            ),
            ring_size=ring_size,
            dtype=torch.bfloat16,
            device=attn_config.device,
        )
        logger.info(
            f"Inkling {('draft ' if is_draft else '')!s}conv state pool: {num_layers:d} "
            f"layers x {attn_config.max_resident_requests + 2:d} slots, "
            f"{conv_pool.mem_usage_bytes() / (1 << 20):.1f} MiB",
        )
        kv_dequant_scratch = None
        shape = (
            None
            if is_draft
            else inkling_kv_dequant_scratch_shape(text_config, attn_config)
        )
        if shape is not None:
            rows, width = shape
            k = torch.zeros(
                rows, width, dtype=torch.bfloat16, device=attn_config.device
            )
            kv_dequant_scratch = (k, torch.zeros_like(k))
            logger.info(
                f"Inkling MXFP8 KV dequant scratch: {rows:d} tokens, "
                f"{2 * k.numel() * k.element_size() / (1 << 30):.2f} GiB"
            )
        return cls(
            inner,
            conv_pool,
            spec_num_tokens=spec_tokens,
            enable_layerwise_cache_ready=enable_layerwise_cache_ready,
            kv_dequant_scratch=kv_dequant_scratch,
        )

    def ready_decode_kernel_choices(self) -> tuple[tuple[str, str | None], ...]:
        from tokenspeed.runtime.execution.numerical_choices import kernel_choice
        from tokenspeed.runtime.layers.attention.backends.paged.mha import (
            MHAAttnBackend,
        )

        # The wrapper uses relative attention; its inner leaves supply only
        # metadata/cache access and their explicit solution restrictions.
        choices = [kernel_choice("attention", "rel_mha_decode_with_kvcache", None)]
        choices.extend(
            kernel_choice(
                "attention", "rel_mha_decode_with_kvcache", leaf.kernel_solution
            )
            for leaf in self.inner.slot_state_exporters()
            if isinstance(leaf, MHAAttnBackend)
        )
        return tuple(choices)

    def ready_decode_numerics(self) -> tuple[tuple[str, object], ...]:
        # Do not include the inner ordinary-MHA core, which this wrapper
        # never executes. Model-owned prologue facts are collected separately.
        return ((type(self).__qualname__, self.ready_decode_kernel_choices()),)

    def __init__(
        self,
        inner: AttentionBackend,
        conv_pool: InklingConvStatePool,
        *,
        spec_num_tokens: int = 1,
        enable_layerwise_cache_ready: bool = False,
        kv_dequant_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        # Deliberately skip AttentionBackend.__init__: the wrapper mirrors inner via __getattr__.
        self.inner = inner
        self.conv_pool = conv_pool
        # [rows, width] BF16 key and value buffers a prefix extend over an
        # MXFP8 cache dequantizes the pages it reads into
        # (inkling_kv_dequant_scratch_shape).
        self.kv_dequant_scratch = kv_dequant_scratch
        # The checkpoint groups (see conv_columns_for_pool). Mandatory: the
        # sconv state always has its checkpoint bridges; there is no rolling mode.
        self.conv_columns: InklingConvColumns
        self._conv_geometry_latched: _ConvGeometry | None = None
        # The conv groups are state groups: the inner router builds leaves
        # for history groups only, so it never sees them; this wrapper reads
        # them straight out of block_tables.
        # Two slots, like forward_prefill_metadata / forward_decode_metadata
        # on the inner backend: extend init writes the prefill slot, decode
        # capture/refresh write the decode slot, readers route by the live
        # forward mode. A single shared slot would let the wrapper's
        # unconditional draft decode refresh clobber the extend metadata the
        # same round's prefill forwards still read.
        self.conv_prefill_metadata: InklingConvMetadata | None = None
        self.conv_decode_metadata: InklingConvMetadata | None = None
        # Spec decoding: >1 means decode rounds carry this many tokens/request (verify / catch-up).
        self.conv_spec_num_tokens = max(1, int(spec_num_tokens))
        self.enable_layerwise_cache_ready = enable_layerwise_cache_ready
        self._reset_graph_state()
        self._init_pool_binding()
        # Registered lazily by the model's four ShortConv sites. The buffers
        # are fixed LCM field views; a target verify publishes the accepted
        # window into them after acceptance (commit_state_after_acceptance).
        self._checkpoint_streams: dict[
            tuple[int, int, int, str], tuple[torch.Tensor, ...]
        ] = {}
        # The streams' device tables for the post-verify commit, rebuilt after a registration.
        self._commit_tables: list[InklingCommitTable] | None = None

    @property
    def _inner_max_context_len(self) -> int:
        # Router and bare leaf both expose it (a property raising
        # AttributeError here would fall through to __getattr__ and surface
        # as a confusing "inner has no _inner_max_context_len").
        return self.inner.max_context_len

    def __getattr__(self, name: str) -> Any:
        # Guard `inner` so a half-constructed wrapper raises AttributeError instead of recursing.
        if name == "inner":
            raise AttributeError(name)
        if name == "conv_columns":
            raise AttributeError("conv_columns is learnt by set_cache_pool")
        return getattr(self.inner, name)

    def model_binding(self, layer_id, binding_type):
        return self.inner.model_binding(layer_id, binding_type)

    def prefill_request_layout(self):
        return self.inner.prefill_request_layout()

    def child_backends(self) -> tuple[AttentionBackend, ...]:
        return (self.inner,)

    def _reset_graph_state(self) -> None:
        """Forget every graph and breakable-prefill buffer; the next init rebuilds them."""
        # Persistent spec conv metadata buffers for CUDA graphs; sized in init_cuda_graph_state.
        self._graph_spec_qsl: torch.Tensor | None = None
        self._graph_spec_seq_idx: torch.Tensor | None = None
        # Persistent decode qsl (arange) keeps metadata CUDA-graph-capturable; grown to largest bs.
        self._decode_qsl: torch.Tensor | None = None
        # Persistent CUDA-graph conv metadata buffers; sized in init_cuda_graph_state.
        self._graph_cache_indices: torch.Tensor | None = None
        self._graph_has_initial_state: torch.Tensor | None = None
        self._graph_remote_restore_mask: torch.Tensor | None = None
        # Breakable-prefill-graph static conv metadata; None keeps the plain per-step path.
        self._pfg_seq_idx: torch.Tensor | None = None
        self._pfg_qsl: torch.Tensor | None = None
        self._pfg_prefix_lens: torch.Tensor | None = None
        self._pfg_seq_lens: torch.Tensor | None = None
        self._pfg_col_tables: dict[str, torch.Tensor] | None = None
        self._pfg_cache_indices: torch.Tensor | None = None
        self._pfg_has_initial_state: torch.Tensor | None = None
        self._pfg_max_bs = 0
        # [groups, max_bs, slots] persistent decode conv tables; _graph_col_tables views its rows.
        self._graph_col_stack: torch.Tensor | None = None
        self._graph_col_tables: dict[str, torch.Tensor] | None = None
        self._graph_seq_lens: torch.Tensor | None = None
        self._rel_qsl_cache: dict[int, torch.Tensor] = {}
        self._rel_qsl_retired: list[torch.Tensor] = []

    @staticmethod
    def _conv_geometry(pool: CachePool) -> _ConvGeometry:
        """The ShortConv checkpoint groups and transfer policy a rebind keeps."""
        columns = conv_columns_for_pool(pool)
        return (columns["groups"], columns["pd_endpoint_snapshots"])

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        if self.cache_pool is None:
            return
        if self._conv_geometry(cache_pool) != self._conv_geometry_latched:
            raise RuntimeError("Inkling ShortConv geometry changed on rebind")

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        rebinding = self.cache_pool is not None
        super()._publish_cache_pool(cache_pool)
        # The recorded checkpoint streams are views into the old pool.
        self._checkpoint_streams.clear()
        self._commit_tables = None
        self.conv_prefill_metadata = None
        self.conv_decode_metadata = None
        self._reset_graph_state()
        if rebinding:
            # The ring rows and pending restores belonged to the old pool's requests.
            self.conv_pool.conv_state.zero_()
            self.conv_pool.remote_restore_pending.zero_()
        self.conv_columns = conv_columns_for_pool(cache_pool)
        self._conv_geometry_latched = self._conv_geometry(cache_pool)
        logger.info(
            f"Inkling ShortConv checkpoint groups: {self.conv_columns['groups']!s}"
        )

    @property
    def supports_layer_sliding_window(self):
        return self.inner.supports_layer_sliding_window

    @property
    def cache_consumer_attn_kinds(self):
        return frozenset(self.inner.cache_consumer_attn_kinds) | {"state"}

    def restores_slot_state_from_remote_cache(self) -> bool:
        # A first decode needs one endpoint window. Speculative rewind needs
        # the larger ring image and cannot be reconstructed from that window.
        return (
            self.cache_pool is not None
            and self.conv_spec_num_tokens == 1
            and bool(self.conv_columns["groups"])
            and self.conv_columns["pd_endpoint_snapshots"]
        )

    def prepare_remote_cache_slots(self, slot_indices: list[int]) -> None:
        """Clear stale hydration state before publishing RDMA destinations."""
        self.conv_pool.remote_restore_pending[slot_indices] = False

    def mark_remote_cache_ready(self, slot_index: int) -> None:
        """Arm endpoint hydration after the complete remote transfer succeeds."""
        self.conv_pool.remote_restore_pending[slot_index] = True

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        # The engine-side ring is exact only as a byte copy: the checkpoint
        # holds one window, the ring the last R rows a draft lookback rewinds
        # through. The pending-hydration bit travels with it so a restore
        # neither re-arms nor loses an armed hydration.
        return self.conv_pool.slot_state_rows(slot)

    def _consume_remote_restore_mask(
        self,
        cache_indices: torch.Tensor,
        *,
        out: torch.Tensor,
    ) -> torch.Tensor:
        slots = cache_indices.to(torch.int64)
        valid = (slots > 0) & (slots < self.conv_pool.num_slots)
        safe_slots = slots.clamp(min=0, max=self.conv_pool.num_slots - 1)
        pending = self.conv_pool.remote_restore_pending[safe_slots]
        restore = pending & valid
        # Invalid/padded rows clamp to a sentinel slot but must not consume it.
        self.conv_pool.remote_restore_pending[safe_slots] = pending & ~valid
        out.copy_(restore)
        return out

    @staticmethod
    def _input_state_blocks(table: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """The block a request resumes from: slot 0 when it holds a block (a
        prefix hit), else the live slot the remote prompt-end state landed in."""
        checkpoint = table[:, STATE_INPUT_SLOT].to(torch.int32)
        live = table[:, STATE_LIVE_SLOT].to(torch.int32)
        blocks = torch.where(checkpoint > 0, checkpoint, live)
        torch._assert_async(
            ((~valid) | (blocks > 0)).all(),
            "ShortConv input checkpoint is a hole or pad",
        )
        return torch.where(valid, blocks, torch.zeros_like(blocks))

    def restore_shortconv_endpoint(
        self,
        state: torch.Tensor,
        checkpoint_buffers: tuple[torch.Tensor, ...],
        metadata: InklingConvMetadata,
        group_id: str,
    ) -> None:
        """Restore a transferred prompt endpoint into a request's ring."""
        restore_mask = metadata.remote_restore_mask
        if restore_mask is None:
            return
        n = restore_mask.shape[0]
        qsl = metadata.query_start_loc[: n + 1].to(torch.int64)
        boundary = metadata.seq_lens[:n].to(torch.int64) - (qsl[1:] - qsl[:-1])
        masked_boundary = torch.where(
            restore_mask,
            boundary,
            torch.zeros_like(boundary),
        )
        pages = self._input_state_blocks(
            metadata.col_block_table[group_id][:n], restore_mask & (boundary > 0)
        )
        slots = metadata.cache_indices[:n].to(torch.int64)
        valid = restore_mask & (pages > 0) & (slots >= 0)
        pages = pages.to(torch.int64).clamp_min(0)
        slots = slots.clamp_min(0)
        restored = torch.cat(
            [buffer[pages].to(state.dtype) for buffer in checkpoint_buffers],
            dim=-1,
        )
        if restored.shape[-1] != state.shape[-1]:
            raise RuntimeError(
                f"ShortConv checkpoint width {restored.shape[-1]} does not "
                f"match the ring channel width {state.shape[-1]}"
            )
        state_rows = restored.shape[1]
        absolute_rows = (
            masked_boundary.view(n, 1)
            - state_rows
            + torch.arange(state_rows, device=state.device).view(1, state_rows)
        )
        rows = absolute_rows.remainder(state.shape[1])
        current = state[slots.view(n, 1), rows]
        state[slots.view(n, 1), rows] = torch.where(
            (valid.view(n, 1) & (absolute_rows >= 0)).unsqueeze(-1),
            restored,
            current,
        )

    def commit_state_after_acceptance(
        self,
        accepted_lengths: torch.Tensor,
        *,
        num_extends: int,
        accepted_path: torch.Tensor | None,
    ) -> None:
        """Publish the accepted window of every ShortConv stream to its live slot.

        A verify round's kernel writes all K speculative rows into the ring
        but publishes nothing: the window ending at the committed frontier
        (``seq_lens - K + accepted``) is known only now, and the live slot
        must hold exactly the state at the request's computed frontier. One
        launch covers every layer's streams (one per checkpoint dtype).
        """
        del accepted_path
        metadata = self.conv_decode_metadata
        if num_extends > 0 or metadata is None or metadata.col_live_pages is None:
            return
        if self.conv_spec_num_tokens == 1 or not self._checkpoint_streams:
            return
        if self._commit_tables is None:
            # A stream's group is its row of the metadata's live blocks.
            groups = tuple(metadata.col_block_table)
            self._commit_tables = inkling_commit_tables(
                self.conv_pool.conv_state,
                [
                    (key[0], key[1], groups.index(key[3]), buffers)
                    for key, buffers in self._checkpoint_streams.items()
                ],
            )
        bs = accepted_lengths.shape[0]
        inkling_ring_commit(
            self.conv_pool.conv_state,
            self._commit_tables,
            metadata.col_live_pages[:, :bs],
            metadata.cache_indices[:bs],
            metadata.seq_lens[:bs],
            accepted_lengths,
            verify_width=self.conv_spec_num_tokens,
        )

    # ------------------------------------------------------------------
    # Conv metadata
    # ------------------------------------------------------------------

    def init_forward_metadata(
        self,
        bs: int,
        num_extends: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        block_tables: Mapping[str, torch.Tensor],
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_replay_lens_cpu: torch.Tensor,
        extend_prompt_lens_cpu: torch.Tensor,
        extend_with_prefix: bool,
        query_shard: QueryShardPlan | None,
        **kwargs,
    ):
        reject_bounded_replay(extend_replay_lens_cpu, "InklingAttentionBackend")
        reject_query_shard(query_shard, "InklingAttentionBackend")
        if forward_mode.is_mixed():
            raise RuntimeError(
                "Inkling sconv does not support MIXED batches: the prefill "
                "kernel taps the checkpoint at the chunk start and the decode "
                "kernel the ring (run without --enable-mixed-batch)"
            )
        if not forward_mode.is_extend_or_mixed():
            raise RuntimeError(
                "Inkling decode metadata goes through refresh_decode_metadata; "
                f"init_forward_metadata only serves extend ({forward_mode})"
            )
        # The conv groups are state groups, so the inner router builds no leaf
        # for them; this wrapper reads them straight out of block_tables.
        group_tables = block_tables
        extend_total = int(sum(extend_seq_lens_cpu[:bs].tolist()))
        # In-bucket extends must use armed PFG statics: captured sconv kernels baked their addresses.
        pfg_total = -1
        if (
            self._pfg_seq_idx is not None
            and extend_total <= self._pfg_seq_idx.shape[0]
            and bs <= self._pfg_max_bs
        ):
            pfg_total = extend_total
        found = {g: group_tables.get(g) for g in self.conv_columns["groups"]}
        missing = sorted(g for g, t in found.items() if t is None)
        if missing:
            raise RuntimeError(
                f"paged sconv: block_tables is missing conv groups {missing}; "
                "the paged conv bridges are mandatory (no rolling fallback)"
            )
        if pfg_total >= 0:
            # The stream-ordered copy into the statics doubles as the plain path's clone() snapshot.
            col_block_table = self._pfg_refresh_col_tables(found, bs)
        else:
            # clone(): the scheduler can recycle these live tables while extend kernels are in flight.
            col_block_table = {g: t.clone() for g, t in found.items()}
        self.inner.init_forward_metadata(
            bs,
            num_extends,
            req_pool_indices,
            seq_lens,
            forward_mode,
            block_tables=block_tables,
            extend_seq_lens=extend_seq_lens,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            extend_prefix_lens=extend_prefix_lens,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_replay_lens_cpu=extend_replay_lens_cpu,
            extend_prompt_lens_cpu=extend_prompt_lens_cpu,
            extend_with_prefix=extend_with_prefix,
            query_shard=query_shard,
            **kwargs,
        )

        cache_indices = req_pool_indices[:bs].to(torch.int32)
        query_start_loc = torch.nn.functional.pad(
            torch.cumsum(extend_seq_lens[:bs], dim=0, dtype=torch.int32),
            (1, 0),
        )
        has_initial_state = extend_prefix_lens[:bs] > 0
        seq_idx = seq_idx_from_cu_seqlens(query_start_loc, extend_total)
        if pfg_total >= 0:
            # PFG statics: tail qsl closes the PAD request's empty chunk; tail seq_idx marks pads PAD.
            self._pfg_qsl[: bs + 1].copy_(query_start_loc)
            self._pfg_qsl[bs + 1 :].fill_(pfg_total)
            self._pfg_seq_idx[:pfg_total].copy_(seq_idx)
            self._pfg_seq_idx[pfg_total:].fill_(self._pfg_max_bs)
            self._pfg_prefix_lens[:bs].copy_(extend_prefix_lens[:bs])
            self._pfg_prefix_lens[bs:].zero_()
            self._pfg_seq_lens[:bs].copy_(seq_lens[:bs])
            self._pfg_seq_lens[bs:].zero_()
            self._pfg_cache_indices[:bs].copy_(cache_indices)
            self._pfg_cache_indices[bs:].fill_(PAD_SLOT_ID)
            self._pfg_has_initial_state[:bs].copy_(has_initial_state)
            self._pfg_has_initial_state[bs:].zero_()
            query_start_loc = self._pfg_qsl
            seq_idx = self._pfg_seq_idx
            cache_indices = self._pfg_cache_indices
            has_initial_state = self._pfg_has_initial_state
        remote_restore_mask = None
        self.conv_prefill_metadata = InklingConvMetadata(
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            seq_idx=seq_idx,
            seq_lens=(
                self._pfg_seq_lens if pfg_total >= 0 else seq_lens[:bs].to(torch.int32)
            ),
            col_block_table=col_block_table,
            num_extends=num_extends,
            remote_restore_mask=remote_restore_mask,
        )

    # ------------------------------------------------------------------
    # Speculative-decoding conv metadata
    # ------------------------------------------------------------------

    def fixed_workspace_bytes(self) -> int:
        """Return persistent ShortConv state and the MXFP8 KV dequant scratch,
        owned outside the LCM arenas."""
        scratch = sum(
            t.numel() * t.element_size() for t in self.kv_dequant_scratch or ()
        )
        return (
            self.conv_pool.mem_usage_bytes() + scratch + super().fixed_workspace_bytes()
        )

    def _graph_live_pages(self, bs: int) -> torch.Tensor:
        """``[groups, bs]`` live blocks of the persistent decode tables: a view
        of their stack, so the commit reads them without a copy."""
        return self._graph_col_stack[:, :bs, STATE_LIVE_SLOT]

    def _spec_conv_metadata(self, bs: int) -> InklingConvMetadata:
        """Multi-token decode conv metadata over the persistent CUDA-graph
        buffers (target verify / draft catch-up)."""
        k = self.conv_spec_num_tokens
        return InklingConvMetadata(
            query_start_loc=self._graph_spec_qsl[: bs + 1],
            cache_indices=self._graph_cache_indices[:bs],
            has_initial_state=self._graph_has_initial_state[:bs],
            seq_idx=self._graph_spec_seq_idx[: bs * k],
            seq_lens=self._graph_seq_lens[:bs],
            col_block_table={
                g: table[:bs] for g, table in self._graph_col_tables.items()
            },
            col_live_pages=self._graph_live_pages(bs),
        )

    def _graph_decode_conv_metadata(self, bs: int) -> InklingConvMetadata:
        """Single-token decode conv metadata over the persistent CUDA-graph
        buffers (shared by graph capture and replay)."""
        return InklingConvMetadata(
            query_start_loc=self._decode_qsl[: bs + 1],
            cache_indices=self._graph_cache_indices[:bs],
            has_initial_state=self._graph_has_initial_state[:bs],
            seq_idx=self._decode_qsl[:bs],
            seq_lens=self._graph_seq_lens[:bs],
            col_block_table={g: t[:bs] for g, t in self._graph_col_tables.items()},
            col_live_pages=self._graph_live_pages(bs),
            remote_restore_mask=(
                self._graph_remote_restore_mask[:bs]
                if self.conv_columns["pd_endpoint_snapshots"]
                else None
            ),
        )

    def write_locations(self, layer, forward_mode):
        return self.inner.write_locations(layer, forward_mode)

    def forward_write_locations(self, layer, forward_mode):
        return self.inner.forward_write_locations(layer, forward_mode)

    def padded_write_locations(self, layer, forward_mode, rows):
        return self.inner.padded_write_locations(layer, forward_mode, rows)

    def draft_history_view(self):
        return self.inner.draft_history_view()

    def publish_draft_step_locations(self, cache_start, num_tokens):
        return self.inner.publish_draft_step_locations(cache_start, num_tokens)

    def draft_write_locations_uniform(self, out, cache_start, num_tokens):
        return self.inner.draft_write_locations_uniform(out, cache_start, num_tokens)

    def decode_window_locations(self):
        return self.inner.decode_window_locations()

    def extend_span_locations(self):
        return self.inner.extend_span_locations()

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        """Re-anchor the k-row conv metadata and the inner backend's
        seq_lens/write locs to end at ``frontier`` ([bs] int32). Accept-
        dependent, so pure tensor ops — recomputed per graph replay; the
        next round's decode refresh rebuilds ``conv_decode_metadata``."""
        self.inner.update_draft_forward_metadata(frontier)
        # The checkpoint tables ride through: the re-anchored chunk ends at the
        # committed frontier, so its publish lands the committed window.
        self.conv_decode_metadata = replace(
            self.conv_decode_metadata, seq_lens=frontier
        )

    def register_shortconv_checkpoint_stream(
        self,
        *,
        layer_id: int,
        channel_offset: int,
        dim: int,
        group_id: str,
        buffers: tuple[torch.Tensor, ...],
    ) -> None:
        """Record one fixed checkpoint view for post-verify publication."""
        key = (layer_id, channel_offset, dim, group_id)
        total = sum(buffer.shape[-1] for buffer in buffers)
        if total != dim:
            raise ValueError(
                f"ShortConv checkpoint stream {key!r} fields cover {total} "
                f"channels, expected {dim}"
            )
        if key not in self._checkpoint_streams:
            self._commit_tables = None
        existing = self._checkpoint_streams.setdefault(key, buffers)
        if len(existing) != len(buffers) or any(
            lhs.data_ptr() != rhs.data_ptr()
            or lhs.storage_offset() != rhs.storage_offset()
            or lhs.shape != rhs.shape
            or lhs.stride() != rhs.stride()
            for lhs, rhs in zip(existing, buffers)
        ):
            raise RuntimeError(
                f"ShortConv checkpoint stream {key!r} changed storage buffer"
            )

    # ------------------------------------------------------------------
    # Attention delegation
    # ------------------------------------------------------------------

    # forward is NOT overridden: base dispatch sends rel_logits layers to the rel_mha overrides.

    def _rel_decode_cu_seqlens_q(
        self, bs: int, max_seqlen_q: int, device
    ) -> torch.Tensor:
        """Cached ``arange(bs + 1) * max_seqlen_q`` for rel decode.

        Cached PER ``max_seqlen_q``: one wrapper instance can see several
        row-per-request shapes (non-spec decode at 1, spec windows at
        ``spec_num_tokens``), and a single keyed-on-last-step buffer would be
        reallocated on every switch — invalidating the pointer captured CUDA
        graphs hold.
        Grown buffers are retained (never freed): their static contents stay
        correct for any graph that recorded them.
        """
        cache = self._rel_qsl_cache
        buf = cache.get(max_seqlen_q)
        if buf is None or buf.shape[0] < bs + 1:
            if buf is not None:
                self._rel_qsl_retired.append(buf)
            size = max(bs + 1, 256)
            buf = torch.arange(size, dtype=torch.int32, device=device) * max_seqlen_q
            cache[max_seqlen_q] = buf
        return buf[: bs + 1]

    def forward_decode(
        self,
        q,
        k,
        v,
        layer,
        out_cache_loc,
        token_to_kv_pool,
        bs,
        save_kv_cache: bool,
        **kwargs,
    ):
        assert not save_kv_cache, "the attention prologue wrote this KV"
        rel_logits = kwargs.pop("rel_logits")
        tau = kwargs.pop("log_scaling_tau", None)
        return_lse = kwargs.pop("return_lse", False)
        output_dtype = kwargs.pop("output_dtype", None)
        gate = kwargs.pop("gate", None)
        sink = kwargs.pop("sink", None)
        inner = self.inner._leaf_for(layer)
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        metadata = inner.forward_decode_metadata
        scale_kwargs = {}
        if inner.is_mxfp8:
            # The FP32-output decode kernel dequantizes the MXFP8 pages it
            # reads; the query stays BF16.
            k_sf, v_sf = token_to_kv_pool.get_kv_scale_buffer(layer.layer_id)
            scale_kwargs = dict(k_scale=k_sf, v_scale=v_sf)
        elif inner.is_fp8:
            q = q.to(torch.float8_e4m3fn)
        k_cache, v_cache = inner._get_kv_cache(layer, token_to_kv_pool)
        n_reqs = metadata.seq_lens.shape[0]
        max_seqlen_q = q.shape[0] // n_reqs
        output = rel_mha_decode_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=metadata.page_table,
            cache_seqlens=metadata.seq_lens,
            max_seqlen_k=inner.max_context_len,
            rel_logits=rel_logits,
            cu_seqlens_q=self._rel_decode_cu_seqlens_q(n_reqs, max_seqlen_q, q.device),
            max_seqlen_q=max_seqlen_q,
            window_left=layer.sliding_window_size,
            softmax_scale=layer.scaling,
            tau=tau,
            solution=inner.kernel_solution,
            output_dtype=output_dtype,
            return_lse=return_lse,
            gate=gate,
            sink=sink,
            **scale_kwargs,
        )
        if return_lse:
            output, lse = output
            return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim), lse
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_extend(
        self,
        q,
        k,
        v,
        layer,
        out_cache_loc,
        token_to_kv_pool,
        bs,
        save_kv_cache: bool,
        **kwargs,
    ):
        assert not save_kv_cache, "the attention prologue wrote this KV"
        rel_logits = kwargs.pop("rel_logits")
        tau = kwargs.pop("log_scaling_tau", None)
        return_lse = kwargs.pop("return_lse", False)
        output_dtype = kwargs.pop("output_dtype", None)
        gate = kwargs.pop("gate", None)
        sink = kwargs.pop("sink", None)
        gated_dtype, gated_lse = output_dtype, return_lse
        if gate is not None:
            # The extend kernels leave the gate and sink to rel_mha_gate_sink,
            # over their FP32 output and LSE: the bits the decode kernel fuses.
            output_dtype, return_lse = torch.float32, True
        inner = self.inner._leaf_for(layer)
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        metadata = inner.forward_extend_metadata
        _num_real = metadata.cu_extend_seq_lens_cpu[-1]
        # Relative attention keeps bucket-shaped inputs because rel_logits and
        # its handoff are bucket-shaped. Scrub the padded rows instead of using
        # the plain MHA path's exact-row kernel contract.
        scrub_padding_tail(_num_real, q, k, v)
        plan = rel_mha_plan(
            dtype=torch.float8_e4m3fn if inner.is_fp8 else inner.qkv_dtype,
            head_dim=inner.head_dim,
            window_left=layer.sliding_window_size,
            return_lse=return_lse,
            solution=inner.kernel_solution,
            output_dtype=output_dtype,
        )
        if metadata.max_extend_prefix_len == 0 and plan["extend_mode"] == "postwrite":
            if inner.is_fp8:
                q = q.to(torch.float8_e4m3fn)
                k = k.to(torch.float8_e4m3fn)
                v = v.to(torch.float8_e4m3fn)
            output = rel_mha_prefill(
                q=q,
                k=k,
                v=v,
                rel_logits=rel_logits,
                cu_seqlens=metadata.cu_extend_seq_lens,
                cu_seqlens_cpu=metadata.cu_extend_seq_lens_cpu,
                max_seqlen=metadata.max_extend_seq_len,
                window_left=layer.sliding_window_size,
                softmax_scale=layer.scaling,
                tau=tau,
                solution=inner.kernel_solution,
                output_dtype=output_dtype,
                return_lse=return_lse,
            )
            lse = None
            if return_lse:
                output, lse = output
            output = output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
            if output.shape[0] > _num_real:
                output[_num_real:].zero_()
                if lse is not None:
                    lse[_num_real:].fill_(float("-inf"))
            return self._gated(output, lse, gate, sink, layer, gated_dtype, gated_lse)
        if inner.is_mxfp8:
            if self.kv_dequant_scratch is None:
                raise RuntimeError(
                    "an MXFP8 KV cache needs the Inkling KV dequant scratch"
                )
            output = rel_mha_extend_mxfp8(
                inner,
                layer,
                token_to_kv_pool,
                self.kv_dequant_scratch,
                q,
                rel_logits,
                tau,
                output_dtype=output_dtype,
                return_lse=return_lse,
            )
        else:
            if inner.is_fp8:
                q = q.to(torch.float8_e4m3fn)
            k_cache, v_cache = inner._get_kv_cache(layer, token_to_kv_pool)
            output = rel_mha_extend_with_kvcache(
                q=q,
                cu_seqlens_q=metadata.cu_extend_seq_lens,
                cu_seqlens_kv=metadata.cu_seqlens_kv,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=metadata.page_table,
                cache_seqlens=metadata.seq_lens,
                max_seqlen_q=metadata.max_extend_seq_len,
                max_seqlen_k=inner.max_context_len,
                rel_logits=rel_logits,
                window_left=layer.sliding_window_size,
                softmax_scale=layer.scaling,
                tau=tau,
                solution=inner.kernel_solution,
                output_dtype=output_dtype,
                return_lse=return_lse,
            )
        lse = None
        if return_lse:
            output, lse = output
        output = output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
        if output.shape[0] > _num_real:
            output[_num_real:].zero_()
            if lse is not None:
                lse[_num_real:].fill_(float("-inf"))
        return self._gated(output, lse, gate, sink, layer, gated_dtype, gated_lse)

    @staticmethod
    def _gated(output, lse, gate, sink, layer, output_dtype, return_lse):
        """``rel_mha_gate_sink`` over an extend output when the layer gates it."""
        if gate is not None:
            output = rel_mha_gate_sink(
                output,
                gate,
                lse,
                sink,
                head_dim=layer.v_head_dim,
                out_dtype=output_dtype,
            )
        return (output, lse) if return_lse else output

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        return self.inner.supports_narrowed_draft_decode(forward_mode)

    def configure_runtime(self, **kwargs) -> None:
        self.inner.configure_runtime(**kwargs)

    def register_step_counter(self, step_counter):
        # The cache layer includes ShortConv fields written after wrapped
        # attention, so InklingDecoderLayer owns the layer-ready boundary.
        self.step_counter = step_counter

    @break_point
    def record_layer_cache_ready(
        self,
        hidden_states: torch.Tensor,
        forward_mode: ForwardMode,
    ) -> torch.Tensor:
        if not forward_mode.is_decode() and not forward_mode.is_idle():
            self.step_counter.record_cache()
        return hidden_states

    # ------------------------------------------------------------------
    # CUDA graph hooks (decode-only, like the inner backend's)
    # ------------------------------------------------------------------

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        """Allocate the static conv metadata the breakable prefill graphs bake.

        Captured sconv prefill kernels hold capture-time device addresses, so
        once this is called EVERY extend (eager, capture or replayed) routes
        its conv metadata through these persistent buffers, refreshed by
        stream-ordered device copies in :meth:`init_forward_metadata` (which
        also makes the per-step table ``clone()`` snapshot unnecessary).
        Replay pads the token count up to the captured bucket; padded tokens
        carry ``seq_idx == max_bs`` — the PAD request row: an empty chunk
        (``cu_seqlens[max_bs:]`` holds the step's real token count), zero
        prefix and an all ``-1`` (hole) table row, so pad tokens read only
        in-bounds x rows, write garbage into discarded ``y`` rows and persist
        nothing (the pool store is masked on ``block >= 0``).

        Args:
            max_num_tokens: Largest captured token bucket (sizes ``seq_idx``;
                extends beyond it run eager and skip the static route).
            max_bs: Request capacity; also the PAD request row index.
        """
        self.inner.init_prefill_graph_state(max_num_tokens, max_bs)
        geo = self.conv_columns
        device = self.conv_pool.conv_state.device
        self._pfg_max_bs = min(max_bs, self.conv_pool.num_slots - 2)
        self._pfg_seq_idx = torch.full(
            (max_num_tokens,), self._pfg_max_bs, dtype=torch.int32, device=device
        )
        self._pfg_qsl = torch.zeros(
            self._pfg_max_bs + 2, dtype=torch.int32, device=device
        )
        self._pfg_prefix_lens = torch.zeros(
            self._pfg_max_bs + 1, dtype=torch.int32, device=device
        )
        self._pfg_seq_lens = torch.zeros(
            self._pfg_max_bs + 1, dtype=torch.int32, device=device
        )
        self._pfg_cache_indices = torch.full(
            (self._pfg_max_bs + 1,),
            PAD_SLOT_ID,
            dtype=torch.int32,
            device=device,
        )
        self._pfg_has_initial_state = torch.zeros(
            self._pfg_max_bs + 1, dtype=torch.bool, device=device
        )
        self._pfg_col_tables = {
            g: torch.full(
                (self._pfg_max_bs + 1, STATE_TABLE_SLOTS),
                -1,
                dtype=torch.int32,
                device=device,
            )
            for g in geo["groups"]
        }

    def _pfg_refresh_col_tables(
        self, found: dict[str, torch.Tensor | None], bs: int
    ) -> dict[str, torch.Tensor]:
        """Copy this step's live conv tables into the prefill-graph statics.

        Only ``[0:bs, 0:2]`` needs refreshing: the two slots are all a
        request reads, rows in ``(bs, max_bs)`` are pointed at by no
        ``seq_idx``, and the PAD row (``max_bs``) has been all ``-1`` since
        init. The device-side copy is stream-ordered, so it doubles as the
        snapshot the eager path otherwise takes with ``clone()``.
        """
        tables = {}
        for g, src in found.items():
            buf = self._pfg_col_tables[g]
            if src is not None and bs > 0:
                rows = min(src.shape[0], bs)
                cols = min(src.shape[1], buf.shape[1])
                buf[:rows, :cols].copy_(src[:rows, :cols])
            tables[g] = buf
        return tables

    def init_cuda_graph_state(self, max_bs: int, **kwargs):
        self.inner.init_cuda_graph_state(max_bs, **kwargs)
        device = self.conv_pool.conv_state.device
        self._decode_qsl = torch.arange(max_bs + 1, dtype=torch.int32, device=device)
        # Own the cache-seqlens buffer instead of aliasing the controller's
        # seq_lens_buf; replay copies the live lengths in, so graph state does
        # not depend on the controller mutating a shared tensor in place.
        self._graph_seq_lens = torch.zeros(max_bs, dtype=torch.int32, device=device)
        # Wrapper-owned persistent conv tables, refreshed from block_tables
        # each decode step.
        groups = self.conv_columns["groups"]
        self._graph_col_stack = torch.full(
            (len(groups), max_bs, STATE_TABLE_SLOTS),
            1,
            dtype=torch.int32,
            device=device,
        )
        self._graph_col_tables = {
            g: self._graph_col_stack[i] for i, g in enumerate(groups)
        }
        self._graph_cache_indices = torch.full(
            (max_bs,), PAD_SLOT_ID, dtype=torch.int32, device=device
        )
        self._graph_has_initial_state = torch.ones(
            max_bs, dtype=torch.bool, device=device
        )
        self._graph_remote_restore_mask = torch.zeros(
            max_bs,
            dtype=torch.bool,
            device=device,
        )
        if self.conv_spec_num_tokens > 1:
            k = self.conv_spec_num_tokens
            # Static-content spec buffers at fixed addresses; recorded kernels slice per-bs views.
            self._graph_spec_qsl = torch.arange(
                0, max_bs * k + 1, k, dtype=torch.int32, device=device
            )
            self._graph_spec_seq_idx = torch.repeat_interleave(
                torch.arange(max_bs, dtype=torch.int32, device=device), k
            )

    def init_forward_metadata_capture_cuda_graph(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        **kwargs,
    ):
        self.inner.init_forward_metadata_capture_cuda_graph(
            bs, req_pool_indices, seq_lens, forward_mode, **kwargs
        )
        assert self._graph_cache_indices is not None
        # Seed the owned buffer: paged conv reads pos = seq_len - 1, so an
        # unseeded (zero) length would address position -1 during capture.
        self._graph_seq_lens[:bs].copy_(seq_lens[:bs])
        if self.conv_spec_num_tokens > 1:
            # k-token spec chunk (target verify / draft window).
            self.conv_decode_metadata = self._spec_conv_metadata(bs)
            return
        if self.conv_columns["pd_endpoint_snapshots"]:
            self._graph_remote_restore_mask[:bs].zero_()
        self.conv_decode_metadata = self._graph_decode_conv_metadata(bs)

    def refresh_decode_metadata(
        self,
        bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        forward_mode: ForwardMode,
        block_tables: Mapping[str, torch.Tensor],
        num_extends: int = 0,
        for_graph_replay: bool = False,
        **kwargs,
    ) -> None:
        self.inner.refresh_decode_metadata(
            bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            num_extends=num_extends,
            for_graph_replay=for_graph_replay,
            **kwargs,
        )
        assert self._graph_cache_indices is not None
        self._graph_cache_indices[:bs].copy_(req_pool_indices[:bs])
        if actual_bs < bs:
            # Pad rows may carry stale indices aliasing LIVE slots; PAD_SLOT_ID keeps writes off them.
            self._graph_cache_indices[actual_bs:bs].fill_(PAD_SLOT_ID)
        # One batched copy (~4 us per stream copy at bs=1); the -1 fills must follow it.
        copies = [(self._graph_seq_lens[:bs], seq_lens[:bs])]
        fills = []
        for g, buf in self._graph_col_tables.items():
            src = block_tables.get(g)
            if src is None:
                raise RuntimeError(
                    f"paged sconv decode: no {g!r} table in block_tables"
                )
            cols = min(src.shape[1], buf.shape[1])
            rows = min(src.shape[0], bs)
            copies.append((buf[:rows, :cols], src[:rows, :cols]))
            if cols < buf.shape[1]:
                fills.append(buf[:rows, cols:])
            if rows < bs:
                fills.append(buf[rows:bs])
            if actual_bs < min(bs, rows):
                fills.append(buf[actual_bs:bs])
        torch._foreach_copy_([dst for dst, _ in copies], [src for _, src in copies])
        for region in fills:
            region.fill_(-1)
        if self.conv_spec_num_tokens > 1:
            # Rebuild so the eager post-verify hook (outside the graph) sees this round's bs and mode.
            self.conv_decode_metadata = self._spec_conv_metadata(bs)
            return
        if self.conv_columns["pd_endpoint_snapshots"]:
            self._consume_remote_restore_mask(
                self._graph_cache_indices[:bs],
                out=self._graph_remote_restore_mask[:bs],
            )
        self.conv_decode_metadata = self._graph_decode_conv_metadata(bs)
