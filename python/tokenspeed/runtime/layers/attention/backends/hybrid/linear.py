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

"""The hybrid linear-attention composite: full-attention router + state leaf.

One backend node serves a model that interleaves paged full-attention layers
with recurrent (GDN/KDA) layers: metadata calls broadcast to both children
(each consumes its own groups out of the delivered ``block_tables``), and
forwards dispatch per layer id.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from tokenspeed.runtime.execution.breakable_cuda_graph import (
    break_point,
    current_forward_ctx,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    GraphStateCommit,
)
from tokenspeed.runtime.layers.attention.backends.state.mamba import MambaAttnBackend
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.backends.remote_cache import (
        RemoteCacheAdmission,
    )
    from tokenspeed.runtime.layers.paged_attention import PagedAttention


class HybridLinearAttnBackend(AttentionBackend):
    """Hybrid backend that routes between full attention and linear attention by layer ID."""

    # Both sub-backends consume per-group tables (MHA: KV pages; Mamba:
    # two-slot state tables). Target verify publishes only the accepted
    # position.

    def __init__(
        self,
        full_attn_backend: AttentionBackend,
        linear_attn_backend: MambaAttnBackend,
        full_attn_layers: list[int],
    ):
        self.device = full_attn_backend.device
        self.full_attn_layers = set(full_attn_layers)
        self.full_attn_backend = full_attn_backend
        self.linear_attn_backend = linear_attn_backend
        self._cached_child_slot_tables: (
            tuple[Mapping[str, object], Mapping[str, object]] | None
        ) = None
        self._cached_merged_slot_tables: Mapping[str, object] = MappingProxyType({})
        self._init_pool_binding()

    # The MLA full-attention sub-backend owns the spec-decode token width and
    # the chunked-prefill machinery. The DeepseekV3-style MLA layer forward
    # (reused by Kimi-K3) reads these off ``ctx.attn_backend`` -- which is this
    # hybrid wrapper -- so route them to the full-attention backend.
    @property
    def spec_num_tokens(self) -> int:
        return self.full_attn_backend.spec_num_tokens

    @property
    def chunked_prefill_metadata(self):
        return self.full_attn_backend.chunked_prefill_metadata

    @property
    def data_type(self):
        return self.full_attn_backend.data_type

    @property
    def forward_prefill_metadata(self):
        return self.full_attn_backend.forward_prefill_metadata

    @property
    def forward_decode_metadata(self):
        return self.full_attn_backend.forward_decode_metadata

    def prefill_request_layout(self):
        return self.full_attn_backend.prefill_request_layout()

    def model_binding(self, layer_id, binding_type):
        return self._backend_for_layer(layer_id).model_binding(layer_id, binding_type)

    def group_view(self, group_id, bs):
        return self.full_attn_backend.group_view(group_id, bs)

    def require_query_shard_metadata(self):
        return self.full_attn_backend.require_query_shard_metadata()

    def gather_history_index_k(self, layer_id, token_to_kv_pool, group):
        return self._backend_for_layer(layer_id).gather_history_index_k(
            layer_id, token_to_kv_pool, group
        )

    def prepare_sparse_kv_access(self, layer, selection, positions, *, forward_mode):
        return self._backend_for_layer(layer.layer_id).prepare_sparse_kv_access(
            layer, selection, positions, forward_mode=forward_mode
        )

    def prefetch_sparse_kv(self, layer, selection, positions):
        return self._backend_for_layer(layer.layer_id).prefetch_sparse_kv(
            layer, selection, positions
        )

    def offloads_sparse_kv(self, layer) -> bool:
        return self._backend_for_layer(layer.layer_id).offloads_sparse_kv(layer)

    def sparse_kv_read_indices(self, layer, selection):
        return self._backend_for_layer(layer.layer_id).sparse_kv_read_indices(
            layer, selection
        )

    @property
    def supports_mla_projected_value_decode(self) -> bool:
        return self.full_attn_backend.supports_mla_projected_value_decode

    @property
    def sparse_topk(self):
        # The sparse layers (QSA) index the full-attention child's groups.
        return self.full_attn_backend.sparse_topk

    def override_num_extends(self, num_extends: int):
        return self.full_attn_backend.override_num_extends(num_extends)

    def forward_sparse_prefill(self, *args, **kwargs):
        return self.full_attn_backend.forward_sparse_prefill(*args, **kwargs)

    def forward_extend_chunked(self, *args, **kwargs):
        return self.full_attn_backend.forward_extend_chunked(*args, **kwargs)

    def read_prefix_history(self, *args, **kwargs):
        return self.full_attn_backend.read_prefix_history(*args, **kwargs)

    # Composite: the full-attention child owns the per-request decode lengths
    # the draft reads, so every drafter length-edit hook reaches it (the
    # linear child's state follows the committed position, not seq_lens).
    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        self.full_attn_backend.advance_draft_forward_metadata(seq_lens)

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        self.full_attn_backend.update_draft_forward_metadata(frontier)

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        self.full_attn_backend.fill_block_decode_seq_lens(bs, block_seq_lens)

    def draft_history_view(self):
        return self.full_attn_backend.draft_history_view()

    def draft_write_locations_uniform(self, out, cache_start, num_tokens):
        return self.full_attn_backend.draft_write_locations_uniform(
            out, cache_start, num_tokens
        )

    def publish_draft_step_locations(self, cache_start, num_tokens):
        return self.full_attn_backend.publish_draft_step_locations(
            cache_start, num_tokens
        )

    def decode_window_locations(self):
        return self.full_attn_backend.decode_window_locations()

    def extend_span_locations(self):
        return self.full_attn_backend.extend_span_locations()

    def write_locations(self, layer, forward_mode):
        return self._backend_for_layer(layer.layer_id).write_locations(
            layer, forward_mode
        )

    def forward_write_locations(self, layer, forward_mode):
        return self._backend_for_layer(layer.layer_id).forward_write_locations(
            layer, forward_mode
        )

    def padded_write_locations(self, layer, forward_mode, rows):
        return self._backend_for_layer(layer.layer_id).padded_write_locations(
            layer, forward_mode, rows
        )

    def cache_placement(self, layer):
        return self._backend_for_layer(layer.layer_id).cache_placement(layer)

    def takes_owned_decode_topk(self, layer):
        return self._backend_for_layer(layer.layer_id).takes_owned_decode_topk(layer)

    def projects_decode_values(self, layer, **sizes):
        return self._backend_for_layer(layer.layer_id).projects_decode_values(
            layer, **sizes
        )

    def dcp_decode_query_rider(self, layer, q):
        return self._backend_for_layer(layer.layer_id).dcp_decode_query_rider(layer, q)

    def reads_fp8_kv_scales(self, layer):
        return self._backend_for_layer(layer.layer_id).reads_fp8_kv_scales(layer)

    def query_dtype(self, layer, forward_mode, activation):
        return self._backend_for_layer(layer.layer_id).query_dtype(
            layer, forward_mode, activation
        )

    @property
    def cache_consumer_attn_kinds(self) -> frozenset[str]:
        """Cache families consumed by the two child backends."""
        return (
            self.full_attn_backend.cache_consumer_attn_kinds
            | self.linear_attn_backend.cache_consumer_attn_kinds
        )

    def child_backends(self):
        return (self.full_attn_backend, self.linear_attn_backend)

    @property
    def needs_remote_cache_admissions(self) -> bool:
        return any(
            backend.needs_remote_cache_admissions for backend in self.child_backends()
        )

    def prepare_remote_cache_slots(self, slot_indices: list[int]) -> None:
        for backend in self.child_backends():
            backend.prepare_remote_cache_slots(slot_indices)

    def prepare_remote_cache_admissions(
        self, admissions: Mapping[int, RemoteCacheAdmission]
    ) -> None:
        for backend in self.child_backends():
            backend.prepare_remote_cache_admissions(admissions)

    def mark_remote_cache_ready(self, slot_index: int) -> None:
        for backend in self.child_backends():
            backend.mark_remote_cache_ready(slot_index)

    @property
    def stores_in_forward_state_checkpoints(self) -> bool:
        return all(
            backend.stores_in_forward_state_checkpoints
            for backend in self.child_backends()
        )

    def _backend_for_layer(self, layer_id: int) -> AttentionBackend:
        if layer_id in self.full_attn_layers:
            return self.full_attn_backend
        return self.linear_attn_backend

    # ---- Metadata delegation ----

    def configure_runtime(self, **kwargs) -> None:
        self.full_attn_backend.configure_runtime(**kwargs)
        self.linear_attn_backend.configure_runtime(**kwargs)

    def init_forward_metadata(self, *args, **kwargs):
        self.full_attn_backend.init_forward_metadata(*args, **kwargs)
        self.linear_attn_backend.init_forward_metadata(*args, **kwargs)

    def _publish_cache_pool(self, cache_pool) -> None:
        super()._publish_cache_pool(cache_pool)
        self._cached_child_slot_tables = None
        self._cached_merged_slot_tables = MappingProxyType({})

    def init_cuda_graph_state(self, max_bs: int, **kwargs):
        # Both children are runner-facing nodes whose init_cuda_graph_state
        # absorbs the runner extras (cache_group_specs, ...) through **kwargs.
        self._cached_child_slot_tables = None
        self._cached_merged_slot_tables = MappingProxyType({})
        self.full_attn_backend.init_cuda_graph_state(max_bs, **kwargs)
        self.linear_attn_backend.init_cuda_graph_state(max_bs, **kwargs)

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        self.full_attn_backend.init_prefill_graph_state(max_num_tokens, max_bs)
        self.linear_attn_backend.init_prefill_graph_state(max_num_tokens, max_bs)

    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        return self.linear_attn_backend.preallocate_verify_workspace(
            max_bs, draft_token_num
        )

    def preallocate_history_gather_workspace(self, max_model_len: int) -> int:
        return self.full_attn_backend.preallocate_history_gather_workspace(
            max_model_len
        )

    def register_step_counter(self, step_counter):
        # Hybrid layerwise transfer needs one global step per model layer,
        # including both full-attention and mamba layers. Normal attention
        # dispatch records in this wrapper; model-owned chunked prefill bypasses
        # that dispatch, so its full-attention child needs the same counter.
        self.step_counter = step_counter
        self.full_attn_backend.register_step_counter(step_counter)
        # State backends may publish staged prefill state before this wrapper
        # records readiness. Children do not record a second step here.
        self.linear_attn_backend.register_step_counter(step_counter)

    @property
    def supports_packed_verify(self):
        return (
            self.full_attn_backend.supports_packed_verify
            and self.linear_attn_backend.supports_packed_verify
        )

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs):
        self.full_attn_backend.init_forward_metadata_capture_cuda_graph(*args, **kwargs)
        self.linear_attn_backend.init_forward_metadata_capture_cuda_graph(
            *args, **kwargs
        )

    def refresh_decode_metadata(self, *args, **kwargs) -> None:
        # Prepare linear attention first so async GDN retained-state folding on
        # its side stream overlaps with full-attention and draft metadata prep.
        self.linear_attn_backend.refresh_decode_metadata(*args, **kwargs)
        self.full_attn_backend.refresh_decode_metadata(*args, **kwargs)

    def supports_in_graph_decode_refresh(self) -> bool:
        """Require both children to support the captured prologue."""
        return (
            self.full_attn_backend.supports_in_graph_decode_refresh()
            and self.linear_attn_backend.supports_in_graph_decode_refresh()
        )

    def refresh_decode_metadata_in_graph(
        self,
        *,
        padded_bs: int,
        actual_bs_dev: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        stopped: torch.Tensor | None = None,
    ) -> None:
        """Refresh recurrent and paged metadata for the same live rows."""
        self.linear_attn_backend.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        self.full_attn_backend.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            stopped=stopped,
        )

    def atomic_incremental_table_groups(self) -> tuple[frozenset[str], ...]:
        """Collect staging constraints from each cache owner."""
        return tuple(
            group
            for backend in self.child_backends()
            for group in backend.atomic_incremental_table_groups()
        )

    def prepare_host_state_commit_after_graph_replay(
        self,
        *,
        bs: int,
        padded_bs: int,
        req_pool_indices: torch.Tensor,
        actual_bs_dev: torch.Tensor,
    ) -> None:
        """Bind each child's live state views for host publication."""
        for backend in self.child_backends():
            backend.prepare_host_state_commit_after_graph_replay(
                bs=bs,
                padded_bs=padded_bs,
                req_pool_indices=req_pool_indices,
                actual_bs_dev=actual_bs_dev,
            )

    def prepare_incremental_decode_tables(self, forward_op, admission_ids):
        """Merge the paged and recurrent views for this batch."""
        full_tables = self.full_attn_backend.prepare_incremental_decode_tables(
            forward_op, admission_ids
        )
        linear_tables = (
            self.linear_attn_backend.prepare_incremental_decode_tables(
                forward_op, admission_ids
            )
            if isinstance(self.linear_attn_backend, AttentionBackend)
            else MappingProxyType({})
        )
        cached = self._cached_child_slot_tables
        if (
            cached is not None
            and full_tables is cached[0]
            and linear_tables is cached[1]
        ):
            return self._cached_merged_slot_tables
        merged = dict(full_tables)
        merged.update(linear_tables)
        if isinstance(full_tables, MappingProxyType) and isinstance(
            linear_tables, MappingProxyType
        ):
            proxy = MappingProxyType(merged)
            self._cached_child_slot_tables = (full_tables, linear_tables)
            self._cached_merged_slot_tables = proxy
            return proxy
        self._cached_child_slot_tables = None
        self._cached_merged_slot_tables = MappingProxyType({})
        return merged

    def arm_async_decode_prep(self) -> None:
        self.linear_attn_backend.arm_async_decode_prep()
        self.full_attn_backend.arm_async_decode_prep()

    def wait_pending_decode_prep(self) -> None:
        self.linear_attn_backend.wait_pending_decode_prep()
        self.full_attn_backend.wait_pending_decode_prep()

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        return self.full_attn_backend.supports_narrowed_draft_decode(forward_mode)

    # ---- Forward dispatch ----

    @property
    def prefill_graph_allows_empty_slots(self) -> bool:
        """Whether the linear attention backend permits zero-token prefill slots."""
        return self.linear_attn_backend.prefill_graph_allows_empty_slots

    def admits_prefill_graph(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode
    ) -> bool:
        return (
            self.step_counter is None
            and self.linear_attn_backend.admits_prefill_graph(
                token_capacity, bs, forward_mode
            )
        )

    def prepare_prefill_metadata(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode, *, capture: bool
    ) -> bool:
        if not self.admits_prefill_graph(token_capacity, bs, forward_mode):
            return False
        return self.linear_attn_backend.prepare_prefill_metadata(
            token_capacity, bs, forward_mode, capture=capture
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        forward_mode: ForwardMode,
        bs: int,
        save_kv_cache: bool = True,
        record_kv_cache: bool | None = None,
        **kwargs,
    ):
        layer_id = layer.layer_id if layer else kwargs["layer_id"]
        backend = self._backend_for_layer(layer_id)
        forward = (
            self._forward
            if backend.prefill_metadata_is_capture_ready and self.step_counter is None
            else self._forward_break
        )
        return forward(
            q,
            k,
            v,
            layer,
            token_to_kv_pool,
            forward_mode,
            bs,
            save_kv_cache,
            record_kv_cache,
            **kwargs,
        )

    @break_point
    def _forward_break(self, *args, **kwargs):
        # Keep the outer graph boundary and host transfer callbacks here;
        # _forward is shared by this route and inline attention capture.
        return self._forward(*args, **kwargs)

    def _forward(
        self,
        q,
        k,
        v,
        layer,
        token_to_kv_pool,
        forward_mode,
        bs,
        save_kv_cache,
        record_kv_cache,
        **kwargs,
    ):
        """Dispatch shared compute to the layer's full- or state-attention backend.

        The ordinary route carries its own ``@break_point``;
        the frozen capture-time scalars (forward_mode/bs) are re-read from the
        ambient ctx (semantics: see breakable_cuda_graph). The GDN scan's
        batched [1, T, Hv, D] output is collapsed to z-shaped [T, Hv, D].
        """
        # Frozen capture-time scalars, re-read live (see docstring); no-op in eager.
        amb = current_forward_ctx()
        if amb is not None:
            forward_mode = amb.forward_mode
            bs = amb.bs

        if forward_mode.is_idle():
            if layer is None:
                return torch.empty_like(kwargs["z"])
            return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)

        layer_id = layer.layer_id if layer else kwargs["layer_id"]
        backend = self._backend_for_layer(layer_id)

        # See AttentionBackend.forward for the record_kv_cache contract; the step
        # is recorded in this wrapper (not the child backends) to keep one step
        # per model layer across full-attn + mamba. Idle already returned above.
        with self.record_pd_cache_step(forward_mode, save_kv_cache, record_kv_cache):
            if forward_mode.is_decode():
                ret = backend.forward_decode(
                    q,
                    k,
                    v,
                    layer,
                    token_to_kv_pool,
                    bs,
                    save_kv_cache=save_kv_cache,
                    **kwargs,
                )
            else:
                ret = backend.forward_extend(
                    q,
                    k,
                    v,
                    layer,
                    token_to_kv_pool,
                    bs,
                    save_kv_cache=save_kv_cache,
                    forward_mode=forward_mode,
                    **kwargs,
                )
        # Collapse the GDN scan's batched [1, T, Hv, D] to z-shaped (see docstring).
        if ret is not None and ret.dim() == 4:
            # Strictly [1, T, Hv, D]: a genuine B>1 must fail loud, not corrupt the handoff.
            assert (
                ret.shape[0] == 1
            ), f"GDN scan batched rank expected leading 1, got {ret.shape}"
            ret = ret.flatten(0, 1)
        return ret

    def tree_support(self) -> TreeSupport:
        return TreeSupport(verify_blocker=None, draft_blocker=None)

    def prepare_graph_state_commit(self, bs: int) -> GraphStateCommit | None:
        """Delegate verify publication to the recurrent state owner."""
        return self.linear_attn_backend.prepare_graph_state_commit(bs)

    def commit_state_after_acceptance(
        self,
        accepted_lengths: torch.Tensor,
        *,
        num_extends: int,
        accepted_path: torch.Tensor | None,
    ) -> None:
        self.linear_attn_backend.commit_state_after_acceptance(
            accepted_lengths, num_extends=num_extends, accepted_path=accepted_path
        )
