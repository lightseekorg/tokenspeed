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

"""Qwen4-Exp composition of attention, PLE and QSA cache consumers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.support import CudaGraphSupport
from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig
from tokenspeed.runtime.utils.env import global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
    from tokenspeed.runtime.layers.attention.backends.specific.qsa_indexer import (
        QSAIndexerBackend,
    )
    from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp_ple import (
        Qwen4ExpPLEBackend,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.attention.qsa.bf16_scratch import (
        QSABf16ScratchPlan,
    )
    from tokenspeed.runtime.layers.paged_attention import PagedAttention
    from tokenspeed.runtime.pd.utils import StepCounter


def qwen4_exp_backend(attn_backend: AttentionBackend) -> Qwen4ExpBackend:
    """Resolve the model's composite without depending on an attention leaf."""
    if not isinstance(attn_backend, Qwen4ExpBackend):
        raise RuntimeError("Qwen4-Exp layers require their model's composite backend")
    return attn_backend


class Qwen4ExpBackend(AttentionBackend):
    """Broadcast cache lifecycle calls; model layers retain their compute order."""

    def __init__(
        self,
        config: AttnConfig,
        attention_backend: AttentionBackend,
        ple_backend: Qwen4ExpPLEBackend | None,
        indexer_backend: QSAIndexerBackend | None,
    ) -> None:
        super().__init__(config, config.component(SoftmaxAttnConfig))
        self.attention_backend = attention_backend
        self.ple_backend = ple_backend
        self.indexer_backend = indexer_backend
        self.uses_logical_qsa_prefill = False
        # Under --enable-memory-saver this model prefills eagerly: no release
        # and resume test covers the QSA indexer rows and the PLE index that
        # its prefill graphs keep. Decode graphs stay on.
        self.cuda_graph_support = CudaGraphSupport(
            prefill_graph=not global_server_args_dict["enable_memory_saver"]
        )

    @classmethod
    def from_cache_view(
        cls,
        config: AttnConfig,
        pool: CachePool,
        attention_backend: AttentionBackend,
    ) -> Qwen4ExpBackend:
        """Build the consumers whose fields belong to this cache view.

        Args:
            config: This side's attention configuration.
            pool: The target or draft view defining the local layer window.
            attention_backend: The existing full-attention router, optionally
                wrapped by a hybrid backend for this view's GDN layers.

        Returns:
            The complete composite, left unbound for the common pool-binding
            lifecycle after construction.

        Raises:
            ValueError: The view contains only one of the QSA cache groups.
        """
        from tokenspeed.runtime.layers.attention.backends.specific.qsa_indexer import (
            QSAIndexerBackend,
        )
        from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp_ple import (
            Qwen4ExpPLEBackend,
        )
        from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
            QWEN4_EXP_PLE_CACHE_GROUP,
            QWEN4_EXP_QSA_CACHE_GROUP,
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
        )
        from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
            cache_field_layer_id,
        )

        local_groups = {
            field.group_id
            for field in pool.arena.plan.fields
            if cache_field_layer_id(field.field_id) in pool.field_layer_range
        }
        ple = (
            Qwen4ExpPLEBackend(config, config.component(SoftmaxAttnConfig))
            if QWEN4_EXP_PLE_CACHE_GROUP in local_groups
            else None
        )
        qsa_groups = {QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP}
        if local_groups & qsa_groups and not qsa_groups <= local_groups:
            raise ValueError(
                "QSA consumer requires both compressed and recent cache groups"
            )
        full_attn_backend = (
            attention_backend.full_attn_backend
            if isinstance(attention_backend, HybridLinearAttnBackend)
            else attention_backend
        )
        indexer = (
            QSAIndexerBackend(config, full_attn_backend)
            if qsa_groups <= local_groups
            else None
        )
        return cls(config, attention_backend, ple, indexer)

    def model_binding(self, layer_id, binding_type):
        return self.attention_backend.model_binding(layer_id, binding_type)

    def prefill_request_layout(self):
        return self.attention_backend.prefill_request_layout()

    def child_backends(self) -> tuple[AttentionBackend, ...]:
        return (self.attention_backend,) + tuple(
            backend
            for backend in (self.ple_backend, self.indexer_backend)
            if backend is not None
        )

    def decode_graph_capture_variants(
        self, variant: str, bs: int, query_tokens: int
    ) -> tuple[str, ...]:
        if self.indexer_backend is None:
            return (variant,)
        return self.indexer_backend.decode_graph_capture_variants(
            variant, bs, query_tokens
        )

    def decode_graph_replay_variant(
        self, variant: str, bs: int, query_tokens: int
    ) -> str:
        if self.indexer_backend is None:
            return variant
        return self.indexer_backend.decode_graph_replay_variant(
            variant, bs, query_tokens
        )

    @property
    def cache_consumer_attn_kinds(self) -> frozenset[str]:
        return frozenset().union(
            *(backend.cache_consumer_attn_kinds for backend in self.child_backends())
        )

    @property
    def stores_in_forward_state_checkpoints(self) -> bool:
        return all(
            backend.stores_in_forward_state_checkpoints
            for backend in self.child_backends()
        )

    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        """Reserve attention history and verify staging and return the total bytes."""
        if self.is_draft:
            return 0
        attention_bytes = self.attention_backend.preallocate_verify_workspace(
            max_bs, draft_token_num
        )
        if self.spec_num_tokens <= 1:
            return attention_bytes
        return attention_bytes + sum(
            consumer.preallocate_verify_workspace(max_bs, draft_token_num)
            for consumer in (self.ple_backend, self.indexer_backend)
            if consumer is not None
        )

    def preallocate_qsa_bf16_scratch(self, plan: QSABf16ScratchPlan) -> int:
        """Allocate the BF16 prefill scratch on this view's QSA attention leaf.

        Args:
            plan: The cache recipe's ``qsa_bf16_scratch_plan``.

        Returns:
            The bytes allocated, which the caller checks against the plan.
        """
        from tokenspeed.runtime.layers.attention.backends.paged.qsa import (
            QSAAttnBackend,
        )
        from tokenspeed.runtime.layers.attention.backends.paged.router import (
            CacheGroupRouter,
        )

        router = self._full_attn_backend
        leaves = (
            [
                leaf
                for leaf in router.leaves.values()
                if isinstance(leaf, QSAAttnBackend)
            ]
            if isinstance(router, CacheGroupRouter)
            else []
        )
        if len(leaves) != 1:
            raise RuntimeError(
                "the QSA BF16 prefill scratch needs one QSA attention leaf, "
                f"found {len(leaves)}"
            )
        allocated = leaves[0].preallocate_bf16_scratch(plan)
        self.uses_logical_qsa_prefill = plan.reads_fp8_cache
        return allocated

    def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
        for backend in self.child_backends():
            backend.init_cuda_graph_state(max_bs, **kwargs)

    def init_forward_metadata(self, *args, **kwargs) -> None:
        for backend in self.child_backends():
            backend.init_forward_metadata(*args, **kwargs)

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs) -> None:
        for backend in self.child_backends():
            backend.init_forward_metadata_capture_cuda_graph(*args, **kwargs)

    def refresh_decode_metadata(self, *args, **kwargs) -> None:
        for backend in self.child_backends():
            backend.refresh_decode_metadata(*args, **kwargs)

    def configure_runtime(self, **kwargs) -> None:
        self._full_attn_backend.configure_runtime(**kwargs)

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        # A hybrid child also resets its GDN child's retained capacity
        # metadata; the QSA indexer and PLE size their fixed rows.
        self.attention_backend.init_prefill_graph_state(max_num_tokens, max_bs)
        for backend in (self.indexer_backend, self.ple_backend):
            if backend is not None:
                backend.init_prefill_graph_state(max_num_tokens, max_bs)

    def register_step_counter(self, step_counter: StepCounter) -> None:
        # Kept here as well: the prefill graph reads the root's counter to
        # keep layerwise transfer on the ordinary route.
        self.step_counter = step_counter
        self.attention_backend.register_step_counter(step_counter)

    @property
    def prefill_graph_allows_empty_slots(self) -> bool:
        """Whether the attention backend permits zero-token prefill slots."""
        return self.attention_backend.prefill_graph_allows_empty_slots

    # Prefill graphs capture the attention child's GDN layers inline; the
    # inline shapes are the ones its admission names. On those shapes the
    # QSA indexer with the full-attention layers it selects for, and the PLE
    # layer, are captured too when they admit the forward (fixed row
    # metadata, device-bounded kernels); otherwise they keep their breaks
    # over live metadata.
    def admits_prefill_graph(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode
    ) -> bool:
        return self.attention_backend.admits_prefill_graph(
            token_capacity, bs, forward_mode
        )

    def prepare_prefill_metadata(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode, *, capture: bool
    ) -> bool:
        ready = self.attention_backend.prepare_prefill_metadata(
            token_capacity, bs, forward_mode, capture=capture
        )
        if ready:
            # Each lays its rows out over the bucket only for a shape an
            # inline capture retains; their answers do not gate the GDN shape.
            for backend in (self.indexer_backend, self.ple_backend):
                if backend is not None:
                    backend.prepare_prefill_metadata(
                        token_capacity, bs, forward_mode, capture=capture
                    )
        return ready

    def attention_is_capture_ready(
        self, layer: PagedAttention, forward_mode: ForwardMode
    ) -> bool:
        # Every full-attention layer of a QSA view attends the slots the
        # indexer selects, over the same rows.
        return (
            self.indexer_backend is not None
            and self.indexer_backend.rows_are_capture_ready(forward_mode)
        )

    def forward(self, *args, **kwargs):
        # The attention child owns the single PD cache step. PagedAttention.attend
        # decides whether the call is an eager break of a breakable graph.
        return self.attention_backend.forward(*args, **kwargs)

    def applies_sigmoid_output_gate(self, layer: PagedAttention) -> bool:
        return self.attention_backend.applies_sigmoid_output_gate(layer)

    @property
    def sparse_topk(self) -> SparseTopKShare:
        return self.attention_backend.sparse_topk

    @property
    def supports_layer_sliding_window(self) -> bool:
        return self._full_attn_backend.supports_layer_sliding_window

    def supports_narrowed_draft_decode(self, forward_mode: ForwardMode) -> bool:
        return self.attention_backend.supports_narrowed_draft_decode(forward_mode)

    def write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode
    ) -> torch.Tensor:
        return self.attention_backend.write_locations(layer, forward_mode)

    def forward_write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode
    ) -> torch.Tensor:
        return self.attention_backend.forward_write_locations(layer, forward_mode)

    def padded_write_locations(
        self, layer: PagedAttention, forward_mode: ForwardMode, rows: int
    ) -> torch.Tensor:
        return self.attention_backend.padded_write_locations(layer, forward_mode, rows)

    def publish_draft_step_locations(
        self, cache_start: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        return self.attention_backend.publish_draft_step_locations(
            cache_start, num_tokens
        )

    def draft_write_locations_uniform(
        self, out: torch.Tensor, cache_start: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        return self.attention_backend.draft_write_locations_uniform(
            out, cache_start, num_tokens
        )

    def draft_history_view(self):
        return self.attention_backend.draft_history_view()

    def decode_window_locations(self) -> torch.Tensor:
        return self.attention_backend.decode_window_locations()

    def extend_span_locations(self) -> torch.Tensor:
        return self.attention_backend.extend_span_locations()

    def override_num_extends(self, num_extends: int):
        return self.attention_backend.override_num_extends(num_extends)

    @property
    def _full_attn_backend(self) -> AttentionBackend:
        if isinstance(self.attention_backend, HybridLinearAttnBackend):
            return self.attention_backend.full_attn_backend
        return self.attention_backend

    @property
    def has_linear_attn(self) -> bool:
        """Whether this view has Gated DeltaNet layers (a hybrid child)."""
        return isinstance(self.attention_backend, HybridLinearAttnBackend)

    @property
    def linear_attn_backend(self) -> AttentionBackend:
        """The Gated DeltaNet layers' backend (the hybrid composite's child)."""
        if not isinstance(self.attention_backend, HybridLinearAttnBackend):
            raise RuntimeError("this Qwen4-Exp view has no Gated DeltaNet layers")
        return self.attention_backend.linear_attn_backend

    # Drafter length-edit hooks fan out to the attention child (a hybrid
    # composite forwards them to its full-attention router) and the indexer.
    def advance_draft_forward_metadata(self, seq_lens: torch.Tensor) -> None:
        self.attention_backend.advance_draft_forward_metadata(seq_lens)
        if self.indexer_backend is not None:
            self.indexer_backend.advance_draft_forward_metadata(seq_lens)

    def update_draft_forward_metadata(self, frontier: torch.Tensor) -> None:
        self.attention_backend.update_draft_forward_metadata(frontier)
        if self.indexer_backend is not None:
            self.indexer_backend.update_draft_forward_metadata(frontier)

    def fill_block_decode_seq_lens(self, bs: int, block_seq_lens: torch.Tensor) -> None:
        self.attention_backend.fill_block_decode_seq_lens(bs, block_seq_lens)
        if self.indexer_backend is not None:
            self.indexer_backend.fill_block_decode_seq_lens(bs, block_seq_lens)

    def commit_state_after_acceptance(
        self,
        accepted_lengths: torch.Tensor,
        *,
        num_extends: int,
        accepted_path: torch.Tensor | None,
    ) -> None:
        self.attention_backend.commit_state_after_acceptance(
            accepted_lengths, num_extends=num_extends, accepted_path=accepted_path
        )
        if num_extends == 0 and self.ple_backend is not None:
            self.ple_backend.commit_verified_state(accepted_lengths)
        if self.indexer_backend is not None:
            self.indexer_backend.commit_after_mtp_verify(
                accepted_lengths, num_extends=num_extends
            )


__all__ = ["Qwen4ExpBackend", "qwen4_exp_backend"]
