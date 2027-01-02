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

"""Gated DeltaNet layers (the Qwen3.5 family) on the shared recurrent-state backend."""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnFlashInferReplay,
    GdnPendingReplay,
    GdnRetainedReplay,
    gdn_chunk_prefill_capturable,
    gdn_chunk_prefill_stores_state_checkpoints,
    gdn_chunk_prefill_supports_state_pages,
    gdn_decode_supports,
    gdn_pending_replay_supported,
    gdn_retained_conv_update,
    gdn_retained_replay_supported,
    gdn_tree_verify_needs_node_states,
    gdn_verify_fuses_output_norm,
    warmup_gdn_prefill_checkpoints,
)
from tokenspeed_kernel.ops.attention.gdn.triton import pack_gdn_projection
from tokenspeed_kernel.ops.conv.replay import BankedConvReplayPayload
from tokenspeed_kernel.ops.tuning import get_autotune_max_num_tokens

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
from tokenspeed.runtime.execution.slot_state import stream_scope
from tokenspeed.runtime.layers.attention.backends.base import GraphCommitBinding
from tokenspeed.runtime.layers.attention.backends.state.gdn_fi_history import (
    GdnFlashInferHistory,
)
from tokenspeed.runtime.layers.attention.backends.state.gdn_retained import (
    GdnRetainedHistory,
)
from tokenspeed.runtime.layers.attention.backends.state.mamba import (
    VerifyKernelTraits,
)
from tokenspeed.runtime.layers.attention.backends.state.prefill_capacity import (
    CapacityPrefillBackend,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig

if TYPE_CHECKING:
    from collections.abc import Mapping

    from tokenspeed.runtime.layers.attention.backends.base import GraphStateCommit
    from tokenspeed.runtime.layers.attention.backends.state.gdn_pending import (
        GdnPendingState,
    )
    from tokenspeed.runtime.layers.attention.backends.state.mamba import (
        MambaForwardMetadata,
    )
    from tokenspeed.runtime.layers.attention.configs.base import (
        AttnConfig,
        SoftmaxAttnConfig,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool


class _GdnRetainedGraphStateCommit:
    """Bind the retained arena and page tables for one chain verify graph."""

    def __init__(
        self, backend: GdnAttnBackend, history: GdnRetainedHistory, bs: int
    ) -> None:
        self._backend = backend
        self._history = history
        self._binding = GraphCommitBinding(backend._graph_state_generation, bs)

    def prepare_replay(self) -> None:
        self._binding.check_generation(self._backend._graph_state_generation)
        self._backend._require_retained_in_graph_binding(self._history)
        self._backend._clear_verify_commit()
        self._history.clear_round()

    @contextmanager
    def during_draft(self, accepted_lengths: torch.Tensor):
        self._binding.check_acceptance(
            self._backend._graph_state_generation, accepted_lengths
        )
        _, _, stopped = self._backend._require_retained_in_graph_binding(self._history)
        self._history.commit_in_graph(accepted_lengths, stopped)
        self._backend._clear_verify_commit()
        yield


class GdnAttnBackend(CapacityPrefillBackend):
    """GDN layers, captured inline by the prefill graph where the scan allows it.

    The shared base already runs GDN; this class only admits capacity-shaped
    prefills, which needs a chunk-prefill kernel that reads its sequence bounds
    on device (see ``gdn_chunk_prefill_capturable``).

    Args:
        config: The model's attention configuration.
        spec: The softmax component of ``config``.
        writes_state_checkpoints_in_forward: Whether the scheduler may give
            extend rows in-forward State checkpoints
            (``--enable-state-checkpoint-in-forward``). Captured scans then
            store them through fixed checkpoint slots, so such forwards run
            inline too.
    """

    # The scan reads its bounds on device, so packing would only add work to eager forwards.
    _capacity_layout_when_uncaptured = False
    _verify_scan_writes_replay = True
    _verify_conv_writes_rows = True

    def __init__(
        self,
        config: AttnConfig,
        spec: SoftmaxAttnConfig,
        *,
        writes_state_checkpoints_in_forward: bool,
        defer_recurrent_state: bool,
    ) -> None:
        self._retained_history: GdnRetainedHistory | GdnFlashInferHistory | None = None
        super().__init__(config, spec)
        linear_attn = config.component(LinearAttnConfig)
        self._scan_geometry: dict[str, int | bool | float | None] = {
            "head_dim": linear_attn.head_k_dim,
            "value_head_dim": linear_attn.head_v_dim,
            "num_q_heads": linear_attn.num_k_heads // linear_attn.tp_size,
            "num_v_heads": linear_attn.num_v_heads // linear_attn.tp_size,
            # Both chunk-prefill kernels admit either norm setting, which the fold decides per call.
            "qk_l2norm": True,
            "num_householder": linear_attn.num_householder,
            "decay_lower_bound": linear_attn.decay_lower_bound,
        }
        # A captured scan of a server writing in-forward checkpoints stores
        # them, so the kernel that does must read its bounds on device too.
        self._prefill_capturable = gdn_chunk_prefill_capturable(
            config.dtype,
            **self._scan_geometry,
            state_checkpoints=writes_state_checkpoints_in_forward,
        )
        self._writes_state_checkpoints_in_forward = writes_state_checkpoints_in_forward

        self._defer_recurrent_state = defer_recurrent_state
        self._history_capacity = linear_attn.history_capacity
        self._pending_state: GdnPendingState | None = None
        # An unknown backend name fails here instead of selecting Triton.
        self._history_type = {
            "triton": GdnRetainedHistory,
            "flashinfer": partial(GdnFlashInferHistory, paged=False),
            "flashinfer_paged": partial(GdnFlashInferHistory, paged=True),
        }[linear_attn.gdn_verify_backend]
        self._async_decode_prep_armed: bool = False
        self._request_stopped: torch.Tensor | None = None
        self._request_slot_count = RequestSlotLayout(
            config.max_resident_requests
        ).capacity
        self._execution_slot_layout = RequestSlotLayout(config.max_bs)
        self._execution_slots: torch.Tensor | None = None
        self._head_k_dim = linear_attn.head_k_dim
        self._head_v_dim = linear_attn.head_v_dim
        # Resolved when a pool binds: the pool's prefix granularity spaces the
        # in-forward checkpoints (and so the interval a captured scan stores
        # them at), and its state dtype picks the verify kernel.
        self._stores_in_forward_state_checkpoints = False
        self._state_checkpoint_interval: int | None = None
        self._verify_reads_committed_recurrent_state = False
        self._verify_packed_qkv_views = False
        # The bound pool's decode-kernel traits and recurrent state dtype, and
        # the verify traits of widths narrower than the tree, resolved lazily.
        self._decode_traits: dict[str, int | bool] = {}
        self._ssm_state_dtype: torch.dtype | None = None
        self._narrow_verify_traits: dict[int, VerifyKernelTraits] = {}
        self._decode_packed_qkv_views = False

    @property
    def deferred_state_commit(self) -> bool:
        return super().deferred_state_commit or (
            not self.is_draft and self._history_capacity is not None
        )

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        if self._pending_state is not None:
            self._pending_state.materialize(None)
            self._pending_state = None
        self._retained_history = None
        super()._publish_cache_pool(cache_pool)
        # In-forward checkpoints sit at prefix-page multiples of a chunk start,
        # so the scan must store at that granularity.
        contract = cache_pool.arena.runtime_contract
        self._stores_in_forward_state_checkpoints = (
            gdn_chunk_prefill_stores_state_checkpoints(
                self.dtype,
                **self._scan_geometry,
                interval_granularity=contract.prefix_granularity,
            )
        )
        # Every checkpoint offset is a multiple of that granularity, so a
        # captured scan storing a state at each prefix page covers whichever
        # checkpoints a forward carries.
        self._state_checkpoint_interval = (
            contract.prefix_granularity
            if self._writes_state_checkpoints_in_forward
            and self._stores_in_forward_state_checkpoints
            else None
        )
        ssm_state = self._state_components(self._state_layer_ids()[0])[1]
        ssm_dtype = ssm_state.dtype
        self._prefill_uses_state_pages = (
            self._history_capacity is None
            and gdn_chunk_prefill_supports_state_pages(
                self.dtype,
                **self._scan_geometry,
                state_dtype=ssm_dtype,
                state_checkpoints=self._writes_state_checkpoints_in_forward,
            )
        )
        # Where the verify kernel takes a separate destination pool, verify
        # reads the committed state in place instead of seeding the scratch
        # with a copy of it. Where a decode or verify kernel takes strided
        # q/k/v (and a/b), it reads the projection views as handed over
        # instead of a packed copy.
        decode_traits = {
            "head_dim": self._head_k_dim,
            "value_head_dim": self._head_v_dim,
            "num_householder": self._num_householder,
            "decay_lower_bound": self._decay_lower_bound is not None,
            "strided_state": not ssm_state.is_contiguous(),
        }
        self._decode_traits = decode_traits
        self._ssm_state_dtype = ssm_dtype
        self._narrow_verify_traits = {}
        verify = self._resolve_verify_traits(self.speculative_num_draft_tokens)
        self._verify_reads_committed_recurrent_state = (
            verify.reads_committed_recurrent_state
        )
        self._verify_packed_qkv_views = verify.packed_qkv_views
        # A verify kernel applying the gated output norm saves its launch.
        self._verify_fuses_output_norm = verify.fuses_output_norm
        self._decode_packed_qkv_views = gdn_decode_supports(
            "gdn_decode_step",
            self.dtype,
            state_dtype=ssm_dtype,
            trait="strided_qkv",
            traits=decode_traits,
            solution=None,
        )

    def warmup_prefill_kernels(self) -> None:
        super().warmup_prefill_kernels()
        # Dummy extends carry no checkpoint positions. Small prefill graphs
        # can miss variants used by longer eager extends, too.
        if self._state_checkpoint_interval is None or self._prefill_uses_state_pages:
            return
        assert self._ssm_state_dtype is not None
        if self._prefill_state_dtype(self._ssm_state_dtype) != torch.float32:
            return
        warmup_gdn_prefill_checkpoints(
            self.dtype,
            device=self.device,
            max_tokens=get_autotune_max_num_tokens(),
            **self._scan_geometry,
        )

    def _resolve_verify_traits(self, verify_tokens: int) -> VerifyKernelTraits:
        """The ``gdn_decode_mtp`` kernel traits of a ``verify_tokens``-node
        verify against the bound pool's state layout."""
        ssm_dtype = self._ssm_state_dtype
        verify_traits = {
            **self._decode_traits,
            "verify_tokens": verify_tokens,
            "tree": self.draft_tree,
            "output_only": self.replay_ssm
            and not (
                self.draft_tree
                and gdn_tree_verify_needs_node_states(
                    verify_tokens, state_dtype=ssm_dtype, q_dtype=self.dtype
                )
            ),
        }
        return VerifyKernelTraits(
            reads_committed_recurrent_state=not self.replay_ssm
            and gdn_decode_supports(
                "gdn_decode_mtp",
                self.dtype,
                state_dtype=ssm_dtype,
                trait="separate_output_state",
                traits=verify_traits,
                solution=None,
            ),
            packed_qkv_views=gdn_decode_supports(
                "gdn_decode_mtp",
                self.dtype,
                state_dtype=ssm_dtype,
                trait="strided_qkv",
                traits=verify_traits,
                solution=None,
            ),
            fuses_output_norm=gdn_verify_fuses_output_norm(
                self.dtype, state_dtype=ssm_dtype, traits=verify_traits, solution=None
            ),
        )

    def _verify_kernel_traits(self, verify_tokens: int) -> VerifyKernelTraits:
        # A narrower verify than the tree may pick another kernel (one without
        # per-node states), so its traits resolve for its own width.
        if verify_tokens == self.speculative_num_draft_tokens:
            return super()._verify_kernel_traits(verify_tokens)
        traits = self._narrow_verify_traits.get(verify_tokens)
        if traits is None:
            traits = self._resolve_verify_traits(verify_tokens)
            self._narrow_verify_traits[verify_tokens] = traits
        return traits

    def _prefill_supports_strided_qkv(self) -> bool:
        # GDP prefill reads strided views from the packed causal_conv1d_fn
        # output directly inside triton_gdn_chunk_prefill without a separate
        # qkv_split launch.
        return self._num_householder > 1

    @property
    def supports_packed_verify(self) -> bool:
        # Packed verification assumes one update per token and unclamped decay.
        return (
            self.state_paging_active
            and self._num_householder == 1
            and self._decay_lower_bound is None
            and not self.is_draft
            and not self.draft_tree
            and self.deferred_state_commit
            and self._history_capacity is None
            and not self._defer_recurrent_state
        )

    def packed_tree_verify_supported(self) -> bool:
        """The shared base reads each request's leading nodes request-major
        (``_tree_parents``, ``_verify_ancestors``, ``_verify_node_states``)
        and commits the payload at their width (``set_verify_query_width``);
        tested on GDN only (the Mamba2 kernels need NVIDIA). A ReplaySSM
        workspace holds node states for its window's verify alone, so a width
        that needs them where the window verifies chunked (below the chunked
        minimum: none of EAGLE-Harness's 8 nodes and up) is refused
        (``_verify_node_states``)."""
        return True

    def root_verify_decode_supported(self) -> bool:
        """A one-row verify runs the shared base's plain decode step
        (``_decodes_root_verify``), and its commit is a no-op; tested on GDN
        only (the Mamba2 kernels need NVIDIA)."""
        return True

    def _admits_capacity_prefill(self) -> bool:
        return self._prefill_capturable

    @property
    def prefill_graph_allows_empty_slots(self) -> bool:
        """Only capturable indexed scans support zero-token prefill slots."""
        # Indexed scans do no work and write no state for repeated boundaries.
        return self._prefill_capturable and self._prefill_uses_state_pages

    def _capacity_checkpoint_interval(self) -> int | None:
        return self._state_checkpoint_interval

    def _pack_projection(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor | None,
        b: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # Single-token decode: projection views to the dense, aligned rows
        # FlashInfer's kernel needs; skipped where the selected kernel reads the
        # views by stride. A chain verify's conv update writes dense rows instead.
        return pack_gdn_projection(mixed_qkv, a, b)

    def _ensure_verify_scratch(self, bs: int, draft_token_num: int) -> None:
        if self._history_capacity is not None and not self.is_draft:
            if self._retained_history is None:
                self._allocate_retained_history(draft_token_num)
            return
        if (
            not self._defer_recurrent_state
            or not self.replay_ssm
            or self.draft_tree
            or self.is_draft
        ):
            super()._ensure_verify_scratch(bs, draft_token_num)
            return
        if self._pending_state is not None:
            if (
                self._pending_state.capacity < bs
                or self._pending_state.verify_width != draft_token_num
            ):
                raise RuntimeError(
                    "deferred GDN workspace must be sized before capture"
                )
            return
        with self._verify_workspace_region():
            super()._ensure_verify_scratch(bs, draft_token_num)
            self._allocate_pending_state(draft_token_num)

    def _allocate_retained_history(self, draft_token_num: int) -> None:
        layers = self._state_layer_ids()
        states = [self._state_components(layer) for layer in layers]
        history_capacity = self._history_capacity
        if history_capacity is None:
            raise RuntimeError("Retained GDN requires a history capacity")
        if history_capacity < draft_token_num or not gdn_retained_replay_supported(
            self.dtype,
            state_dtype=states[0][1].dtype,
            verify_width=draft_token_num,
            num_householder=self._num_householder,
            decay_lower_bound=self._decay_lower_bound,
        ):
            raise ValueError(
                "unsupported GDN retained history capacity, verify width or dtype"
            )
        group_index = {group: index for index, group in enumerate(self._state_groups())}
        with self._verify_workspace_region():
            history = self._history_type(
                states,
                [group_index[self._state_group_for(layer)] for layer in layers],
                len(group_index),
                batch_capacity=self._execution_slot_layout.max_requests,
                execution_slot_count=self._execution_slot_layout.capacity,
                history_capacity=history_capacity,
                verify_width=draft_token_num,
            )
        history.warmup(*states[0])
        self._retained_history = history

    def _allocate_pending_state(self, draft_token_num: int) -> None:
        replay = self._gdn_replay
        if draft_token_num != 4 or not gdn_pending_replay_supported(
            self.dtype,
            geometry=replay.geometry,
            state_dtype=replay.state_dtype,
            num_householder=self._num_householder,
            decay_lower_bound=self._decay_lower_bound,
        ):
            return
        from tokenspeed.runtime.layers.attention.backends.state.gdn_pending import (
            GdnPendingState,
        )

        tables = self._verify_copy_tables_get()
        pending = GdnPendingState(
            replay.payload,
            replay.parameters,
            request_slot_count=self._request_slot_count,
            verify_width=draft_token_num,
            geometry=replay.geometry,
            state_dtype=replay.state_dtype,
            state_addresses=tables["ssm_comp"],
            state_row_strides=tables["ssm_element_stride"],
            rows_aligned=tables["ssm_rows_aligned"],
            group_indices=tables["group_sel"],
        )
        pending.warmup()
        replay.payload = pending.payload[0]
        self._pending_state = pending

    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        if not self.deferred_state_commit:
            return 0
        if self._history_capacity is not None:
            if draft_token_num != self.speculative_num_draft_tokens:
                raise ValueError(
                    f"retained GDN verify workspace width {draft_token_num} differs "
                    f"from the target width {self.speculative_num_draft_tokens}"
                )
            self._ensure_verify_scratch(max_bs, draft_token_num)
            history = self._retained_history
            if history is None:
                raise RuntimeError("GDN retained history was not allocated")
            return history.nbytes
        size = super().preallocate_verify_workspace(max_bs, draft_token_num)
        if self._pending_state is not None:
            size += self._pending_state.nbytes
            size -= self._gdn_replay.payload.nbytes
        return size

    def _deferred_verify_metadata(
        self, *, allow_defer: bool
    ) -> MambaForwardMetadata | None:
        metadata = self.forward_metadata
        if (
            allow_defer
            and metadata is not None
            and metadata.mamba_output_indices is not None
        ):
            return metadata
        return None

    def bind_execution_slots(self, execution_slots: torch.Tensor) -> None:
        """Bind the execution-slot vector used to index retained GDN history.

        Retains a direct reference to ``execution_slots`` without copying and
        slices it in place by batch position during prefill (``[:num_extends]``)
        and decode (``[num_extends : num_extends + bs]``).

        Args:
            execution_slots: One-dimensional ``torch.int64`` tensor with at
                least ``self._execution_slot_layout.max_requests`` elements.

        Raises:
            ValueError: If ``execution_slots`` is not 1D, not ``torch.int64``,
                or shorter than ``max_requests``.
        """
        max_bs = self._execution_slot_layout.max_requests
        if (
            execution_slots.ndim != 1
            or execution_slots.dtype != torch.int64
            or execution_slots.numel() < max_bs
        ):
            raise ValueError(
                f"execution slots must be an INT64 vector of at least {max_bs} rows"
            )
        if self._execution_slots is not execution_slots:
            self._graph_state_generation += 1
        self._execution_slots = execution_slots

    def bind_request_stop_flags(self, stopped: torch.Tensor) -> None:
        """Bind the per-request stop flags read by the retained-history commit.

        Retains a direct reference to ``stopped`` without copying. Each verify
        commit indexes it by request slot so a request that ends in this step
        folds its accepted records into its live State page and clears its
        execution slot.

        Args:
            stopped: One-dimensional ``torch.bool`` tensor with one flag per
                request slot (``RuntimeStates.stopped``).

        Raises:
            ValueError: If ``stopped`` is not a 1D ``torch.bool`` tensor.
        """
        if stopped.ndim != 1 or stopped.dtype != torch.bool:
            raise ValueError("request stop flags must be a bool vector")
        if self._request_stopped is not stopped:
            self._graph_state_generation += 1
        self._request_stopped = stopped

    def replay_retirement_enabled(self) -> bool:
        return self._pending_state is not None

    def deferred_decode_state_groups(self) -> frozenset[str]:
        if self._retained_history is not None:
            return frozenset(self._state_groups())
        return frozenset()

    def reset_execution_workspace(
        self, execution_slots: torch.Tensor, *, stream: torch.Stream
    ) -> None:
        super().reset_execution_workspace(execution_slots, stream=stream)
        if self._retained_history is not None:
            with stream_scope(stream):
                self._retained_history.wait_pending_fold()
                self._retained_history.slot_state.index_fill_(0, execution_slots, 0)

    def fold_deferred_state(
        self, state_folds: Mapping[str, torch.Tensor], *, stream: torch.Stream
    ) -> None:
        """Materialize retained GDN history into dense State pages for retraction.

        Maps each requested State group's ``(page, execution_slot)`` pairs into
        a per-group page table, filters to execution slots with at least one
        positive page index, transfers the selected page and slot indices to
        the backend device, and folds the retained recurrent and convolution
        history into those pages in place.

        Args:
            state_folds: Mapping from cache group name to a 2D CPU tensor of
                shape ``(num_folds, 2)`` where column 0 holds the destination
                ``int32`` State page index and column 1 holds the execution-slot
                index to fold.
            stream: Device stream on which the host-to-device transfers and
                in-place materialization kernels are enqueued so subsequent
                snapshots, stores, or page reuse on ``stream`` observe the
                folded dense state.
        """
        history = self._retained_history
        if history is None:
            return
        groups = self._state_groups()
        if not any(group in state_folds for group in groups):
            return

        pages = torch.full(
            (len(groups), self._execution_slot_layout.capacity),
            -1,
            dtype=torch.int32,
            device="cpu",
        )
        for index, group in enumerate(groups):
            pairs = state_folds.get(group)
            if pairs is not None:
                pages[index].index_copy_(0, pairs[:, 1].long(), pairs[:, 0])
        slots = (pages > 0).any(dim=0).nonzero().flatten()
        if slots.numel():
            with stream_scope(stream):
                group_pages = (
                    pages.index_select(1, slots)
                    .pin_memory()
                    .to(self.device, non_blocking=True)
                )
                device_slots = slots.pin_memory().to(self.device, non_blocking=True)
                history.materialize(group_pages, group_pages, device_slots)

    def init_forward_metadata_capture_cuda_graph(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        **kwargs,
    ):
        super().init_forward_metadata_capture_cuda_graph(
            bs, req_pool_indices, seq_lens, forward_mode, **kwargs
        )
        if self._retained_history is not None:
            self._retained_history.skip_round(bs)
        if isinstance(self._retained_history, GdnRetainedHistory):
            # A graph can own acceptance even when refresh runs before replay.
            self._retained_history.bind_round(
                req_pool_indices,
                self.state_out_tables[bs - 1],
                actual_bs_dev=None,
                mask_zero_counts=True,
            )

    def _reset_graph_state(self) -> None:
        super()._reset_graph_state()
        if isinstance(self._retained_history, GdnRetainedHistory):
            self._retained_history.clear_round()

    def _require_retained_in_graph_binding(
        self, expected: GdnRetainedHistory | None = None
    ) -> tuple[GdnRetainedHistory, torch.Tensor, torch.Tensor]:
        history = self._retained_history
        if expected is not None and history is not expected:
            raise RuntimeError("Retained GDN graph binding is stale")
        if (
            not isinstance(history, GdnRetainedHistory)
            or self._execution_slots is None
            or self._request_stopped is None
        ):
            raise RuntimeError(
                "Retained GDN requires Triton history, execution slots and stop flags"
            )
        return history, self._execution_slots, self._request_stopped

    def prepare_host_state_commit_after_graph_replay(
        self,
        *,
        bs: int,
        padded_bs: int,
        req_pool_indices: torch.Tensor,
        actual_bs_dev: torch.Tensor,
    ) -> None:
        """Borrow live request and destination views for this replay only."""
        super().prepare_host_state_commit_after_graph_replay(
            bs=bs,
            padded_bs=padded_bs,
            req_pool_indices=req_pool_indices,
            actual_bs_dev=actual_bs_dev,
        )
        if self._history_capacity is not None:
            history, _, _ = self._require_retained_in_graph_binding()
            if bs:
                history.bind_round(
                    req_pool_indices,
                    self.state_out_tables[padded_bs - 1][:, :bs],
                    actual_bs_dev=actual_bs_dev,
                    mask_zero_counts=True,
                )
            else:
                history.clear_round()

    def supports_in_graph_decode_refresh(self) -> bool:
        """Check that the current state layout can refresh inside a graph."""
        if self._defer_recurrent_state or self._pending_state is not None:
            return False
        if self._history_capacity is not None and (
            self._history_type is not GdnRetainedHistory
            or (
                self._retained_history is not None
                and not isinstance(self._retained_history, GdnRetainedHistory)
            )
            or self.draft_tree
            or self.tree_verify is not None
            or self._execution_slots is None
            or self._request_stopped is None
        ):
            return False
        return super().supports_in_graph_decode_refresh()

    def prepare_graph_state_commit(self, bs: int) -> GraphStateCommit | None:
        """Bind a writer to this bucket and the current history allocation."""
        if self._defer_recurrent_state or self._pending_state is not None:
            return None
        if self._history_capacity is None:
            return super().prepare_graph_state_commit(bs)
        if not self.supports_in_graph_decode_refresh() or not 1 <= bs <= len(
            self.state_out_tables
        ):
            return None
        width = int(self.speculative_num_draft_tokens)
        self._ensure_verify_scratch(bs, width)
        self._verify_scratch_grid(bs, width)
        history, _, _ = self._require_retained_in_graph_binding()
        return _GdnRetainedGraphStateCommit(self, history, bs)

    def refresh_decode_metadata_in_graph(
        self,
        *,
        padded_bs: int,
        actual_bs_dev: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        stopped: torch.Tensor | None = None,
    ) -> None:
        """Refresh state pages and prepare retained history for the live prefix."""
        super().refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        async_fold = self._async_decode_prep_armed
        self._async_decode_prep_armed = False
        if self._history_capacity is not None:
            history, slots, _ = self._require_retained_in_graph_binding()
            history.prepare_in_graph(
                slots[:padded_bs],
                req_pool_indices[:padded_bs],
                self.state_in_tables[padded_bs - 1],
                self.state_out_tables[padded_bs - 1],
                actual_bs_dev=actual_bs_dev,
                async_fold=async_fold,
            )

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
        super().refresh_decode_metadata(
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
        async_fold = self._async_decode_prep_armed
        self._async_decode_prep_armed = False
        history = self._retained_history
        if history is None:
            return
        if self._verify_commit_ctx is None:
            history.skip_round(bs)
            return
        if self._execution_slots is None:
            raise RuntimeError("Retained GDN requires execution slots")
        history.prepare(
            self._execution_slots[num_extends : num_extends + bs],
            req_pool_indices[:bs],
            self.state_in_tables[bs - 1],
            self.state_out_tables[bs - 1],
            actual_bs=actual_bs,
            async_fold=async_fold,
        )

    def arm_async_decode_prep(self) -> None:
        self._async_decode_prep_armed = True

    def wait_pending_decode_prep(self) -> None:
        self._async_decode_prep_armed = False
        if self._retained_history is not None:
            self._retained_history.wait_pending_fold()

    def _prepare_prefill_state_inputs(
        self,
        layer_id,
        conv_states,
        recurrent_states,
        source_indices,
        live_indices,
        *,
        dtype: torch.dtype,
    ):
        initial, has_history = super()._prepare_prefill_state_inputs(
            layer_id,
            conv_states,
            recurrent_states,
            source_indices,
            live_indices,
            dtype=dtype,
        )
        history = self._retained_history
        if history is not None:
            if self._execution_slots is None:
                raise RuntimeError("Retained GDN requires execution slots")
            layers = self._state_layer_ids()
            slots = self._execution_slots[: live_indices.numel()]
            history.prepare_prefill(
                layers.index(layer_id),
                initial,
                has_history,
                conv_states,
                live_indices,
                slots,
                source_pages=source_indices,
            )
            # All layers share these counts. Clear them when their last gather
            # has consumed the history and its accepted convolution taps.
            if layer_id == layers[-1]:
                history.slot_state.index_fill_(0, slots, 0)
        return initial, has_history

    def _prefill_state_dtype(self, cache_dtype: torch.dtype) -> torch.dtype:
        return torch.float32 if self._history_capacity is not None else cache_dtype

    def _verify_conv_from_ring(
        self,
        mixed_qkv,
        conv_weights,
        conv_state,
        read_indices,
        write_indices,
        *,
        layer_id,
        batch_size,
        verify_width,
        activation,
        bias,
    ) -> torch.Tensor | None:
        history = self._retained_history
        if history is None:
            return None
        layer = self._state_layer_ids().index(layer_id)
        if layer == 0:
            history.begin_verify(
                self.state_in_tables[batch_size - 1],
                self.state_out_tables[batch_size - 1],
            )
        return gdn_retained_conv_update(
            mixed_qkv,
            conv_weights,
            conv_state=conv_state,
            ring=history.ring[layer],
            heads=history.heads[:batch_size],
            slots=history.decode_slots[:batch_size],
            read_indices=read_indices[:batch_size],
            write_indices=write_indices[:batch_size],
            query_start_loc=self.forward_metadata.query_start_loc[: batch_size + 1],
            verify_width=verify_width,
            activation=activation,
            bias=bias,
        )

    def prepare_pending_recurrent_state(
        self, slots: torch.Tensor, frontier: torch.Tensor, *, allow_defer: bool
    ) -> None:
        pending = self._pending_state
        if pending is None:
            return
        metadata = self._deferred_verify_metadata(allow_defer=allow_defer)
        reads = None
        if metadata is not None:
            reads = torch.stack(
                [
                    metadata.state_in_blocks_by_group[group][: slots.numel()]
                    for group in self._state_groups()
                ]
            )
        pending.prepare(
            slots,
            frontier,
            enabled=metadata is not None,
            reads=reads,
        )

    def prepare_recurrent_state_acceptance(
        self, stopped: torch.Tensor, frontier: torch.Tensor, *, allow_defer: bool
    ) -> None:
        pending = self._pending_state
        if pending is not None:
            # Target preparation is captured, while acceptance can run outside
            # the graph. Refresh its host choice after an eager prefill/mixed
            # forward, which may have disabled deferral since capture.
            pending.enabled = (
                self._deferred_verify_metadata(allow_defer=allow_defer) is not None
            )
            if pending.enabled:
                pending.prepare_acceptance(stopped, frontier)

    def materialize_recurrent_state(self, slots: torch.Tensor | None) -> None:
        if self._pending_state is not None:
            self._pending_state.materialize(slots)

    def _replay_inputs(self, layer_id, seq_len, a, b, *, A_log, dt_bias):
        if self._retained_history is not None:
            return None
        payload, av, bv = super()._replay_inputs(
            layer_id, seq_len, a, b, A_log=A_log, dt_bias=dt_bias
        )
        pending = self._pending_state
        if pending is not None and pending.enabled:
            return BankedConvReplayPayload(
                payload, av, bv, pending.bank, pending.payload.stride(0)
            )
        return payload, av, bv

    def _pending_replay_descriptor(
        self, layer_id: int, batch: int
    ) -> GdnPendingReplay | GdnRetainedReplay | GdnFlashInferReplay | None:
        if self._retained_history is not None:
            index = self._state_layer_ids().index(layer_id)
            return self._retained_history.descriptor(
                index, batch, self.state_out_tables[batch - 1]
            )
        pending = self._pending_state
        if pending is not None and pending.enabled:
            # Banked chain convolution waits for the snapshot and old state
            # before releasing its dependent. The packed view is a host view
            # of the convolution output, so it introduces no new producer.
            return pending.descriptor(
                self._gdn_replay.layer_ids.index(layer_id),
                batch,
                after_convolution=(
                    self.replay_ssm
                    and self._verify_conv_writes_rows
                    and self.tree_verify is None
                ),
            )
        return None

    def _replay_commit(self, payload, parameters, **tables) -> None:
        pending = self._pending_state
        if pending is not None and pending.enabled:
            pending.accept(
                tables["accepted_length"],
                read_indices=tables["read_indices"],
                write_indices=tables["write_indices"],
            )
        else:
            super()._replay_commit(payload, parameters, **tables)

    def commit_verified_state(
        self, accepted_length: torch.Tensor, *, accepted_path: torch.Tensor | None
    ) -> None:
        if self._retained_history is None:
            super().commit_verified_state(accepted_length, accepted_path=accepted_path)
        elif self._verify_commit_ctx is not None:
            if self._request_stopped is None or accepted_path is not None:
                raise RuntimeError(
                    "retained GDN commit requires stop flags and a chain verify"
                )
            self._retained_history.commit(accepted_length, self._request_stopped)
            self._verify_commit_ctx = None

    def slot_state_exporters(self):
        owners = super().slot_state_exporters()
        return owners if self._pending_state is None else (*owners, self._pending_state)
