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

"""KDA (Kimi Delta Attention) backends: the scan seams KDA overrides on the
shared linear-attention machinery, and the composite wrapper KDA hybrids use.
See ``KdaAttnBackend`` for what separates the family from GDN."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.gdn import GdnStateCheckpoints
from tokenspeed_kernel.ops.attention.kda import (
    KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS,
    KdaFusesProducersMemo,
    KdaOutputNorm,
    KdaPrefillCapacity,
    KdaPrefillConv,
    KdaPrefillGateProjection,
    KdaPrefillPlan,
    KdaQkvRing,
    KdaRetainedHistory,
    KdaRetainedRecords,
    build_kda_prefill_plan,
    kda_fused_paged_verify,
    kda_fused_paged_verify_uses_split_producers,
    kda_materialize_retained_state,
    kda_paged_prefill,
    kda_paged_prefill_fuses_conv,
    kda_paged_prefill_projects_gate,
    kda_paged_prefill_stores_state_checkpoints,
    kda_paged_prefill_supports_capacity,
    kda_prefill_takes_plan,
)
from tokenspeed_kernel.ops.attention.kda import (
    kda_recurrent_layout as kda_recurrent_layout_default,
)
from tokenspeed_kernel.ops.attention.kda import (
    kda_reset_retained_length,
    kda_retained_supported,
    kda_verify_conv_update,
    refresh_kda_prefill_plan,
    resolve_kda_batched_retained_commit,
    resolve_kda_batched_retained_materialize,
    resolve_kda_batched_retained_prepare,
)
from tokenspeed_kernel.ops.model.kimi_k3 import (
    KimiK3KdaInputProjection,
    kimi_k3_kda_front,
    kimi_k3_kda_front_serves,
    kimi_k3_kda_project,
)
from tokenspeed_kernel.platform import current_platform
from typing_extensions import override

from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
from tokenspeed.runtime.execution.slot_state import stream_scope
from tokenspeed.runtime.layers.attention.backends.state.mamba import (
    _reject_skip_term,
    logger,
)
from tokenspeed.runtime.layers.attention.backends.state.prefill_capacity import (
    CapacityPrefillBackend,
    CapacityPrefillMetadata,
)
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport
from tokenspeed.runtime.layers.attention.kv_cache.recipes.kda import (
    kda_history_capacity,
)
from tokenspeed.runtime.utils.cuda_stream import StreamFork

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.attention.configs.base import (
        AttnConfig,
        SoftmaxAttnConfig,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool


KDA_PREFILL_BACKENDS = ("auto", "triton", "flashkda", "cutedsl_kda", "cudnn")


def resolve_kda_backend(kda_backend: str) -> str:
    """Resolve the KDA prefill backend policy for runtime construction.

    On AMD, the backend policy is ignored and compatible kernels are selected
    using registry priority. On NVIDIA, ``auto`` picks ``cutedsl_kda`` when its
    device-specific implementation is available, ``flashkda`` on SM90+, and
    ``triton`` otherwise. Explicit CuteDSL selection is validated against device
    support. Decode is unaffected.

    Args:
        kda_backend: Normalized prefill backend name from the launch arguments.

    Returns:
        The resolved prefill backend name passed to ``KdaAttnBackend``.
    """
    platform = current_platform()
    if platform.is_amd:
        # Named backend policies are NVIDIA-specific; let the registry decide.
        return "auto"

    from tokenspeed_kernel.ops.attention.kda.cute_dsl import cutedsl_kda_supported

    if kda_backend == "auto":
        if cutedsl_kda_supported():
            resolved = "cutedsl_kda"
        elif platform.is_hopper_plus:
            resolved = "flashkda"
        else:
            resolved = "triton"
        logger.info(f"KDA prefill backend auto-resolved to {resolved!s}")
        return resolved
    if kda_backend == "cutedsl_kda" and not cutedsl_kda_supported():
        raise ValueError(
            "--kda-backend cutedsl_kda requires an NVIDIA sm_100, sm_103 or sm_107 device"
        )
    if kda_backend == "cudnn":
        from tokenspeed_kernel.ops.attention.kda.cudnn import cudnn_kda_supported

        if not cudnn_kda_supported():
            raise ValueError(
                "--kda-backend cudnn requires an NVIDIA sm_100 or sm_103 device"
            )
    return kda_backend


@cache
def _prefill_scan_fuses_conv(dtype: torch.dtype, solution: str | None) -> bool:
    return kda_paged_prefill_fuses_conv(dtype, solution=solution)


def _slice_kda_prefill_inputs(
    num_real_tokens: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice packed KDA inputs to the real-token prefix along their token axis."""
    return (
        query[:, :num_real_tokens],
        key[:, :num_real_tokens],
        value[:, :num_real_tokens],
        gate[:, :num_real_tokens],
        beta[:, :num_real_tokens],
    )


def _pack_token_spans(
    tensor: torch.Tensor, spans: Sequence[tuple[int, int]]
) -> torch.Tensor:
    """Pack each ``[start, end)`` span of a packed input's token axis in order."""
    if len(spans) == 1:
        return tensor[:, spans[0][0] : spans[0][1]]
    return torch.cat([tensor[:, start:end] for start, end in spans], dim=1)


class KdaAttnBackend(CapacityPrefillBackend):
    """KDA attention backend with pluggable prefill backends (``KDA_PREFILL_BACKENDS``)
    and retained-history verify using per-execution-slot FP32 records and pre-convolution rings.
    """

    # Execution-slot workspace (never imaged): between materializations a
    # decoding request's accepted records and its last convolution inputs live
    # in its execution slot, not in its page. Retraction (fold_deferred_state),
    # a prefill continuation and the decode commit of an ended request write
    # both into the dense page before another reader sees it; a fresh slot
    # starts with count 0 and an unseeded ring.
    workspace_slot_state = (
        "_retained_records",
        "_retained_slot_state",
        "_replay_length",
        "_qkv_ring",
    )
    _verify_reads_committed_recurrent_state = True
    _verify_packed_qkv_views = True
    # The prefill scan stores each requested interior checkpoint: from inside
    # the scan where the selected kernel can (``_scan_stores_checkpoints``),
    # else by a second scan over each checkpointed row's tokens before it.
    _stores_in_forward_state_checkpoints = True
    # Eager forwards keep the same metadata contract as replay.
    _capacity_layout_when_uncaptured = True

    def _layer_decay_lower_bound(self, kwargs: dict) -> float | None:
        # KDA clamps decay per model with the layer's own floor; its config
        # carries none.
        return kwargs.get("lower_bound")

    def __init__(
        self,
        config: AttnConfig,
        spec: SoftmaxAttnConfig,
        *,
        enable_prefill_graph: bool,
        kda_backend: str,
        writes_state_checkpoints_in_forward: bool,
    ) -> None:
        """
        Args:
            config: The model's attention configuration.
            spec: The softmax component of ``config``.
            enable_prefill_graph: Whether prefill graphs may capture KDA layers.
            kda_backend: Resolved prefill backend (``resolve_kda_backend``).
            writes_state_checkpoints_in_forward: Whether the scheduler may give
                extend rows in-forward State checkpoints
                (``--enable-state-checkpoint-in-forward``). Where the prefill
                scan stores them itself, captured forwards store them through
                fixed checkpoint slots, so such forwards run inline too.
        """
        if config.is_draft:
            raise ValueError(
                "KDA draft execution is unsupported; use a full-attention draft"
            )
        super().__init__(config, spec)
        self._prefill_graph_enabled = enable_prefill_graph
        self._writes_state_checkpoints_in_forward = writes_state_checkpoints_in_forward
        # Resolved when a pool binds: whether the prefill scan stores in-forward
        # checkpoints at the pool's prefix granularity, and the interval a
        # captured scan stores them at (None: such forwards keep their breaks).
        self._scan_stores_checkpoints = False
        self._state_checkpoint_interval: int | None = None
        self.max_bs = config.max_bs
        # Capability validation uses the platform layout when binding the pool.
        self.kda_recurrent_layout = kda_recurrent_layout_default()
        if self.kda_recurrent_layout not in ("k_major", "v_major"):
            raise ValueError(
                f"unsupported KDA recurrent layout {self.kda_recurrent_layout!r}"
            )
        # Execution slots 1..max_bs plus null (0) and graph-padding (max_bs + 1).
        self._record_slot_count = RequestSlotLayout(self.max_bs).capacity
        self._retained_capacity = kda_history_capacity(
            config, self.speculative_num_draft_tokens
        )
        self._batched_replay_kernel = None
        self._batched_prepare_kernel = None
        self._batched_materialize_kernel = None
        self._verify_split_producers = False
        self._verify_fused_producers = KdaFusesProducersMemo()
        # RuntimeStates.stopped, bound by the executor (bind_request_stop_flags).
        self._request_stopped: torch.Tensor | None = None
        # INT64 [max_bs]: bound InputBuffers.execution_slots_buf (survives pool rebind).
        self._execution_slots: torch.Tensor | None = None
        # Whether the prefill kernel reads a forward's shared plan, each
        # recurrent layer's row in it, and the local heads it schedules; set
        # when a cache pool is bound.
        self._prefill_takes_plan = False
        self._prefill_plan_rows: dict[int, int] = {}
        self._prefill_plan_heads = 0
        self._reset_replay_state()
        self.kda_backend = kda_backend.strip().lower()
        if self.kda_backend not in KDA_PREFILL_BACKENDS:
            raise ValueError(
                f"--kda-backend must be one of {', '.join(KDA_PREFILL_BACKENDS)}; "
                f"got {self.kda_backend!r}"
            )
        # A kernel planning from capacity alone can be captured inline.
        self._prefill_supports_capacity = kda_paged_prefill_supports_capacity(
            self.dtype, solution=self._prefill_solution()
        )
        # A kernel projecting the gate itself reads the low-rank activations
        # instead of a materialized [T, heads * key_dim] gate.
        self._prefill_projects_gate = kda_paged_prefill_projects_gate(
            self.dtype, solution=self._prefill_solution()
        )
        logger.info(
            f"KDA prefill routes through {self.kda_backend!s}; decode remains on the "
            "platform-selected kernels",
        )

    @override
    def _prefill_state_dtype(self, cache_dtype: torch.dtype) -> torch.dtype:
        return torch.float32

    @override
    def _prefill_supports_strided_qkv(self) -> bool:
        return self.kda_backend in ("cutedsl_kda", "cudnn")

    @override
    def _prefill_scan_normalizes_qk(self) -> bool:
        return False

    def _prefill_solution(self) -> str | None:
        return None if self.kda_backend == "auto" else self.kda_backend

    @override
    def _fused_prefill_conv(
        self,
        mixed_qkv: torch.Tensor,
        conv_weights: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str | None,
        *,
        conv_states: torch.Tensor,
        blocks: torch.Tensor,
        has_history: torch.Tensor,
    ) -> KdaPrefillConv | None:
        metadata = self.forward_metadata
        if (
            bias is not None
            or activation != "silu"
            # A second checkpoint scan reads the convolved q, k and v.
            or (
                metadata.scan_state_checkpoints is not None
                and not self._scan_stores_checkpoints
            )
            or mixed_qkv.stride(-1) != 1
            or conv_weights.dtype != mixed_qkv.dtype
            or conv_states.dtype != mixed_qkv.dtype
            or not _prefill_scan_fuses_conv(mixed_qkv.dtype, self._prefill_solution())
        ):
            return None
        return KdaPrefillConv(conv_weights, conv_states, blocks, has_history)

    def _admits_capacity_prefill(self) -> bool:
        return self._prefill_graph_enabled and self._prefill_supports_capacity

    def _capacity_checkpoint_interval(self) -> int | None:
        return self._state_checkpoint_interval

    def _reset_replay_state(self) -> None:
        self._verify_producer_stream: torch.cuda.Stream | None = None
        self._verify_producer_forks: dict[int, StreamFork] = {}
        self._replay_workspace_ready = False
        # [execution slots, layers, window + 3, conv channels] in the
        # convolution state's dtype: each executing request's last raw
        # pre-convolution QKV rows per layer; row r holds the input at
        # position p with p mod (window + 3) == r.
        self._qkv_ring: torch.Tensor | None = None
        self._retained_records: torch.Tensor | None = None
        # INT32 [execution slots, 2]: per execution slot, the records accepted
        # since the dense base of its request's live page (one count every
        # layer shares) and the ring state (0: the ring holds no rows and the
        # page's convolution state is current; else the ring row of the next
        # candidate plus one). The decode commit writes both; prefill and
        # retraction folds and slot resets clear both at once, after every
        # layer has read them. A verify round applies the count only within
        # [0, capacity - window]; past that its prepare folds the records.
        self._retained_slot_state: torch.Tensor | None = None
        # Non-owning view into column 0 of _retained_slot_state (_retained_slot_state[:, :1],
        # stride=(2, 1)), not a separate allocation. Sharing one [slots, 2]
        # buffer with qkv_ring_state (column 1) keeps both fields paired so commit,
        # fold, and slot reset update or clear them together; this alias exposes
        # the count column to KdaRetainedHistory readers.
        self._replay_length: torch.Tensor | None = None
        # INT32 [max_bs, 2]: the prepare's per-row snapshot of the applied
        # count and the ring row of the first candidate, which the round's
        # verify and commit read.
        self._prepared_round_state: torch.Tensor | None = None
        # INT64 [max_bs]: the verify round's decode execution slots, left-aligned
        # so a captured graph reads them at fixed addresses.
        self._decode_execution_slots: torch.Tensor | None = None
        # Reference to this round's decode req_pool_indices for eager commit stop-flag lookup.
        self._decode_request_slots: torch.Tensor | None = None
        # The recurrent state dtype every layer shares (validate_cache_pool).
        self._retained_state_dtype: torch.dtype | None = None
        self._retained_histories: dict[tuple[int, int], KdaRetainedHistory] = {}
        self._qkv_rings: dict[tuple[int, int], KdaQkvRing] = {}
        self._replay_descriptors: torch.Tensor | None = None
        self._replay_group_indices: torch.Tensor | None = None
        self._descriptor_row_by_layer: dict[int, int] = {}
        # Group order of the descriptors' group indices. Group ids change
        # only when a pool is published, which resets this workspace.
        self._replay_group_ids: tuple[str, ...] = ()
        # Refreshed [groups, padded_bs] (source, live) page bank owned by
        # MambaStateAttentionBackend.state_{in,out}_tables, its rows in
        # _replay_group_ids order, which commit_verified_state reads directly.
        # The refresh sets it whenever it arms the verify commit.
        self._verify_page_bank: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    @override
    def deferred_state_commit(self) -> bool:
        return True

    @staticmethod
    def _replay_shape(kv_pool: CachePool) -> dict[str, int]:
        first_layer = min(kv_pool.state_group_by_layer)
        num_heads, head_dim = kv_pool.get_component(
            first_layer, "recurrent_state"
        ).shape[1:3]
        return {"num_heads": num_heads, "head_dim": head_dim}

    @override
    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        geometries = set()
        for layer in cache_pool.state_group_by_layer:
            conv = cache_pool.get_component(layer, "conv_state")
            recurrent = cache_pool.get_component(layer, "recurrent_state")
            pages, heads, dim, value_dim = recurrent.shape
            if (
                dim <= 0
                or value_dim != dim
                or recurrent.dtype not in (torch.float32, torch.bfloat16)
                or conv.shape != (pages, 3 * heads * dim, 3)
                or conv.dtype not in (self.dtype, torch.bfloat16)
                or conv.stride()[1:] != (3, 1)
                or conv.device != recurrent.device
                or any(
                    stride <= 0
                    for field in (conv, recurrent)
                    for stride in field.stride()
                )
            ):
                raise ValueError(
                    "retained KDA cache has incompatible state geometry or strides"
                )
            if not kda_retained_supported(
                self.dtype,
                recurrent_layout=self.kda_recurrent_layout,
                num_heads=heads,
                head_dim=dim,
                conv_kernel_size=conv.shape[-1] + 1,
            ):
                raise ValueError(
                    "retained KDA cache requires supported target verify geometry"
                )
            # One commit and fold launch serves every layer, and the commit
            # publishes a request's count against one page bound for all.
            geometries.add(
                (pages, heads, dim, conv.dtype, recurrent.dtype, recurrent.device)
            )
        if len(geometries) != 1:
            raise ValueError("retained KDA layers require common state geometry")

    @override
    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        # validate_cache_pool already checked every field before publication.
        super()._publish_cache_pool(cache_pool)
        self._reset_replay_state()
        shape = self._replay_shape(cache_pool)
        self._prefill_plan_rows = {
            layer_id: row
            for row, layer_id in enumerate(sorted(cache_pool.state_group_by_layer))
        }
        self._prefill_plan_heads = shape["num_heads"]
        self._prefill_takes_plan = kda_prefill_takes_plan(
            self.dtype,
            solution=None if self.kda_backend == "auto" else self.kda_backend,
        )
        # In-forward checkpoints sit at prefix-page multiples of a row's
        # start, so a scan storing them must store at that granularity.
        self._scan_stores_checkpoints = kda_paged_prefill_stores_state_checkpoints(
            self.dtype,
            solution=self._prefill_solution(),
            interval_granularity=cache_pool.arena.runtime_contract.prefix_granularity,
        )
        # Every checkpoint offset is a multiple of that granularity, so a
        # captured scan storing a state at each prefix page covers whichever
        # checkpoints a forward carries.
        self._state_checkpoint_interval = (
            cache_pool.arena.runtime_contract.prefix_granularity
            if self._writes_state_checkpoints_in_forward
            and self._scan_stores_checkpoints
            else None
        )
        self._batched_replay_kernel = resolve_kda_batched_retained_commit(
            self.dtype, recurrent_layout=self.kda_recurrent_layout, **shape
        )
        self._batched_prepare_kernel = resolve_kda_batched_retained_prepare(
            self.dtype, recurrent_layout=self.kda_recurrent_layout, **shape
        )
        self._batched_materialize_kernel = resolve_kda_batched_retained_materialize(
            self.dtype, recurrent_layout=self.kda_recurrent_layout, **shape
        )
        self._verify_split_producers = kda_fused_paged_verify_uses_split_producers(
            self.dtype,
            recurrent_layout=self.kda_recurrent_layout,
            **shape,
        )

    def _reset_graph_state(self) -> None:
        super()._reset_graph_state()
        self._retained_histories: dict[tuple[int, int], KdaRetainedHistory] = {}
        self._qkv_rings: dict[tuple[int, int], KdaQkvRing] = {}

    def _history_for_rows(self, layer_id, live_indices, record_slots):
        row = self._descriptor_row_by_layer[layer_id]
        correction, key, decay = self._retained_records[:, row].unbind(1)
        return KdaRetainedHistory(
            correction,
            key,
            decay,
            self._replay_length,
            live_indices,
            record_slots,
        )

    def _retained_history(self, layer_id, live_indices):
        key = (layer_id, live_indices.numel())
        history = self._retained_histories.get(key)
        if history is None or history.live_state_indices is not live_indices:
            history = self._history_for_rows(
                layer_id,
                live_indices,
                self._decode_execution_slots[: live_indices.numel()],
            )
            self._retained_histories[key] = history
        return history

    def _layer_qkv_ring(self, layer_id: int) -> torch.Tensor:
        """The layer's [record slots, window + 3, channels] pre-convolution ring rows."""
        return self._qkv_ring[:, self._descriptor_row_by_layer[layer_id]]

    def _qkv_ring_rows(self, layer_id: int, batch_size: int) -> KdaQkvRing:
        """The layer's pre-convolution ring with the first batch_size rows' heads."""
        key = (layer_id, batch_size)
        ring = self._qkv_rings.get(key)
        if ring is None:
            ring = KdaQkvRing(
                self._layer_qkv_ring(layer_id),
                self._prepared_round_state[:batch_size, 1],
            )
            self._qkv_rings[key] = ring
        return ring

    @override
    def bind_execution_slots(self, execution_slots: torch.Tensor) -> None:
        if (
            execution_slots.ndim != 1
            or execution_slots.dtype != torch.int64
            or execution_slots.numel() < self.max_bs
        ):
            raise ValueError(
                "execution slots must be an INT64 vector of at least max_bs rows"
            )
        self._execution_slots = execution_slots

    @override
    def reset_execution_workspace(
        self, execution_slots: torch.Tensor, *, stream: torch.Stream
    ) -> None:
        """Zero accepted counts and ring states for fresh execution slots."""
        super().reset_execution_workspace(execution_slots, stream=stream)
        if self._retained_slot_state is not None:
            with stream_scope(stream):
                self._retained_slot_state.index_fill_(0, execution_slots, 0)

    @override
    def deferred_decode_state_groups(self) -> frozenset[str]:
        # Accepted records stay in execution slots until a request ends or is
        # retracted (fold_deferred_state).
        return frozenset(self._state_groups())

    @override
    def bind_request_stop_flags(self, stopped: torch.Tensor) -> None:
        if stopped.ndim != 1 or stopped.dtype != torch.bool:
            raise ValueError("request stop flags must be a bool vector")
        self._request_stopped = stopped

    @override
    def fold_deferred_state(
        self, state_folds: Mapping[str, torch.Tensor], *, stream: torch.Stream
    ) -> None:
        """Fold listed victim slots' records and seeded ring taps into live pages, then reset replay state."""
        if self._retained_records is None or not state_folds:
            return
        group_starts = [0]
        page_parts = []
        slot_parts = []
        max_group_rows = 0
        for group_id in self._replay_group_ids:
            group_pairs = state_folds.get(group_id)
            count = 0 if group_pairs is None else int(group_pairs.shape[0])
            if count:
                max_group_rows = max(max_group_rows, count)
                page_parts.append(group_pairs[:, 0])
                slot_parts.append(group_pairs[:, 1])
            group_starts.append(group_starts[-1] + count)
        total_rows = group_starts[-1]
        if total_rows == 0:
            return
        num_starts = len(group_starts)
        with stream_scope(stream):
            # One pinned H2D copy of CSR group starts, pages and execution slots
            # keeps retraction asynchronous at 3 ops.
            packed = torch.cat(
                (
                    torch.tensor(group_starts, dtype=torch.int32),
                    *page_parts,
                    *slot_parts,
                )
            )
            packed = packed.pin_memory().to(self.device, non_blocking=True)
            pages = packed[num_starts : num_starts + total_rows]
            slots = packed[num_starts + total_rows :]
            self._materialize_retained_rows(
                packed[:num_starts],
                pages,
                slots,
                max_group_rows=max_group_rows,
            )
            kda_reset_retained_length(
                self._retained_slot_state,
                write_indices=pages,
                record_slots=slots,
                page_count=self._state_page_count(),
            )

    def _materialize_retained_rows(
        self,
        group_starts: torch.Tensor,
        pages: torch.Tensor,
        record_slots: torch.Tensor,
        *,
        max_group_rows: int,
    ) -> None:
        """Launch the cross-layer fold over CSR-grouped ``(page, slot)`` rows."""
        correction, key, decay = self._retained_records.unbind(2)
        _, _, heads, capacity, dim = correction.shape
        conv, _ = self._state_components(self._state_layer_ids()[0])
        self._batched_materialize_kernel(
            descriptors=self._replay_descriptors,
            group_indices=self._replay_group_indices,
            group_starts=group_starts,
            pages=pages,
            record_slots=record_slots,
            max_group_rows=max_group_rows,
            record_slot_count=self._record_slot_count,
            retained_correction=correction,
            retained_key=key,
            retained_decay=decay,
            retained_slot_state=self._retained_slot_state,
            history_capacity=capacity,
            draft_token_num=self.speculative_num_draft_tokens,
            num_heads=heads,
            head_dim=dim,
            conv_state_dtype=conv.dtype,
            recurrent_state_dtype=self._retained_state_dtype,
        )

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
        recurrent, initial = super()._prepare_prefill_state_inputs(
            layer_id,
            conv_states,
            recurrent_states,
            source_indices,
            live_indices,
            dtype=dtype,
        )
        if self._retained_records is not None:
            # Extend rows lead the forward; padding rows read the padding slot.
            slots = self._execution_slots[: live_indices.numel()]
            history = self._history_for_rows(layer_id, live_indices, slots)
            # A continued request's slot may hold accepted records and, in a
            # seeded ring, the convolution inputs its page lacks: the records
            # go into the gathered state and the ring's last three inputs
            # over the taps the gather copied into the live page, before the
            # prefill convolution reads them.
            kda_materialize_retained_state(
                recurrent,
                history=history,
                source_indices=source_indices,
                recurrent_layout=self.kda_recurrent_layout,
                conv_pool=conv_states,
                qkv_ring=self._layer_qkv_ring(layer_id),
                retained_slot_state=self._retained_slot_state,
            )
            # The scan starts from the gathered logical state and stores a
            # dense one into the live page, so these rows' execution slots
            # hold no accepted records any more, and their rings no rows the
            # page's convolution state lacks. Every layer's gather reads the
            # count and ring state they share, so they clear once, after the
            # last layer's gather, in a launch ordered behind it.
            if layer_id == self._state_layer_ids()[-1]:
                kda_reset_retained_length(
                    self._retained_slot_state,
                    write_indices=live_indices,
                    record_slots=slots,
                    page_count=recurrent_states.shape[0],
                )
        return recurrent, initial

    def _state_page_count(self) -> int:
        """The State pool's page count, which every KDA layer shares."""
        return self._state_components(self._state_layer_ids()[0])[1].shape[0]

    def _allocate_replay_workspace(self) -> None:
        """Allocate per-slot retained records, pre-convolution rings, replay state, and commit descriptors."""
        if self._replay_workspace_ready:
            return
        layer_ids = tuple(self._state_layer_ids())
        self._descriptor_row_by_layer = {
            layer_id: row for row, layer_id in enumerate(layer_ids)
        }
        self._replay_group_ids = tuple(self._state_groups())
        group_rows = {
            group_id: row for row, group_id in enumerate(self._replay_group_ids)
        }
        with torch.inference_mode(False):
            addresses = torch.zeros(
                (
                    len(layer_ids),
                    KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS,
                ),
                dtype=torch.uint64,
                device=self.device,
            )
            group_indices = torch.tensor(
                [group_rows[self._state_group_for(layer_id)] for layer_id in layer_ids],
                dtype=torch.int32,
                device=self.device,
            )
            first_conv, first_state = self._state_components(layer_ids[0])
            heads, dim = first_state.shape[1:3]
            self._retained_state_dtype = first_state.dtype
            # A request keeps its record row, its execution slot, when the
            # batch is reordered.
            self._retained_records = torch.zeros(
                (
                    self._record_slot_count,
                    len(layer_ids),
                    3,
                    heads,
                    self._retained_capacity,
                    dim,
                ),
                dtype=torch.float32,
                device=self.device,
            )
            self._retained_slot_state = torch.zeros(
                (self._record_slot_count, 2), dtype=torch.int32, device=self.device
            )
            self._replay_length = self._retained_slot_state[:, :1]
            self._prepared_round_state = torch.zeros(
                (self.max_bs, 2), dtype=torch.int32, device=self.device
            )
            self._decode_execution_slots = torch.zeros(
                self.max_bs, dtype=torch.int64, device=self.device
            )
            if self._verify_split_producers and first_conv.is_cuda:
                self._verify_producer_stream = torch.cuda.Stream(
                    device=first_conv.device, priority=-1
                )
                self._verify_producer_forks = {
                    layer_id: StreamFork(self._verify_producer_stream)
                    for layer_id in layer_ids
                }
            # The convolution's 3 past inputs and one window per execution slot
            # and layer, in the convolution state's dtype: verify reads the
            # same values the page holds.
            self._qkv_ring = torch.zeros(
                (
                    self._record_slot_count,
                    len(layer_ids),
                    self.speculative_num_draft_tokens + 3,
                    first_conv.shape[1],
                ),
                dtype=first_conv.dtype,
                device=self.device,
            )
            descriptors = []
            for row, layer in enumerate(layer_ids):
                conv, recurrent = self._state_components(layer)
                ring = self._qkv_ring[:, row]
                descriptors.append(
                    [
                        ring.data_ptr(),
                        conv.data_ptr(),
                        conv.shape[0],
                        ring.stride(1),
                        conv.stride(0),
                        conv.stride(1),
                        conv.stride(2),
                        recurrent.data_ptr(),
                        *recurrent.stride(),
                        ring.stride(0),
                    ]
                )
            addresses.copy_(
                torch.tensor(descriptors, dtype=torch.uint64, device=self.device)
            )
            self._replay_descriptors = addresses
            self._replay_group_indices = group_indices
            if first_state.is_cuda and not torch.cuda.is_current_stream_capturing():
                # Compile the prepare launches before serving: one padding row
                # over the null record row takes the serving signature and
                # changes nothing.
                padding = torch.full(
                    (len(self._replay_group_ids), 1),
                    self.pad_slot_id,
                    dtype=torch.int32,
                    device=self.device,
                )
                self._prepare_retained_rows(
                    padding,
                    padding,
                    torch.zeros(2, dtype=torch.int32, device=self.device),
                    self._decode_execution_slots[:1],
                )
                # Compile the retraction fold and reset launches before serving.
                pad_page = torch.full(
                    (1,), self.pad_slot_id, dtype=torch.int32, device=self.device
                )
                pad_slot = torch.zeros(1, dtype=torch.int32, device=self.device)
                self._materialize_retained_rows(
                    torch.zeros(
                        len(self._replay_group_ids) + 1,
                        dtype=torch.int32,
                        device=self.device,
                    ),
                    pad_page,
                    pad_slot,
                    max_group_rows=1,
                )
                kda_reset_retained_length(
                    self._retained_slot_state,
                    write_indices=pad_page,
                    record_slots=pad_slot,
                    page_count=self._state_page_count(),
                )

        self._replay_workspace_ready = True

    @override
    def _init_verify_commit_scratch(self, max_bs: int) -> None:
        del max_bs

    @override
    def supports_in_graph_decode_refresh(self) -> bool:
        # KDA retained-history decode prepares per-execution-slot records and
        # ring heads outside the graph via refresh_decode_metadata.
        return False

    @override
    def prepare_graph_state_commit(self, bs: int):
        # KDA retained-history commit binds per-step request slots outside the graph.
        return None

    @override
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
        # The refresh arms the commit exactly when it prepared a verify round
        # over live rows: an eager or graph decode, or a mixed forward's
        # decode rows. Each reaches its verify only after this point.
        if self._verify_commit_ctx is not None:
            # Left-align decode rows' execution slots so verify/commit index from 0.
            self._decode_execution_slots[:bs].copy_(
                self._execution_slots[num_extends : num_extends + bs]
            )
            self._decode_request_slots = req_pool_indices[:bs]
            self._verify_page_bank = (
                self.state_in_tables[bs - 1],
                self.state_out_tables[bs - 1],
            )
            self._prepare_retained_history(bs, actual_bs)
        else:
            self._decode_request_slots = None
            self._verify_page_bank = None

    def _prepare_retained_history(self, bs: int, actual_bs: int) -> None:
        """Ready every layer's retained history for verify in one cross-layer launch.

        Reads shared count ``H`` only: copies dense base into distinct live
        blocks when fitting (``0 <= H <= C - T``), folds ``[0, H)`` when
        overflowing (``C - T < H <= C``), or copies the base when invalid.
        """
        if not self._replay_descriptors.is_cuda:
            # CPU-only metadata tests run no kernels, as in the record refresh.
            return
        self._prepare_retained_rows(
            self.state_in_tables[bs - 1][:, :actual_bs],
            self.state_out_tables[bs - 1][:, :actual_bs],
            self.forward_metadata.query_start_loc[: actual_bs + 1],
            self._decode_execution_slots[:actual_bs],
        )

    def _prepare_retained_rows(
        self,
        source_pages: torch.Tensor,
        live_pages: torch.Tensor,
        query_start_loc: torch.Tensor,
        record_slots: torch.Tensor,
    ) -> None:
        """Launch the batched prepare over [groups, rows] source and live pages."""
        correction, key, decay = self._retained_records.unbind(2)
        _, _, heads, capacity, dim = correction.shape
        conv, _ = self._state_components(self._state_layer_ids()[0])
        self._batched_prepare_kernel(
            descriptors=self._replay_descriptors,
            group_indices=self._replay_group_indices,
            source_indices=source_pages,
            live_indices=live_pages,
            query_start_loc=query_start_loc,
            record_slots=record_slots,
            record_slot_count=self._record_slot_count,
            retained_correction=correction,
            retained_key=key,
            retained_decay=decay,
            retained_slot_state=self._retained_slot_state,
            prepared_round_state=self._prepared_round_state[: record_slots.numel()],
            history_capacity=capacity,
            draft_token_num=self.speculative_num_draft_tokens,
            num_heads=heads,
            head_dim=dim,
            conv_state_dtype=conv.dtype,
            recurrent_state_dtype=self._retained_state_dtype,
        )

    @override
    def _ensure_verify_scratch(self, bs: int, draft_token_num: int) -> None:
        self._allocate_replay_workspace()

    @override
    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        self._ensure_verify_scratch(max_bs, draft_token_num)
        payload_bytes = (
            self._qkv_ring.nbytes
            + self._retained_records.nbytes
            + self._retained_slot_state.nbytes
        )
        metadata_bytes = sum(
            tensor.nbytes
            for tensor in (
                self._replay_descriptors,
                self._replay_group_indices,
                self._decode_execution_slots,
                self._prepared_round_state,
            )
            if tensor is not None
        )
        return payload_bytes + metadata_bytes

    def _kda_gate(
        self,
        g_raw: torch.Tensor | None,
        f_a_out: torch.Tensor | None,
        f_b_weight: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Resolve the raw per-channel gate for scans and record verification.

        Use the model's precomputed gate when supplied; otherwise apply the
        second projection to the low-rank activation.

        Args:
            g_raw: Gate the model already materialized, when it did.
            f_a_out: Low-rank gate activation feeding the GEMV.
            f_b_weight: Second gate projection.

        Returns:
            The gate, or None when the model supplied neither form.
        """
        if g_raw is None and f_a_out is not None:
            return torch.nn.functional.linear(f_a_out, f_b_weight)
        else:
            return g_raw

    @override
    def tree_support(self) -> TreeSupport:
        blocker = "the fused KDA verify kernel follows a chain; no draft trees yet"
        return TreeSupport(verify_blocker=blocker, draft_blocker=blocker)

    def _verify_splits_producers(
        self,
        *,
        g_raw: torch.Tensor | None,
        bias: torch.Tensor | None,
        num_heads: int,
        head_dim: int,
        draft_token_num: int,
        batch_size: int,
    ) -> bool:
        """Whether the retained verify takes its convolution and gate from
        separate producer launches."""
        # Preserve main's small-batch fused producers within the retained path.
        return self._verify_split_producers and not (
            g_raw is None
            and bias is None
            and self._verify_fused_producers(
                self.dtype,
                recurrent_layout=self.kda_recurrent_layout,
                num_heads=num_heads,
                head_dim=head_dim,
                draft_token_num=draft_token_num,
                batch_size=batch_size,
            )
        )

    def _retained_verify_inputs(
        self, layer_id: int, batch_size: int, state_in_blocks: torch.Tensor
    ) -> tuple[
        KdaQkvRing, torch.Tensor, KdaRetainedHistory, torch.Tensor, torch.Tensor
    ]:
        """The retained verify's per-step operands for ``layer_id``: the
        pre-convolution ring, the live state pages, the records, the query
        boundaries and the state pages it reads."""
        qkv_ring = self._qkv_ring_rows(layer_id, batch_size)
        live_indices = self.forward_metadata.state_out_blocks_by_group[
            self._state_group_for(layer_id)
        ]
        history = self._retained_history(layer_id, live_indices)
        query_start_loc = self.forward_metadata.query_start_loc[: batch_size + 1]
        read_indices = state_in_blocks[:batch_size]
        return qkv_ring, live_indices, history, query_start_loc, read_indices

    @override
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        token_to_kv_pool,
        bs: int,
        save_kv_cache: bool = True,
        *,
        input_projection: KimiK3KdaInputProjection | None = None,
        **kwargs,
    ):
        """The shared decode step. With ``input_projection``, ``mixed_qkv``,
        ``f_a_out`` and ``beta_raw`` are views of its output, not yet written:
        a retained verify that one launch serves together with the projection
        runs both (``kimi_k3_kda_front``), and every other step runs the
        projection first."""
        if input_projection is not None:
            output = self._verify_with_input_projection(input_projection, bs, kwargs)
            if output is not None:
                return output
            kimi_k3_kda_project(input_projection)
        return super().forward_decode(
            q,
            k,
            v,
            layer,
            token_to_kv_pool,
            bs,
            save_kv_cache=save_kv_cache,
            **kwargs,
        )

    def _verify_with_input_projection(
        self, projection: KimiK3KdaInputProjection, bs: int, kwargs: dict
    ) -> torch.Tensor | None:
        """The output of a retained verify step, from one launch that also runs
        its input projection; None where that launch does not serve the step,
        which then runs ``_verify`` (``forward_decode``)."""
        seq_len = kwargs["seq_len"]
        head_dim = kwargs["head_v_dim"]
        heads = kwargs["value_dim"] // kwargs["attention_tp_size"] // head_dim
        draft_token_num = seq_len // bs
        lower_bound = self._layer_decay_lower_bound(kwargs)
        # Every condition is a correctness requirement: the launch reproduces
        # only the fused retained verify (``_verify``) over the projection.
        if (
            # It leaves the state to the post-forward commit.
            not self.deferred_state_commit
            # It reads one window of equal width a request.
            or self.forward_metadata.packed_verify
            # Its convolution has no bias, it derives the decay gate from f_a,
            # it returns the output before the gated norm, and it reads V-major
            # state.
            or kwargs["bias"] is not None
            or kwargs.get("g_raw") is not None
            or kwargs.get("output_norm") is not None
            or self.kda_recurrent_layout != "v_major"
            # It runs the convolution and gate producers inside the verify.
            or self._verify_splits_producers(
                g_raw=None,
                bias=None,
                num_heads=heads,
                head_dim=head_dim,
                draft_token_num=draft_token_num,
                batch_size=bs,
            )
            # The kernel's own bounds: rows, the verify's plan and the shapes.
            or not kimi_k3_kda_front_serves(
                projection,
                batch_size=bs,
                draft_token_num=draft_token_num,
                num_heads=heads,
                head_dim=head_dim,
                history_capacity=self._retained_capacity,
                lower_bound=lower_bound,
                ring_dtype=self._qkv_ring.dtype,
            )
        ):
            return None
        layer_id = kwargs["layer_id"]
        state_in_blocks, _, _, ssm_comp = self.layer_state(layer_id)
        qkv_ring, _, history, query_start_loc, read_indices = (
            self._retained_verify_inputs(layer_id, bs, state_in_blocks)
        )
        return kimi_k3_kda_front(
            projection,
            conv_weights=kwargs["conv_weights"],
            f_b_weight=kwargs["f_b_weight"],
            A_log=kwargs["A_log"],
            dt_bias=kwargs["dt_bias"],
            state_pool=ssm_comp,
            read_indices=read_indices,
            num_heads=heads,
            head_dim=head_dim,
            draft_token_num=draft_token_num,
            lower_bound=lower_bound,
            retained_records=KdaRetainedRecords(
                history=history, qkv_ring=qkv_ring, query_start_loc=query_start_loc
            ),
        )

    @override
    def _verify(
        self,
        mixed_qkv: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_comp: torch.Tensor,
        ssm_comp: torch.Tensor,
        state_in_blocks: torch.Tensor,
        *,
        layer_id: int,
        bias: torch.Tensor | None,
        g_raw: torch.Tensor | None,
        f_a_out: torch.Tensor | None,
        f_b_weight: torch.Tensor | None,
        beta_raw: torch.Tensor | None,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        batch_size: int,
        draft_token_num: int,
        value_dim: int,
        attn_tp_size: int,
        head_v_dim: int,
        lower_bound: float | None,
        output_norm: KdaOutputNorm | None,
    ) -> torch.Tensor:
        """Run retained verify (fused or split producers) reading/writing the slot's pre-convolution ring."""
        rows = batch_size * draft_token_num
        heads = value_dim // attn_tp_size // head_v_dim
        split = self._verify_splits_producers(
            g_raw=g_raw,
            bias=bias,
            num_heads=heads,
            head_dim=head_v_dim,
            draft_token_num=draft_token_num,
            batch_size=batch_size,
        )
        qkv_ring, live_indices, history, query_start_loc, read_indices = (
            self._retained_verify_inputs(layer_id, batch_size, state_in_blocks)
        )
        split_producers = {}
        if split:
            verify_rows = mixed_qkv[:rows]
            if live_indices.shape[0] == batch_size:
                # The history's own vectors are these rows already: its
                # record slots are self._decode_execution_slots[:batch_size].
                live_rows, slot_rows = live_indices, history.record_slots
            else:
                live_rows = live_indices[:batch_size]
                slot_rows = self._decode_execution_slots[:batch_size]
            fork = self._verify_producer_forks[layer_id]
            with fork.scope(enable=True) as producer_fork:
                with producer_fork.branch():
                    g_raw = self._kda_gate(g_raw, f_a_out, f_b_weight)[:rows]
                conv_qkv = kda_verify_conv_update(
                    verify_rows,
                    conv_weights,
                    read_indices,
                    live_indices=live_rows,
                    qkv_ring=qkv_ring,
                    record_slots=slot_rows,
                    page_count=ssm_comp.shape[0],
                    num_heads=heads,
                    head_dim=head_v_dim,
                    draft_token_num=draft_token_num,
                    recurrent_layout=self.kda_recurrent_layout,
                    bias=bias,
                    query_start_loc=query_start_loc,
                )
            # Eager allocations on the producer stream stay live through
            # the consumer's verify. Graph capture owns its allocations.
            if not torch.cuda.is_current_stream_capturing():
                consumer_stream = torch.cuda.current_stream()
                g_raw.record_stream(consumer_stream)
            split_producers = {
                "g_raw": g_raw,
                "conv_qkv": conv_qkv,
            }
        else:
            if bias is not None:
                raise ValueError("fused KDA convolution does not support a bias")
            # The registered kernel owns an absent gate's projection.
            split_producers = {"g_raw": None if g_raw is None else g_raw[:rows]}
        retained_records = KdaRetainedRecords(
            history=history,
            # The split convolution producer already read and wrote the ring.
            qkv_ring=None if split else qkv_ring,
            query_start_loc=query_start_loc,
        )
        num_value_heads = value_dim // attn_tp_size // head_v_dim
        fused_out = kda_fused_paged_verify(
            mixed_qkv,
            conv_weights,
            f_a_out,
            f_b_weight,
            beta_raw,
            A_log,
            dt_bias,
            state_pool=ssm_comp,
            read_indices=read_indices,
            num_heads=num_value_heads,
            head_dim=head_v_dim,
            draft_token_num=draft_token_num,
            lower_bound=lower_bound,
            recurrent_layout=self.kda_recurrent_layout,
            retained_records=retained_records,
            output_norm=output_norm,
            override=None,
            solution=None,
            **split_producers,
        )
        return fused_out

    @override
    def warmup_decode_kernels(self) -> None:
        """Compile the post-verify commit (``commit_verified_state``) over one
        padding row: an empty window over padding pages, the null record row
        and no request slot, which publishes and materializes nothing. Every
        decode round commits, a plain decode's one token included, so a
        decode role holds the retained workspace from the pool's bind
        (``preallocate_verify_workspace``) before any forward."""
        super().warmup_decode_kernels()
        if not self.deferred_state_commit:
            return
        pages = torch.full(
            (len(self._replay_group_ids), 1),
            self.pad_slot_id,
            dtype=torch.int32,
            device=self.device,
        )
        self._launch_commit(
            source_pages=pages,
            live_pages=pages,
            accepted_length=torch.zeros(1, dtype=torch.int32, device=self.device),
            query_start_loc=torch.zeros(2, dtype=torch.int32, device=self.device),
            request_slots=torch.full((1,), -1, dtype=torch.int64, device=self.device),
            draft_token_num=int(self.speculative_num_draft_tokens),
        )

    @override
    def commit_verified_state(
        self, accepted_length: torch.Tensor, *, accepted_path: torch.Tensor | None
    ) -> None:
        """Replay and eagerly commit this round's accepted KDA prefix (a chain:
        KDA refuses draft trees)."""
        ctx = self._verify_commit_ctx
        if ctx is None:
            return

        _, draft_token_num, _ = ctx
        bs = accepted_length.shape[0]
        # The refresh that armed ctx set the page bank, over the groups of the
        # prepared descriptors (a pool publication resets both).
        source_pages, live_pages = self._verify_page_bank
        metadata = (
            self._mixed_forward_metadata.decode
            if self._mixed_forward_metadata is not None
            else self.forward_metadata
        )
        self._launch_commit(
            source_pages=source_pages[:, :bs],
            live_pages=live_pages[:, :bs],
            accepted_length=accepted_length,
            query_start_loc=metadata.query_start_loc[: bs + 1],
            request_slots=self._decode_request_slots[:bs],
            draft_token_num=draft_token_num,
        )
        self._verify_commit_ctx = None
        self._decode_request_slots = None
        self._verify_page_bank = None
        return

    def _launch_commit(
        self,
        *,
        source_pages: torch.Tensor,
        live_pages: torch.Tensor,
        accepted_length: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_slots: torch.Tensor,
        draft_token_num: int,
    ) -> None:
        """One launch that publishes each continuing request's accepted count
        and next ring head without writing a block, and materializes both
        states for requests that ended in this forward."""
        bs = accepted_length.shape[0]
        first_layer = self._state_layer_ids()[0]
        conv, state = self._state_components(first_layer)
        if self._request_stopped is None:
            raise RuntimeError(
                "the KDA decode commit needs the request stop flags "
                "(bind_request_stop_flags)"
            )
        if self._retained_records is None:
            raise RuntimeError(
                "the KDA decode commit needs the retained workspace "
                "(preallocate_verify_workspace)"
            )
        correction, key, decay = self._retained_records.unbind(2)
        self._batched_replay_kernel(
            descriptors=self._replay_descriptors,
            group_indices=self._replay_group_indices,
            read_indices=source_pages,
            write_indices=live_pages,
            accepted_length=accepted_length,
            query_start_loc=query_start_loc,
            record_slots=self._decode_execution_slots[:bs],
            record_slot_count=self._record_slot_count,
            retained_correction=correction,
            retained_key=key,
            retained_decay=decay,
            retained_slot_state=self._retained_slot_state,
            prepared_round_state=self._prepared_round_state[:bs],
            request_slots=request_slots,
            request_stopped=self._request_stopped,
            draft_token_num=draft_token_num,
            history_capacity=self._retained_capacity,
            num_heads=state.shape[1],
            head_dim=state.shape[2],
            conv_width=conv.shape[-1] + 1,
            conv_state_dtype=conv.dtype,
            recurrent_state_dtype=state.dtype,
        )

    @override
    def _prefill_scan(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        recurrent_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        *,
        layer_id: int,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        D: torch.Tensor | None,
        a: torch.Tensor | None,
        b: torch.Tensor | None,
        g_raw: torch.Tensor | None,
        f_a_out: torch.Tensor | None,
        f_b_weight: torch.Tensor | None,
        beta_raw: torch.Tensor | None,
        seq_len: int,
        num_real_tokens: int,
        lower_bound: float | None,
        qk_l2norm: bool,
        cu_seqlens_cpu: torch.Tensor | None = None,
        state_checkpoints: GdnStateCheckpoints | None = None,
        conv: KdaPrefillConv | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run an exact-length or fixed-capacity KDA scan with live boundaries.

        Ordinary metadata slices inputs to the real-token prefix. Capacity
        metadata retains the physical packed extent; GPU boundaries determine
        live work, so that extent is not a live-token count. The scan masks
        loads past the live boundaries; inline output padding is cleared by the
        in-graph scrub. Only an ordinary break uses the handoff copy. A
        prefill graph runs a checkpointing forward on ordinary metadata at its
        eager breaks, so the output is zero-padded to ``seq_len`` rows there.

        ``cu_seqlens_cpu`` is the required metadata-built int64 mirror of
        ``query_start_loc``. It supplies exact-length host planning and
        capacity admission without a per-layer synchronizing D2H. The prepared
        capacity path builds its chunk plan on device instead of on the host.

        ``state_checkpoints`` is the forward's checkpoint plan. A scan that
        stores interior states (``_scan_stores_checkpoints``) fills it
        itself; otherwise ``_checkpoint_prefix_states`` computes the plan
        rows the forward publishes, and its other rows stay unwritten.

        ``conv`` is the convolution ``_fused_prefill_conv`` left to the
        kernel, which then reads q, k and v as the raw projection rows.
        """
        _reject_skip_term(D)
        if not qk_l2norm:
            raise ValueError("the KDA prefill scan always L2-normalizes q and k")
        head_k_dim = query.shape[3]
        num_value_heads = value.shape[2]

        beta_kda = beta_raw.view(1, seq_len, num_value_heads)
        gate_projection = None
        if g_raw is None and f_a_out is not None and self._prefill_projects_gate:
            # The scan projects the gate from the low-rank rows itself.
            gate_projection = KdaPrefillGateProjection(
                f_a_out[:num_real_tokens], f_b_weight
            )
            g_kda = None
            query, key, value, beta_kda = (
                tensor[:, :num_real_tokens] for tensor in (query, key, value, beta_kda)
            )
        else:
            g_kda = self._kda_gate(g_raw, f_a_out, f_b_weight).view(
                1, seq_len, num_value_heads, head_k_dim
            )
            query, key, value, g_kda, beta_kda = _slice_kda_prefill_inputs(
                num_real_tokens, query, key, value, g_kda, beta_kda
            )

        if cu_seqlens_cpu is None:
            raise RuntimeError(
                "KDA prefill scan requires the metadata-built cu_seqlens_cpu "
                "hint; init_forward_metadata constructs it for every extend "
                "batch"
            )

        if query_start_loc.dtype != torch.int64:
            raise RuntimeError("KDA prefill requires metadata-built int64 boundaries")
        if state_checkpoints is not None and not self._scan_stores_checkpoints:
            state_checkpoints.states.index_copy_(
                0,
                self.forward_metadata.scan_checkpoint_rows,
                self._checkpoint_prefix_states(
                    (query, key, value, g_kda, beta_kda),
                    recurrent_state,
                    cu_seqlens_cpu,
                    gate_projection=gate_projection,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    lower_bound=lower_bound,
                ),
            )
        kda_result = kda_paged_prefill(
            query,
            key,
            value,
            g_kda,
            beta_kda,
            A_log,
            dt_bias,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            cu_seqlens_cpu=cu_seqlens_cpu,
            capacity=(
                KdaPrefillCapacity(seq_len, query_start_loc.numel() - 1)
                if isinstance(self.forward_metadata, CapacityPrefillMetadata)
                else None
            ),
            lower_bound=lower_bound,
            solution=self._prefill_solution(),
            recurrent_layout=self.kda_recurrent_layout,
            plan=self._eager_prefill_metadata().prefill_scan_plan,
            plan_layer=self._prefill_plan_rows[layer_id],
            conv=conv,
            state_checkpoints=(
                state_checkpoints if self._scan_stores_checkpoints else None
            ),
            gate_projection=gate_projection,
        )

        out = kda_result.out.squeeze(0)
        if out.shape[0] < seq_len:
            # A live scan at a padded graph bucket's eager break; zero the rest.
            out = torch.nn.functional.pad(out, (0, 0, 0, 0, 0, seq_len - out.shape[0]))
        return out, kda_result.final_state

    def _checkpoint_prefix_states(
        self,
        inputs: tuple[torch.Tensor, ...],
        recurrent_state: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor,
        *,
        gate_projection: KdaPrefillGateProjection | None,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float | None,
    ) -> torch.Tensor:
        """Return the FP32 state at each of this forward's in-forward checkpoints.

        Each is the final state of an exact-length scan over its row's tokens
        before the checkpoint, from the row's input state: what a forward
        ending at the checkpoint would leave in the live slot.

        Args:
            inputs: Packed ``(query, key, value, gate, beta)`` of the forward;
                ``gate`` is None when the forward's scan projects it.
            recurrent_state: The forward's per-row input states.
            cu_seqlens_cpu: Host int64 boundaries of the forward's rows.
            gate_projection: The forward's gate projection, or None. This
                scan projects the gate from the same low-rank rows, as a
                forward ending at the checkpoint would.
            A_log: FP32 gate parameter.
            dt_bias: FP32 gate bias.
            lower_bound: KDA decay clamp.

        Returns:
            One state per checkpoint, in checkpoint order.
        """
        checkpoints = self.forward_metadata.state_checkpoints
        starts = cu_seqlens_cpu[checkpoints.rows]
        spans = list(zip(starts.tolist(), (starts + checkpoints.offsets).tolist()))
        prefix_cu_seqlens_cpu = torch.cat(
            (torch.zeros(1, dtype=torch.int64), checkpoints.offsets.cumsum(0))
        )
        # Keep the forward thread ahead of the GPU: pageable copies would sync.
        rows, prefix_cu_seqlens = (
            tensor.pin_memory().to(recurrent_state.device, non_blocking=True)
            for tensor in (checkpoints.rows, prefix_cu_seqlens_cpu)
        )
        query, key, value, gate, beta = inputs
        span_gate_projection = (
            None
            if gate_projection is None
            else KdaPrefillGateProjection(
                _pack_token_spans(gate_projection.f_a[None], spans)[0],
                gate_projection.f_b,
            )
        )
        result = kda_paged_prefill(
            *(_pack_token_spans(tensor, spans) for tensor in (query, key, value)),
            None if gate is None else _pack_token_spans(gate, spans),
            _pack_token_spans(beta, spans),
            A_log,
            dt_bias,
            initial_state=recurrent_state[rows],
            cu_seqlens=prefix_cu_seqlens,
            cu_seqlens_cpu=prefix_cu_seqlens_cpu,
            capacity=None,
            plan=None,
            plan_layer=0,
            lower_bound=lower_bound,
            solution=None if self.kda_backend == "auto" else self.kda_backend,
            recurrent_layout=self.kda_recurrent_layout,
            gate_projection=span_gate_projection,
        )
        return result.final_state

    @override
    def _prepare_prefill_scan_query_start_loc(
        self, query_start_loc: torch.Tensor
    ) -> torch.Tensor:
        """Prepare the reusable int64 boundaries of the prefill scan."""
        return query_start_loc.to(torch.int64)

    @override
    def _build_prefill_scan_plan(
        self, scan_query_start_loc: torch.Tensor
    ) -> KdaPrefillPlan | None:
        """Schedule every layer's prefill scan once per forward."""
        if not self._prefill_takes_plan:
            return None
        return build_kda_prefill_plan(
            scan_query_start_loc,
            heads=self._prefill_plan_heads,
            layers=len(self._prefill_plan_rows),
        )

    @override
    def _refresh_prefill_scan_plan(
        self, scan_query_start_loc: torch.Tensor, plan: KdaPrefillPlan | None
    ) -> None:
        if self._prefill_takes_plan:
            refresh_kda_prefill_plan(scan_query_start_loc, plan)
