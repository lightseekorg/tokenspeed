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

"""Recurrent-state attention backend: Qwen3.5 GDN, the KDA base (Kimi-K3,
GLM-5.3) and Qwen4-exp build on it."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnFlashInferReplay,
    GdnPrefillStatePages,
    GdnRetainedReplay,
    GdnStateCheckpoints,
    gdn_chunk_prefill,
    gdn_decode_mtp,
    gdn_decode_packed,
    gdn_decode_step,
    gdn_replay_commit,
    gdn_tree_verify_needs_node_states,
    validate_replay_commit_setup,
)
from tokenspeed_kernel.ops.attention.gdn.triton import (
    CAUSAL_CONV1D_BLOCK_M,
    CausalConv1dPrefillMetadata,
    build_causal_conv1d_prefill_metadata,
    clear_chunk_plan_cache,
    fused_qkv_split_gdn_prefill,
)
from tokenspeed_kernel.ops.attention.gdn.triton import (
    prepare_prefill_state_inputs as _prepare_cache_prefill_state_inputs,
)
from tokenspeed_kernel.ops.attention.gdn.triton import (
    set_total_chunks_hint,
    set_total_chunks_hint_uniform,
)
from tokenspeed_kernel.ops.attention.kda import (
    KdaOutputNorm,
    KdaPrefillConv,
    apply_kda_output_norm,
)
from tokenspeed_kernel.ops.attention.kda.triton import (
    commit_state_pages,
    verify_state_groups,
)
from tokenspeed_kernel.ops.conv import (
    PREFILL_QKV_CHANNEL_MULTIPLE,
    causal_conv1d_fn,
    causal_conv1d_packed_verify,
    causal_conv1d_qkv_fn,
    causal_conv1d_qkv_l2norm_supported,
    causal_conv1d_update,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    compact_window_rows,
    copy_state_rows,
    state_verify_commit_rows,
    store_state_rows,
)
from tokenspeed_kernel.ops.metadata.state_decode import (
    prepare_state_verify_commit,
    refresh_state_decode_metadata,
    update_slot_state_tables,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.workspace import persistent_workspace_region

from tokenspeed.runtime.engine.scheduler_utils import SlotBlockTable
from tokenspeed.runtime.execution.adaptive_verify_layout import packed_commit_lengths
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    scrub_padding_tail,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    GraphStateCommit,
    PrefillRequestLayout,
    reject_bounded_replay,
    reject_query_shard,
)
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.backends.state.checkpoint import (
    STATE_INPUT_SLOT,
    STATE_LIVE_SLOT,
    STATE_TABLE_SLOTS,
    InForwardStateCheckpoints,
    compute_group_state_block_indices,
    in_forward_state_checkpoints,
    scan_checkpoint_plan,
)
from tokenspeed.runtime.layers.attention.backends.state.utils import row_stride_i32
from tokenspeed.runtime.layers.attention.backends.support import TreeSupport
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    cache_debug_enabled,
)
from tokenspeed.runtime.layers.attention.linear.gdn import fused_gdn_gating
from tokenspeed.runtime.utils.host_sync import host_to_device
from tokenspeed.runtime.utils.tensor import upload_packed

logger = logging.getLogger(__name__)

# The replay tape holds one row pointer (PTR0..PTR7) and width (USER0..USER7) per group.
_TAPE_MAX_STATE_GROUPS = 8

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.gdn import GdnPendingReplay
    from tokenspeed_kernel.ops.metadata import PrepTape

    from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
        TreeVerifyInputs,
    )
    from tokenspeed.runtime.layers.attention.configs.base import (
        AttnConfig,
        SoftmaxAttnConfig,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.paged_attention import PagedAttention


def _packed_qkv_views(
    mixed_qkv: torch.Tensor,
    *,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_q: int,
    head_k: int,
    head_v: int,
    num_householder: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose packed Q/K/V rows without changing storage or materializing copies."""
    seq_len = mixed_qkv.shape[0]
    widths = (
        num_q_heads * head_q,
        num_k_heads * num_householder * head_k,
        num_v_heads * num_householder * head_v,
    )
    query, key, value = mixed_qkv.split(widths, dim=-1)
    if num_householder == 1:
        return (
            query.view(1, seq_len, num_q_heads, head_q),
            key.view(1, seq_len, num_k_heads, head_k),
            value.view(1, seq_len, num_v_heads, head_v),
        )
    return (
        query.view(1, seq_len, num_q_heads, head_q),
        key.view(1, seq_len, num_k_heads, num_householder, head_k),
        value.view(1, seq_len, num_v_heads, num_householder, head_v),
    )


def _reject_skip_term(D: torch.Tensor | None) -> None:
    """GDN and KDA recurrences have no ``D * x`` skip term; refuse one."""
    if D is not None:
        raise ValueError("the GDN/KDA recurrence has no D skip term")


def _build_cu_extend_seq_lens_cpu(
    extend_seq_lens_cpu: torch.Tensor, expected_len: int
) -> torch.Tensor:
    """Host prefix sum of the scheduler's extend lengths, as an int64 tensor.

    The contents must equal ``query_start_loc`` — a wrong copy silently
    corrupts the kernels' host chunk plans. Both are built together here in
    ``init_forward_metadata`` (mirroring MHA's ``cu_extend_seq_lens_cpu``),
    so a length misalignment can only mean a caller broke that contract:
    fail loudly instead of silently degrading to a stream-synchronizing
    boundary re-read inside the kernel.

    Args:
        extend_seq_lens_cpu: CPU per-sequence extend lengths.
        expected_len: ``query_start_loc.numel()`` of the batch.

    Returns:
        Host int64 tensor ``[0, lens[0], lens[0]+lens[1], ...]`` with
        ``expected_len`` entries.

    Raises:
        RuntimeError: the lengths disagree with ``query_start_loc`` on the
            sequence count.
    """
    if extend_seq_lens_cpu is None:
        raise RuntimeError("host extend lengths are required for prefill")
    if extend_seq_lens_cpu.numel() + 1 != expected_len:
        raise RuntimeError(
            "host extend lengths disagree with query_start_loc on the "
            f"sequence count: {extend_seq_lens_cpu.numel() + 1} boundaries "
            f"vs {expected_len} entries"
        )
    bounds = torch.zeros(expected_len, dtype=torch.int64)
    torch.cumsum(extend_seq_lens_cpu.to(torch.int64), dim=0, out=bounds[1:])
    return bounds


@dataclass
class MambaForwardMetadata:
    query_start_loc: torch.Tensor | None
    # Boundary tensor used by the recurrent prefill scan. It aliases the
    # int32 convolution boundary for GDN and is a once-per-forward int64 copy
    # for KDA backends whose native wrapper and launch-plan memo use int64.
    scan_query_start_loc: torch.Tensor | None
    mamba_output_indices: torch.Tensor | None = None
    extend_seq_lens_cpu: torch.Tensor | None = None
    # Host int64 prefix sum of extend_seq_lens_cpu, equal to
    # query_start_loc's contents; built once per extend batch (mirroring
    # MHA's field of the same name) and reused by every layer's prefill scan
    # so no kernel re-reads the device boundaries (a stream-synchronizing
    # D2H per layer per chunk). Fresh per batch — never mutated in place.
    cu_extend_seq_lens_cpu: torch.Tensor | None = None
    # Device int64 mirror for scan ABIs; keep the int32 query/conv indices.
    # Owned by this extend/mixed forward, not cast again by every KDA layer.
    query_start_loc_int64: torch.Tensor | None = None
    # One read-only convolution schedule per forward, reused across layers.
    # Never refill a previous forward's storage while its kernels are in flight.
    conv_prefill_metadata: CausalConv1dPrefillMetadata | None = None
    # Per-state-group metadata is gathered once per group and batch;
    # layers select their entry via ``pool.state_group_by_layer[layer_id]``.
    state_in_blocks_by_group: dict[str, torch.Tensor] | None = None
    state_out_blocks_by_group: dict[str, torch.Tensor] | None = None
    # The in-forward State checkpoints this extend forward writes, and the
    # chunked scan's plan for them (its interval, buffer and the buffer row of
    # each checkpoint); None when the forward writes none. A MIXED forward
    # that runs its decode rows apart writes them through its extend rows'
    # metadata alone (_prepare_mixed_verify_metadata). Capacity metadata may
    # instead keep fixed slots here (``CapacityPrefillMetadata``).
    state_checkpoints: InForwardStateCheckpoints | None = None
    scan_state_checkpoints: GdnStateCheckpoints | None = None
    scan_checkpoint_rows: torch.Tensor | None = None
    # Request slots for families with off-page replay records.
    req_pool_indices: torch.Tensor | None = None
    # Launch schedules every layer's prefill scan reads, built once per forward
    # from scan_query_start_loc (``_build_prefill_scan_plan``); None for scans
    # that plan inside each launch.
    prefill_scan_plan: Any = None
    packed_verify: bool = False

    # The convolution schedule and scan plan above are still to build, on the
    # eager forward's first read (``_eager_prefill_metadata``).
    plans_on_first_read: bool = False

    @property
    def prefill_token_extent(self) -> int | None:
        """Live packed extent; capacity metadata may override storage geometry."""
        if self.extend_seq_lens_cpu is None:
            return None
        return int(sum(int(x) for x in self.extend_seq_lens_cpu))

    def scrub_padding(self, *tensors: torch.Tensor | None) -> None:
        """Zero the padded tail rows of token-shaped inputs in place."""
        scrub_padding_tail(self.prefill_token_extent, *tensors)


def _prefill_conv_writes_qkv(key_split_dim: int, value_split_dim: int) -> bool:
    """Whether the prefill convolution writes q, k and v rows itself.

    The direct write skips the q/k/v split pass and leaves the same values.
    Hopper keeps the split, which zeroes the rows past the live tokens.
    Backends whose scan reads strided q/k/v views keep those views.
    """
    return (
        not current_platform().is_hopper
        and key_split_dim % PREFILL_QKV_CHANNEL_MULTIPLE == 0
        and value_split_dim % PREFILL_QKV_CHANNEL_MULTIPLE == 0
    )


@dataclass
class _MixedStateMetadata:
    num_extends: int
    prefill_tokens: int
    prefill: MambaForwardMetadata
    decode: MambaForwardMetadata


@dataclass
class _GDNReplayWorkspace:
    payload: torch.Tensor
    parameters: torch.Tensor
    layer_ids: tuple[int, ...]
    initialized_layers: set[int]
    geometry: tuple[int, int, int, int]
    state_dtype: torch.dtype
    num_householder: int
    decay_lower_bound: float | None

    def __post_init__(self) -> None:
        validate_replay_commit_setup(
            self.payload,
            self.parameters,
            geometry=self.geometry,
            state_dtype=self.state_dtype,
            num_householder=self.num_householder,
            decay_lower_bound=self.decay_lower_bound,
        )


@dataclass(frozen=True)
class VerifyKernelTraits:
    """How a target-verify round's recurrent kernel at a given width reads
    and writes its operands.

    Attributes:
        reads_committed_recurrent_state: The kernel reads the committed
            recurrent state in place, so only the conv window is seeded.
        packed_qkv_views: The kernel reads q/k/v as strided projection views.
        fuses_output_norm: The kernel applies the layer's gated output norm.
    """

    reads_committed_recurrent_state: bool
    packed_qkv_views: bool
    fuses_output_norm: bool


_StateLayerGeometry = tuple[
    tuple[int, tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype], ...
]


class _MambaGraphStateCommit:
    """In-graph verify state commit bound to one captured decode bucket."""

    def __init__(
        self,
        backend: MambaAttnBackend,
        *,
        bs: int,
        draft_token_num: int,
        generation: int,
    ) -> None:
        self._backend = backend
        self._bs = bs
        self._draft_token_num = draft_token_num
        self._generation = generation

    def prepare_replay(self) -> None:
        if self._backend._graph_state_generation != self._generation:
            raise RuntimeError(
                "GraphStateCommit binding is stale after backend rebind or reset"
            )
        self._backend._verify_commit_ctx = None

    @contextmanager
    def during_draft(self, accepted_lengths: torch.Tensor):
        if self._backend._graph_state_generation != self._generation:
            raise RuntimeError(
                "GraphStateCommit binding is stale after backend rebind or reset"
            )
        self._backend._commit_verified_state_in_graph(
            accepted_lengths,
            bs=self._bs,
            draft_token_num=self._draft_token_num,
        )
        yield


class MambaAttnBackend(AttentionBackend):
    """Attention backend for Mamba/GDN linear attention layers."""

    # This backend consumes state tables (two slots per request, see
    # ``state.checkpoint``); history groups belong to the
    # full-attention sub-backend. The hybrid wrapper unions the sub-backends'
    # declarations, so a Kimi-K3 contract (history + state) is covered once
    # both consumers exist.
    cache_consumer_attn_kinds = frozenset({"state"})
    # Persistent slot-indexed state block tables are rebuilt incrementally from
    # scheduler block tables on every decode step (and invalidated on import).
    token_derived_slot_state = ("_slot_state_tables",)
    _verify_reads_committed_recurrent_state: bool = False
    _prefill_needs_request_slots: bool = False
    _verify_packed_qkv_views: bool = False
    _decode_packed_qkv_views: bool = False
    # Whether the family's chunked tree verify scan fills the ReplaySSM payload.
    _verify_scan_writes_replay: bool = False
    # Whether the family's prefill scan stores in-forward State checkpoints
    # (SchedulerConfig::state_checkpoint_in_forward).
    _stores_in_forward_state_checkpoints: bool = False
    # Whether a chain verify's conv update writes dense q/k/v rows and the
    # ReplaySSM payload (GDN's q | k | v channels and scalar a/b gates).
    _verify_conv_writes_rows: bool = False
    _graph_state_generation: int = 0

    def __init__(self, config: AttnConfig, spec: SoftmaxAttnConfig):
        super().__init__(config, spec)
        self.pad_slot_id = -1
        self.forward_metadata: MambaForwardMetadata | None = None
        self._mixed_forward_metadata: _MixedStateMetadata | None = None
        self._reset_graph_state()
        self.speculative_num_draft_tokens = self.spec_num_tokens
        self.state_paging_active = False
        self._state_group_ids: tuple[str, ...] = ()
        self._state_layer_geometry: _StateLayerGeometry = ()
        self._prefill_uses_state_pages = False
        linear_attn = config.component(LinearAttnConfig)
        self._num_householder: int = (
            1 if linear_attn is None else linear_attn.num_householder
        )
        self._decay_lower_bound: float | None = (
            None if linear_attn is None else linear_attn.decay_lower_bound
        )
        self.replay_ssm = linear_attn is not None and bool(linear_attn.replay_ssm)
        self._gdn_replay: _GDNReplayWorkspace | None = None
        # ReplaySSM tree verify: node states shared by all layers; payload addresses for the commit.
        self.draft_tree = linear_attn is not None and bool(linear_attn.draft_tree)
        self._tree_node_state_workspace = (
            linear_attn is not None and linear_attn.tree_node_state_workspace
        )
        self._tree_node_states: torch.Tensor | None = None
        self._replay_payload_addresses: torch.Tensor | None = None
        self._replay_payload_rows: torch.Tensor | None = None
        # Draft-tree verify (bind_tree_verify): per-node parents.
        self.tree_verify: TreeVerifyInputs | None = None
        self._verify_scratch = None
        # Whether the verify kernel applies the layer's gated output norm
        # itself (resolved when a pool binds; see GdnAttnBackend).
        self._verify_fuses_output_norm = False
        self._verify_commit_ctx = None
        self._verify_commit_packed: bool = False
        self._verify_copy_tables: dict[str, torch.Tensor | int | None] | None = None
        self._request_stopped: torch.Tensor | None = None
        self._slot_state_tables: torch.Tensor | None = None
        self._slot_state_table_views: tuple[torch.Tensor, ...] = ()
        self._slot_state_table_objs: tuple[SlotBlockTable, ...] = ()
        self._all_slot_tables_result: Mapping[str, SlotBlockTable] = MappingProxyType(
            {}
        )
        self._slot_table_fast_cache: tuple[Any, ...] | None = None
        self._slot_state_host: np.ndarray | None = None
        self._slot_state_adm: np.ndarray | None = None
        self._verify_commit_rows: torch.Tensor | None = None
        self._verify_commit_write_buf: torch.Tensor | None = None
        self._verify_commit_steps_buf: torch.Tensor | None = None
        self._verify_commit_read_buf: torch.Tensor | None = None
        self._verify_commit_max_bs: int = 0
        self._graph_state_generation: int = 0
        self._in_graph_verify_captured: bool = False

    @property
    def kv_pool(self) -> CachePool | None:
        return self.cache_pool

    @property
    def stores_in_forward_state_checkpoints(self) -> bool:
        return self._stores_in_forward_state_checkpoints

    def _reset_graph_state(self) -> None:
        """Index buffers init_cuda_graph_state rebuilds; a rebind keeps them."""
        self.query_start_loc_list: list[torch.Tensor] = []
        self.cached_cuda_graph_decode_query_start_loc: torch.Tensor | None = None
        self.cached_cuda_graph_verify_query_start_loc: torch.Tensor | None = None
        # CUDA-graph buffers: one persistent (state_in/state_out) [bs] buffer
        # pair per state group for every bs up to max_decode_bs (the runner
        # sizes them, never the capture ladder). Values are keyed by group ID
        # and indexed by ``bs - 1``.
        self.state_in_by_group: dict[str, list[torch.Tensor]] = {}
        self.state_out_by_group: dict[str, list[torch.Tensor]] = {}
        # The same buffers as INT32 [state groups, bs] views, indexed by
        # ``bs - 1``: row i is group ``_state_group_ids[i]``'s buffer, so one
        # kernel can read every group's pages. All buckets alias one shared
        # [2, state groups, max_pitch] allocation so post-graph commits read
        # the refreshed rows regardless of which padded bucket replayed.
        self._state_io_tables: torch.Tensor | None = None
        self.state_in_tables: list[torch.Tensor] = []
        self.state_out_tables: list[torch.Tensor] = []
        self._verify_seed_dst_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self._verify_grid_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._verify_base_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._qsl_dirty: list[bool] = []
        self._qsl_last_mode: list[tuple[ForwardMode, bool] | None] = []
        # Tapes bake in the index buffers' addresses, so they die with them.
        self._replay_state_tapes: dict[int, PrepTape] = {}
        self._in_graph_verify_captured = False

    def set_kv_pool(self, kv_pool: CachePool) -> None:
        """Bind a unified pool that publishes state groups and component views."""
        self.set_cache_pool(kv_pool)

    def _state_geometry(
        self, kv_pool: CachePool
    ) -> tuple[tuple[str, ...], _StateLayerGeometry]:
        """State group ids and per-layer state geometry, or raise."""
        contract = kv_pool.arena.runtime_contract
        if contract is None:
            raise RuntimeError(
                "MambaAttnBackend requires a KV pool with a runtime cache contract"
            )
        if getattr(kv_pool, "state_group_by_layer", None) is None or not callable(
            getattr(kv_pool, "get_component", None)
        ):
            raise RuntimeError(
                "MambaAttnBackend requires state_group_by_layer and get_component()"
            )
        claimed_groups = set(kv_pool.state_group_by_layer.values())
        state_specs = tuple(
            spec
            for spec in contract.group_specs
            if spec.group_id in claimed_groups and spec.attn_kind == "state"
        )
        state_group_ids = tuple(spec.group_id for spec in state_specs)
        if not state_group_ids or set(state_group_ids) != claimed_groups:
            raise RuntimeError(
                "MambaAttnBackend requires a state group for every recurrent layer"
            )
        layer_geometry = tuple(
            (
                layer,
                tuple(conv.shape[1:]),
                conv.dtype,
                tuple(recurrent.shape[1:]),
                recurrent.dtype,
            )
            for layer in sorted(kv_pool.state_group_by_layer)
            for conv, recurrent in (
                (
                    kv_pool.get_component(layer, "conv_state"),
                    kv_pool.get_component(layer, "recurrent_state"),
                ),
            )
        )
        geometry = (tuple(sorted(state_group_ids)), layer_geometry)
        if self.kv_pool is not None and geometry != (
            tuple(sorted(self._state_group_ids)),
            self._state_layer_geometry,
        ):
            raise RuntimeError(
                "MambaAttnBackend cannot rebind a pool of a different state geometry"
            )
        return geometry

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        self._state_geometry(cache_pool)

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        """Latch the state geometry; init and preallocate rebuild the rest."""
        state_group_ids, layer_geometry = self._state_geometry(cache_pool)
        super()._publish_cache_pool(cache_pool)
        self._state_group_ids = state_group_ids
        self.state_paging_active = True
        self._state_layer_geometry = layer_geometry
        # init_cuda_graph_state and preallocate_verify_workspace rebuild these for the new pool.
        self._verify_scratch = None
        self._verify_copy_tables = None
        self._verify_commit_ctx = None
        self._verify_commit_packed = False
        self._mixed_forward_metadata = None
        self._gdn_replay = None
        self._tree_node_states = None
        self._replay_payload_addresses = None
        self._replay_payload_rows = None
        self._replay_state_tapes = {}
        self.forward_metadata = None
        self._slot_state_tables = None
        self._slot_state_table_views = ()
        self._slot_state_table_objs = ()
        self._all_slot_tables_result = MappingProxyType({})
        self._slot_table_fast_cache = None
        self._slot_state_host = None
        self._slot_state_adm = None
        self._verify_commit_rows = None
        self._verify_commit_write_buf = None
        self._verify_commit_steps_buf = None
        self._verify_commit_read_buf = None
        self._verify_commit_max_bs = 0
        self._graph_state_generation += 1
        self._in_graph_verify_captured = False

    def bind_request_stop_flags(self, stopped: torch.Tensor) -> None:
        """Bind per-request stop flags used to mask stopped rows on decode."""
        if stopped.ndim != 1 or stopped.dtype != torch.bool:
            raise ValueError("request stop flags must be a bool vector")
        self._request_stopped = stopped

    def init_incremental_slot_tables(self, num_slots: int) -> None:
        """Allocate persistent ``[G, num_slots, 2]`` slot-indexed state tables."""
        device_type = torch.device(self.device).type
        if (
            device_type not in ("cuda", "cpu")
            or num_slots <= 0
            or not self.state_paging_active
            or not self._state_group_ids
        ):
            return
        num_groups = len(self._state_group_ids)
        shape = (num_groups, int(num_slots), STATE_TABLE_SLOTS)
        if (
            self._slot_state_tables is not None
            and tuple(self._slot_state_tables.shape) == shape
        ):
            return
        with self._verify_workspace_region():
            self._slot_state_tables = torch.full(
                shape,
                self.pad_slot_id,
                dtype=torch.int32,
                device=self.device,
            )
        self._slot_state_table_views = tuple(
            self._slot_state_tables[g] for g in range(num_groups)
        )
        self._slot_state_table_objs = tuple(
            SlotBlockTable(
                slot_table=self._slot_state_table_views[g],
                row_slots=None,
                row_pages=None,
                columns=STATE_TABLE_SLOTS,
            )
            for g in range(num_groups)
        )
        self._all_slot_tables_result = MappingProxyType(
            {
                gid: self._slot_state_table_objs[g]
                for g, gid in enumerate(self._state_group_ids)
            }
        )
        self._slot_table_fast_cache = None
        self._slot_state_host = np.full(shape, self.pad_slot_id, dtype=np.int32)
        self._slot_state_adm = np.full((num_groups, int(num_slots)), -1, dtype=np.int64)

    def reset_incremental_slot_tables(self) -> None:
        """Invalidate the host mirror so subsequent decodes re-upload live slots."""
        self._slot_table_fast_cache = None
        if self._slot_state_adm is not None:
            self._slot_state_adm.fill(-1)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        """Restore slot state and invalidate cached slot-state mirrors."""
        super().import_slot_state(slot, src, stream, admission_id=admission_id)
        self._slot_table_fast_cache = None
        if (
            self._slot_state_adm is not None
            and 0 <= slot < self._slot_state_adm.shape[1]
        ):
            self._slot_state_adm[:, slot] = -1

    def prepare_incremental_decode_tables(
        self, forward_op, admission_ids
    ) -> Mapping[str, SlotBlockTable]:
        """Incrementally upload changed state block-table entries into slots.

        Unchanged steady-state decode steps issue zero pinned allocations, zero
        H2D copies, and zero scatter kernels. Changed, newly admitted, rotated,
        or restored slots upload in one small pinned H2D copy and apply in one
        ``update_slot_state_tables`` launch.
        """
        if (
            self._slot_state_tables is None
            or admission_ids is None
            or not self.state_paging_active
            or cache_debug_enabled()
        ):
            return {}
        device = torch.device(self.device)
        if device.type not in ("cuda", "cpu"):
            return {}
        slots_raw = forward_op.request_pool_indices
        bs = len(slots_raw)
        if bs == 0 or len(admission_ids) != bs:
            return {}
        slots_tuple = (
            tuple(slots_raw)
            if type(slots_raw) is list
            else tuple(int(s) for s in slots_raw)
        )
        adms_tuple = (
            tuple(admission_ids)
            if type(admission_ids) in (list, tuple)
            else tuple(int(a) for a in admission_ids)
        )

        windows_raw = forward_op.block_table_windows()
        spans_raw = forward_op.block_table_spans()

        # Zero-delta steady-state fast path via contiguous buffer memcmp.
        fast_cache = self._slot_table_fast_cache
        if (
            fast_cache is not None
            and slots_tuple == fast_cache[0]
            and adms_tuple == fast_cache[1]
        ):
            all_unchanged = True
            for gid, (
                prev_cols,
                prev_arr_shape,
                prev_spans_shape,
                prev_spans_mv,
                prev_arr_mv,
            ) in zip(self._state_group_ids, fast_cache[2], strict=True):
                win_entry = windows_raw.get(gid)
                spans = spans_raw.get(gid)
                if win_entry is None or spans is None:
                    all_unchanged = False
                    break
                arr, columns = win_entry
                if (
                    columns != prev_cols
                    or not isinstance(arr, np.ndarray)
                    or not isinstance(spans, np.ndarray)
                    or arr.dtype != np.int32
                    or spans.dtype != np.int32
                    or arr.shape != prev_arr_shape
                    or spans.shape != prev_spans_shape
                    or not arr.flags.c_contiguous
                    or not spans.flags.c_contiguous
                    or memoryview(spans).cast("B") != prev_spans_mv
                    or memoryview(arr).cast("B") != prev_arr_mv
                ):
                    all_unchanged = False
                    break
            if all_unchanged:
                return self._all_slot_tables_result

        num_slots = int(self._slot_state_tables.shape[1])
        if bs == 1:
            if slots_tuple[0] < 0 or slots_tuple[0] >= num_slots:
                return {}
        else:
            if min(slots_tuple) < 0 or max(slots_tuple) >= num_slots:
                return {}
            if len(set(slots_tuple)) != bs:
                return {}

        windows_map = (
            windows_raw
            if all(isinstance(k, str) for k in windows_raw)
            else {str(k): v for k, v in windows_raw.items()}
        )
        spans_map = (
            spans_raw
            if all(isinstance(k, str) for k in spans_raw)
            else {str(k): v for k, v in spans_raw.items()}
        )

        updates: list[tuple[int, int, int, int]] = []
        result: dict[str, SlotBlockTable] = {}
        next_sigs: list[tuple[Any, ...]] = []
        can_cache = True

        for g, gid in enumerate(self._state_group_ids):
            win_entry = windows_map.get(gid)
            spans = spans_map.get(gid)
            if win_entry is None or spans is None:
                can_cache = False
                continue
            arr, columns = win_entry
            if (
                not isinstance(arr, np.ndarray)
                or arr.dtype != np.int32
                or arr.ndim != 2
                or arr.shape[0] != bs
                or type(columns) is not int
                or columns < STATE_TABLE_SLOTS
                or arr.shape[1] > columns
                or not isinstance(spans, np.ndarray)
                or spans.dtype != np.int32
                or spans.shape != (bs, 2)
            ):
                can_cache = False
                continue
            width = int(arr.shape[1])
            spans_list = spans.tolist()
            if any(
                cur_lo < 0
                or cur_lo > cur_hi
                or cur_hi > columns
                or (cur_hi - cur_lo) > width
                for cur_lo, cur_hi in spans_list
            ):
                can_cache = False
                continue

            host_mirror = self._slot_state_host[g]
            adm_arr = self._slot_state_adm[g]

            for row, (cur_lo, cur_hi) in enumerate(spans_list):
                slot = slots_tuple[row]
                adm = adms_tuple[row]
                first = max(cur_hi - width, 0)
                if cur_lo == 0 and cur_hi >= STATE_TABLE_SLOTS and first == 0:
                    s0 = int(arr[row, STATE_INPUT_SLOT])
                    s1 = int(arr[row, STATE_LIVE_SLOT])
                else:
                    s0 = (
                        0
                        if STATE_INPUT_SLOT < cur_lo
                        else (
                            -1
                            if STATE_INPUT_SLOT >= cur_hi
                            else int(arr[row, STATE_INPUT_SLOT - first])
                        )
                    )
                    s1 = (
                        0
                        if STATE_LIVE_SLOT < cur_lo
                        else (
                            -1
                            if STATE_LIVE_SLOT >= cur_hi
                            else int(arr[row, STATE_LIVE_SLOT - first])
                        )
                    )
                if (
                    int(adm_arr[slot]) != adm
                    or int(host_mirror[slot, STATE_INPUT_SLOT]) != s0
                    or int(host_mirror[slot, STATE_LIVE_SLOT]) != s1
                ):
                    updates.append((g, slot, s0, s1))
                    host_mirror[slot, STATE_INPUT_SLOT] = s0
                    host_mirror[slot, STATE_LIVE_SLOT] = s1
                    adm_arr[slot] = adm

            result[gid] = self._slot_state_table_objs[g]
            if can_cache and arr.flags.c_contiguous and spans.flags.c_contiguous:
                next_sigs.append(
                    (
                        columns,
                        arr.shape,
                        spans.shape,
                        memoryview(spans.tobytes()),
                        memoryview(arr.tobytes()),
                    )
                )
            else:
                can_cache = False

        if updates:
            is_cuda = device.type == "cuda"
            staged = torch.empty(
                (len(updates), 4), dtype=torch.int32, pin_memory=is_cuda
            )
            staged.numpy()[:] = updates
            uploaded = (
                staged.to(self.device, non_blocking=is_cuda) if is_cuda else staged
            )
            update_slot_state_tables(self._slot_state_tables, uploaded)

        if can_cache and len(next_sigs) == len(self._state_group_ids):
            self._slot_table_fast_cache = (slots_tuple, adms_tuple, tuple(next_sigs))
            return self._all_slot_tables_result
        self._slot_table_fast_cache = None
        return result

    def supports_in_graph_decode_refresh(self) -> bool:
        """Whether pure decode state metadata refresh can execute inside the graph."""
        return (
            self.state_paging_active
            and not self.is_draft
            and torch.device(self.device).type == "cuda"
            and self._slot_state_tables is not None
            and bool(self._state_group_ids)
            and bool(self.state_in_tables)
            and not cache_debug_enabled()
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
        """Refresh state_in/state_out tables and query_start_loc in one in-graph launch."""
        del seq_lens
        if not self.supports_in_graph_decode_refresh():
            raise RuntimeError(
                f"{type(self).__name__} does not support in-graph decode refresh"
            )
        if not 1 <= padded_bs <= len(self.state_in_tables):
            raise ValueError(
                f"padded_bs={padded_bs} outside initialized range [1, {len(self.state_in_tables)}]"
            )
        stop_flags = stopped if stopped is not None else self._request_stopped
        tokens_per_req = (
            int(self.speculative_num_draft_tokens) if self.spec_num_tokens > 1 else 1
        )
        qsl = self.query_start_loc_list[padded_bs - 1]
        refresh_state_decode_metadata(
            self._slot_state_tables,
            req_pool_indices,
            self.state_in_tables[padded_bs - 1],
            self.state_out_tables[padded_bs - 1],
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            stopped=stop_flags,
            query_start_loc=qsl,
            tokens_per_req=tokens_per_req,
            pad_slot_id=self.pad_slot_id,
        )
        self._qsl_dirty[padded_bs - 1] = True
        self._qsl_last_mode[padded_bs - 1] = (
            ForwardMode.DECODE,
            self.spec_num_tokens > 1,
        )
        state_in_blocks_by_group = {
            gid: self.state_in_by_group[gid][padded_bs - 1]
            for gid in self._state_group_ids
        }
        state_out_blocks_by_group = {
            gid: self.state_out_by_group[gid][padded_bs - 1]
            for gid in self._state_group_ids
        }
        mamba_output_indices = None
        if self.deferred_state_commit:
            draft_token_num = int(self.speculative_num_draft_tokens)
            self._ensure_verify_scratch(padded_bs, draft_token_num)
            mamba_output_indices = self._verify_scratch_grid(padded_bs, draft_token_num)
            self._verify_commit_ctx = (
                None,
                draft_token_num,
                state_in_blocks_by_group,
            )
            self._verify_commit_packed = False
            self._in_graph_verify_captured = True
        self._prefill_request_layout = None
        self._mixed_forward_metadata = None
        self.forward_metadata = MambaForwardMetadata(
            query_start_loc=qsl,
            scan_query_start_loc=qsl,
            mamba_output_indices=mamba_output_indices,
            packed_verify=False,
            state_in_blocks_by_group=state_in_blocks_by_group,
            state_out_blocks_by_group=state_out_blocks_by_group,
        )

    @staticmethod
    def _decode_state_tokens_before(bs: int, seq_lens: torch.Tensor) -> torch.Tensor:
        """Per-request token count before a q_len-1 decode: ``seq_lens``
        counts the tokens computed AFTER this forward."""
        return seq_lens[:bs] - 1

    def _extend_state_tokens_before(
        self,
        bs: int,
        seq_lens: torch.Tensor,
        num_extends: int,
        extend_prefix_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Per-request token count before an extend / MIXED forward: the
        leading extend rows start at their cached prefix, the trailing decode
        rows ``spec_num_tokens`` before ``seq_lens``. Computed once per batch
        and shared by every state group."""
        after = seq_lens[:bs]
        extend_before = extend_prefix_lens[:num_extends].to(
            device=after.device, dtype=after.dtype
        )
        return torch.cat((extend_before, after[num_extends:] - self.spec_num_tokens))

    def _state_layer_ids(self) -> list[int]:
        """Recurrent layer ids backed by the unified cache pool."""
        return sorted(self.kv_pool.state_group_by_layer)

    def _state_groups(self) -> tuple[str, ...]:
        return self._state_group_ids

    def _state_rows(
        self, block_tables: Mapping[str, torch.Tensor], group_id: str
    ) -> torch.Tensor:
        """This forward's raw block table for one state group.

        State paging reads the delivered per-group dict directly (the same
        complete mapping every node receives); a missing declared group is a
        delivery bug, not a fallback point.
        """
        rows = block_tables.get(group_id)
        if rows is None:
            raise RuntimeError(
                f"state paging: block_tables is missing state group "
                f"{group_id!r} (delivered: {sorted(map(str, block_tables))})"
            )
        return rows

    def _state_group_for(self, layer_id: int) -> str:
        try:
            return self.kv_pool.state_group_by_layer[layer_id]
        except KeyError as exc:
            raise RuntimeError(f"layer {layer_id} has no state cache group") from exc

    def _state_components(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.kv_pool.get_component(layer_id, "conv_state"),
            self.kv_pool.get_component(layer_id, "recurrent_state"),
        )

    @property
    def deferred_state_commit(self) -> bool:
        """Whether target decode publishes state after acceptance."""
        return not self.is_draft and self.spec_num_tokens > 1

    def warmup_decode_kernels(self) -> None:
        """Compile state decode/verify metadata kernels before serving."""
        super().warmup_decode_kernels()
        if not self.state_paging_active:
            return
        groups = self._state_groups()
        if torch.device(self.device).type == "cuda":
            scratch_slot_tables = torch.full(
                (1, 2, STATE_TABLE_SLOTS),
                self.pad_slot_id,
                dtype=torch.int32,
                device=self.device,
            )
            scratch_updates = torch.tensor(
                [[0, 1, 0, 1]], dtype=torch.int32, device=self.device
            )
            update_slot_state_tables(scratch_slot_tables, scratch_updates)
            scratch_req_i64 = torch.tensor([1], dtype=torch.int64, device=self.device)
            scratch_actual_dev = torch.tensor(
                [1], dtype=torch.int32, device=self.device
            )
            scratch_stopped = torch.zeros((2,), dtype=torch.bool, device=self.device)
            scratch_sin = torch.empty((1, 1), dtype=torch.int32, device=self.device)
            scratch_sout = torch.empty((1, 1), dtype=torch.int32, device=self.device)
            scratch_qsl = torch.empty((2,), dtype=torch.int32, device=self.device)
            for stop_arg in (scratch_stopped, None):
                refresh_state_decode_metadata(
                    scratch_slot_tables,
                    scratch_req_i64,
                    scratch_sin,
                    scratch_sout,
                    padded_bs=1,
                    actual_bs_dev=scratch_actual_dev,
                    stopped=stop_arg,
                    query_start_loc=scratch_qsl,
                    tokens_per_req=1,
                    pad_slot_id=self.pad_slot_id,
                )
                refresh_state_decode_metadata(
                    scratch_slot_tables,
                    scratch_req_i64,
                    scratch_sin,
                    scratch_sout,
                    padded_bs=1,
                    actual_bs=1,
                    stopped=stop_arg,
                    query_start_loc=scratch_qsl,
                    tokens_per_req=1,
                    pad_slot_id=self.pad_slot_id,
                )
                refresh_state_decode_metadata(
                    scratch_slot_tables,
                    scratch_req_i64,
                    scratch_sin,
                    scratch_sout,
                    padded_bs=1,
                    actual_bs=1,
                    stopped=stop_arg,
                    query_start_loc=None,
                    tokens_per_req=1,
                    pad_slot_id=self.pad_slot_id,
                )
            if self.deferred_state_commit:
                scratch_write = torch.empty(
                    (1, 1), dtype=torch.int32, device=self.device
                )
                scratch_steps = torch.empty((1,), dtype=torch.int32, device=self.device)
                scratch_gsel = torch.zeros((1,), dtype=torch.int64, device=self.device)
                scratch_reads = torch.empty(
                    (1, 1), dtype=torch.int32, device=self.device
                )
                for acc_dtype in (torch.int32, torch.int64):
                    scratch_acc = torch.ones((1,), dtype=acc_dtype, device=self.device)
                    prepare_state_verify_commit(
                        scratch_acc,
                        scratch_sout,
                        scratch_write,
                        scratch_steps,
                        verify_width=1,
                        mask_zero_counts=False,
                        state_in_table=scratch_sin if self.replay_ssm else None,
                        group_indices=scratch_gsel if self.replay_ssm else None,
                        read_indices_out=scratch_reads if self.replay_ssm else None,
                    )
        if not self.deferred_state_commit:
            return
        table = torch.zeros((1, 2), dtype=torch.int32, device=self.device)
        self._verify_state_blocks(
            1,
            1,
            {group_id: table for group_id in groups},
            pages_out={
                group_id: self.state_in_by_group[group_id][0] for group_id in groups
            },
            live_pages_out={
                group_id: self.state_out_by_group[group_id][0] for group_id in groups
            },
        )

    def _verify_state_blocks(
        self,
        bs: int,
        padded_bs: int,
        block_tables: Mapping[str, torch.Tensor],
        *,
        pages_out: Mapping[str, torch.Tensor],
        live_pages_out: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Target-verify state paging: per-group committed-state pages.

        Verify reads the committed state from the input slot (slot 0 when it
        holds a block, else the live slot 1); speculative outputs stay out of
        the state slab, and the accepted state is committed back to slot 1 by
        ``commit_state_after_acceptance``. Writes each group's in pages into
        ``pages_out[group][:bs]`` and ``pad_slot_id`` into rows
        ``[bs, padded_bs)``, in one launch for up to four groups on CUDA, and
        returns the per-group tables (kept for the commit's page resolve).
        """
        groups = self._state_groups()
        tables = {
            group_id: self._state_rows(block_tables, group_id) for group_id in groups
        }
        verify_state_groups(
            [tables[group_id] for group_id in groups],
            batch_size=bs,
            padded_batch_size=padded_bs,
            pages_out=[pages_out[group_id] for group_id in groups],
            live_pages_out=(
                None
                if live_pages_out is None
                else [live_pages_out[group_id] for group_id in groups]
            ),
            pad_page=self.pad_slot_id,
        )
        return tables

    def _ensure_verify_scratch(self, bs: int, draft_token_num: int) -> None:
        """Lazily allocate graph-stable verify scratch and replay inputs."""
        max_bs = max(len(self.query_start_loc_list), bs)
        rows_needed = max_bs * (draft_token_num + 1)
        scratch = self._verify_scratch
        if scratch is not None and next(iter(scratch.values()))[0].shape[0] >= (
            rows_needed
        ):
            return
        scratch = {}
        self._verify_copy_tables = None
        layer_ids = tuple(self._state_layer_ids())
        for layer_id in layer_ids:
            conv, ssm = self._state_components(layer_id)
            scratch[layer_id] = (
                torch.zeros(
                    (rows_needed, *conv.shape[1:]),
                    dtype=conv.dtype,
                    device=conv.device,
                ),
                (
                    None
                    if self.replay_ssm
                    else torch.zeros(
                        (rows_needed, *ssm.shape[1:]),
                        dtype=ssm.dtype,
                        device=ssm.device,
                    )
                ),
            )

        if self.replay_ssm:
            conv, ssm = self._state_components(layer_ids[0])
            num_v_heads, head_v_dim, head_k_dim = ssm.shape[1:]
            n = self._num_householder
            q_width = (conv.shape[1] - n * num_v_heads * head_v_dim) // (1 + n)
            key_width = n * q_width
            value_width = n * num_v_heads * head_v_dim
            with torch.inference_mode(False):
                self._gdn_replay = _GDNReplayWorkspace(
                    payload=torch.empty(
                        (
                            len(layer_ids),
                            max_bs * draft_token_num,
                            key_width + value_width + num_v_heads * (1 + n),
                        ),
                        dtype=self.dtype,
                        device=self.device,
                    ),
                    parameters=torch.empty(
                        (len(layer_ids), 2, num_v_heads),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    layer_ids=layer_ids,
                    initialized_layers=set(),
                    geometry=(
                        q_width // head_k_dim,
                        num_v_heads,
                        head_k_dim,
                        head_v_dim,
                    ),
                    state_dtype=ssm.dtype,
                    num_householder=n,
                    decay_lower_bound=self._decay_lower_bound,
                )
            if (
                self.draft_tree
                and self._tree_node_state_workspace
                and gdn_tree_verify_needs_node_states(
                    draft_token_num, state_dtype=ssm.dtype, q_dtype=self.dtype
                )
            ):
                self._tree_node_states = torch.zeros(
                    (max_bs, draft_token_num, *ssm.shape[1:]),
                    dtype=ssm.dtype,
                    device=ssm.device,
                )
            if self.draft_tree:
                payload = self._gdn_replay.payload
                self._replay_payload_addresses = torch.tensor(
                    [payload[i].data_ptr() for i in range(payload.shape[0])],
                    dtype=torch.int64,
                    device=self.device,
                )
                self._replay_payload_rows = torch.arange(
                    max_bs * draft_token_num, dtype=torch.int32, device=self.device
                )
        self._verify_scratch = scratch

    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        """Allocate graph-stable verify state and return its byte size."""
        if not self.state_paging_active or self.is_draft:
            return 0
        self._ensure_verify_scratch(max_bs, draft_token_num)
        total = sum(
            tensor.nbytes
            for layer_scratch in self._verify_scratch.values()
            for tensor in layer_scratch
            if tensor is not None
        )
        if self._gdn_replay is not None:
            total += self._gdn_replay.payload.nbytes
            total += self._gdn_replay.parameters.nbytes
        if self._tree_node_states is not None:
            total += self._tree_node_states.nbytes
        return total

    def _verify_copy_tables_get(self) -> dict[str, torch.Tensor | int | None]:
        """Pointer tables for the batched verify state copies and replay:
        per-layer base addresses, row strides, and state-group selectors.
        Rebuilt only when the scratch is reallocated so CUDA graph capture
        can record stable tensors."""
        tables = self._verify_copy_tables
        if tables is not None:
            return tables
        layer_ids = list(self._state_layer_ids())
        group_ids = self._state_groups()
        group_index = {group_id: i for i, group_id in enumerate(group_ids)}
        conv_src, conv_dst, ssm_src, ssm_dst, group_sel = [], [], [], [], []
        conv_src_st, conv_dst_st, ssm_src_st, ssm_dst_st = [], [], [], []
        ssm_element_st = []
        conv_bytes: int | None = None
        ssm_bytes: int | None = None
        ssm_rows_aligned = True

        for layer_id in layer_ids:
            conv, ssm = self._state_components(layer_id)
            conv_scratch, ssm_scratch = self._verify_scratch[layer_id]
            row_c = conv[0].numel() * conv.element_size()
            row_s = ssm[0].numel() * ssm.element_size()
            conv_bytes = row_c if conv_bytes is None else conv_bytes
            ssm_bytes = row_s if ssm_bytes is None else ssm_bytes
            if row_c != conv_bytes or row_s != ssm_bytes:
                raise RuntimeError("verify state rows must be uniform per kind")
            conv_src.append(conv.data_ptr())
            conv_dst.append(conv_scratch.data_ptr())
            conv_src_st.append(row_stride_i32(conv))
            conv_dst_st.append(row_stride_i32(conv_scratch))
            ssm_src.append(ssm.data_ptr())
            ssm_src_st.append(row_stride_i32(ssm))
            ssm_element_st.append(ssm.stride(0))
            ssm_rows_aligned &= (
                ssm.data_ptr() % 16 == 0
                and ssm.stride(0) * ssm.element_size() % 16 == 0
            )
            if not self.replay_ssm:
                ssm_dst.append(ssm_scratch.data_ptr())
                ssm_dst_st.append(row_stride_i32(ssm_scratch))
            group_sel.append(group_index[self._state_group_for(layer_id)])

        def _u64(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.uint64, device=self.device)

        def _i64(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int64, device=self.device)

        with self._verify_workspace_region():
            tables = {
                "conv_comp": _u64(conv_src),
                "conv_scratch": _u64(conv_dst),
                "conv_comp_stride": _i64(conv_src_st),
                "conv_scratch_stride": _i64(conv_dst_st),
                "conv_bytes": conv_bytes,
                "ssm_comp": _u64(ssm_src),
                "ssm_scratch": None if self.replay_ssm else _u64(ssm_dst),
                "ssm_comp_stride": _i64(ssm_src_st),
                "ssm_element_stride": _i64(ssm_element_st),
                "ssm_scratch_stride": None if self.replay_ssm else _i64(ssm_dst_st),
                "ssm_bytes": ssm_bytes,
                "ssm_rows_aligned": ssm_rows_aligned,
                "group_sel": _i64(group_sel),
                "num_layers": len(layer_ids),
            }
        self._verify_copy_tables = tables
        return tables

    def _verify_workspace_region(self):
        # Follow the bound pool even without a process-wide workspace factory;
        # before binding, shape-only grids use the executor's workspace region.
        pool = self.cache_pool
        if pool is None:
            return persistent_workspace_region()
        return pool.arena.memory_saver_adapter.named_region("attention_state")

    def _verify_seed_dst_rows(self, bs: int, draft_token_num: int) -> torch.Tensor:
        """Memoized layer-major ``[L*bs]`` scratch init-row ids (row
        ``req*(T+1)`` per request, tiled per layer). Graph replay must see the
        identical tensor, mirroring ``_verify_scratch_grid``."""
        cache = self._verify_seed_dst_cache
        tables = self._verify_copy_tables_get()
        key = (bs, draft_token_num, tables["num_layers"])
        rows = cache.get(key)
        if rows is None:
            with self._verify_workspace_region():
                init = torch.arange(bs, dtype=torch.int64, device=self.device) * (
                    draft_token_num + 1
                )
                rows = init.repeat(tables["num_layers"])
            cache[key] = rows
        return rows

    def _seed_verify_scratch_batched(
        self, bs: int, draft_token_num: int, *, reads_committed: bool
    ) -> None:
        """Seed verify scratch from each layer's committed state page.

        ``reads_committed`` says whether the round's verify kernel reads the
        committed recurrent state in place, so only the conv window is seeded.
        """
        tables = self._verify_copy_tables_get()
        state_in_by_group = self.forward_metadata.state_in_blocks_by_group
        sin_stack = torch.stack(
            [state_in_by_group[group_id][:bs] for group_id in self._state_groups()]
        )
        src_rows = sin_stack.index_select(0, tables["group_sel"]).reshape(-1)
        copy_state_rows(
            tables["conv_comp"],
            tables["conv_scratch"],
            src_rows,
            self._verify_seed_dst_rows(bs, draft_token_num),
            row_bytes=tables["conv_bytes"],
            src_row_strides=tables["conv_comp_stride"],
            dst_row_strides=tables["conv_scratch_stride"],
        )
        if not self.replay_ssm and not reads_committed:
            copy_state_rows(
                tables["ssm_comp"],
                tables["ssm_scratch"],
                src_rows,
                self._verify_seed_dst_rows(bs, draft_token_num),
                row_bytes=tables["ssm_bytes"],
                src_row_strides=tables["ssm_comp_stride"],
                dst_row_strides=tables["ssm_scratch_stride"],
            )

    def bind_tree_verify(self, inputs: TreeVerifyInputs) -> None:
        """Verify draft trees: each node's conv window and recurrent state
        continue from its parent's scratch row; commit reads the accepted path."""
        if self.replay_ssm and not self.draft_tree:
            raise RuntimeError(
                "ReplaySSM draft-tree verify needs the draft-tree workspaces the "
                "cache recipe plans (LinearAttnConfig.draft_tree)"
            )
        self.tree_verify = inputs

    def _tree_parents(self, bs: int, nodes: int) -> torch.Tensor | None:
        """Each request's parents of its ``nodes`` leading (verified) nodes."""
        if self.tree_verify is None:
            return None
        return self.tree_verify.parent[:bs, :nodes]

    def _verify_ancestors(self, bs: int, nodes: int) -> torch.Tensor | None:
        """The draft tree's ancestor masks of the ``nodes`` leading nodes; a
        chain needs no runtime tree metadata."""
        if self.tree_verify is not None:
            masks = self.tree_verify.mask.view(-1, self.tree_verify.num_nodes)
            return masks[:bs, :nodes]
        return None

    def _verify_node_states(self, bs: int, nodes: int) -> torch.Tensor | None:
        """Per-node recurrent states a ``nodes``-node tree verify writes, or
        None where its kernel needs none (or the workspace is off)."""
        if self._tree_node_states is None or not gdn_tree_verify_needs_node_states(
            nodes, state_dtype=self._tree_node_states.dtype, q_dtype=self.dtype
        ):
            return None
        return self._tree_node_states[:bs]

    def _verify_kernel_traits(self, verify_tokens: int) -> VerifyKernelTraits:
        """The verify kernel's traits at ``verify_tokens`` nodes per request.

        Families whose verify kernel depends on the round's width override
        this; the default is the traits resolved for the full tree.
        """
        return VerifyKernelTraits(
            reads_committed_recurrent_state=self._verify_reads_committed_recurrent_state,
            packed_qkv_views=self._verify_packed_qkv_views,
            fuses_output_norm=self._verify_fuses_output_norm,
        )

    def _pack_projection(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor | None,
        b: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """The conv input and gates as the dense decode kernels read them;
        families whose models hand over dense tensors return them as is."""
        return mixed_qkv, a, b

    def _verify_scratch_grid(self, bs: int, draft_token_num: int) -> torch.Tensor:
        """Scratch row grid ``[bs, draft_token_num]``: row ``req*(T+1)`` is
        the seeded init window, rows ``req*(T+1)+1+t`` the per-position
        outputs. Memoized per (bs, T): CUDA-graph capture records the tensor's
        storage, so replays must present the identical tensor."""
        cache = self._verify_grid_cache
        grid = cache.get((bs, draft_token_num))
        if grid is not None:
            return grid
        with self._verify_workspace_region():
            base = self._verify_scratch_base_rows(bs, draft_token_num).unsqueeze(1)
            steps = torch.arange(
                1, draft_token_num + 1, dtype=torch.int32, device=self.device
            ).unsqueeze(0)
            grid = base + steps
        cache[(bs, draft_token_num)] = grid
        return grid

    def _verify_scratch_base_rows(self, bs: int, draft_token_num: int) -> torch.Tensor:
        """Graph-stable scratch initialization row for each request."""
        cache = self._verify_base_cache
        key = (bs, draft_token_num)
        rows = cache.get(key)
        if rows is None:
            with self._verify_workspace_region():
                rows = torch.arange(bs, dtype=torch.int32, device=self.device) * (
                    draft_token_num + 1
                )
            cache[key] = rows
        return rows

    def _init_verify_commit_scratch(self, max_bs: int) -> None:
        """Preallocate verify-commit scratch inside ``attention_state``."""
        if (
            not self.state_paging_active
            or self.is_draft
            or max_bs <= 0
            or not self._state_group_ids
            or self.kv_pool is None
        ):
            return
        num_layers = len(self._state_layer_ids())
        num_groups = len(self._state_group_ids)
        if num_layers == 0 or num_groups == 0:
            return
        if (
            self._verify_commit_rows is not None
            and self._verify_commit_max_bs >= max_bs
            and self._verify_commit_rows.shape
            == (2, num_layers * self._verify_commit_max_bs)
            and self._verify_commit_write_buf is not None
            and self._verify_commit_write_buf.numel() >= num_groups * max_bs
        ):
            return
        if self._verify_commit_rows is not None:
            self._graph_state_generation += 1
        with self._verify_workspace_region():
            self._verify_commit_rows = torch.empty(
                (2, num_layers * max_bs), dtype=torch.int32, device=self.device
            )
            self._verify_commit_write_buf = torch.empty(
                (num_groups * max_bs,), dtype=torch.int32, device=self.device
            )
            self._verify_commit_steps_buf = torch.empty(
                (max_bs,), dtype=torch.int32, device=self.device
            )
            self._verify_commit_read_buf = (
                torch.empty(
                    (num_layers * max_bs,), dtype=torch.int32, device=self.device
                )
                if self.replay_ssm
                else None
            )
        self._verify_commit_max_bs = max_bs

    def prepare_graph_state_commit(self, bs: int) -> GraphStateCommit | None:
        """Bind an in-graph verify commit for captured fixed-width chain decode."""
        if (
            not self.state_paging_active
            or not self.deferred_state_commit
            or self.is_draft
            or self.draft_tree
            or self.tree_verify is not None
            or bs <= 0
            or bs > len(self.state_out_tables)
            or self._state_io_tables is None
        ):
            return None
        draft_token_num = int(self.speculative_num_draft_tokens)
        self._ensure_verify_scratch(bs, draft_token_num)
        self._verify_copy_tables_get()
        self._init_verify_commit_scratch(max(bs, len(self.state_out_tables)))
        return _MambaGraphStateCommit(
            self,
            bs=bs,
            draft_token_num=draft_token_num,
            generation=self._graph_state_generation,
        )

    def _commit_verified_state_in_graph(
        self,
        accepted_length: torch.Tensor,
        *,
        bs: int,
        draft_token_num: int,
    ) -> None:
        """Record zero-allocation chain verify commit directly into the active graph."""
        if accepted_length.shape[0] != bs:
            raise ValueError(
                f"in-graph state commit expected {bs} accepted lengths, "
                f"got {accepted_length.shape[0]}"
            )
        state_in_by_group = {
            gid: self.state_in_by_group[gid][bs - 1] for gid in self._state_group_ids
        }
        self._verify_commit_ctx = (None, draft_token_num, state_in_by_group)
        self._verify_commit_packed = False
        self._commit_verified_state_impl(
            accepted_length,
            accepted_path=None,
            mask_zero_counts=True,
        )

    def _resolve_verify_commit_pages(
        self,
        accepted_length: torch.Tensor,
        group_ids: Sequence[str],
        *,
        mask_zero_counts: bool = False,
        copy_tables: dict[str, torch.Tensor | int | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Resolve the pending verify's write pages (every group's live slot)
        in the supplied group order, clamped accepted step counts, and optional
        ReplaySSM layer-major read pages without dynamic allocations."""
        tables, draft_token_num, read_pages_by_group = self._verify_commit_ctx
        bs = accepted_length.shape[0]
        packed = self._verify_commit_packed
        if packed:
            accepted_length = packed_commit_lengths(
                accepted_length, self.forward_metadata.query_start_loc
            )
        num_groups = len(group_ids)
        has_prealloc_write = (
            self._verify_commit_write_buf is not None
            and self._verify_commit_steps_buf is not None
            and bs <= self._verify_commit_max_bs
        )
        if (
            tables is None
            and self._state_io_tables is not None
            and bs <= self._state_io_tables.shape[2]
        ):
            if has_prealloc_write:
                write_stack = self._verify_commit_write_buf[: num_groups * bs].view(
                    num_groups, bs
                )
                steps = self._verify_commit_steps_buf[:bs]
            else:
                write_stack = torch.empty(
                    (num_groups, bs), dtype=torch.int32, device=accepted_length.device
                )
                steps = torch.empty(
                    bs, dtype=torch.int32, device=accepted_length.device
                )
            read_indices = None
            state_in_table = None
            group_sel = None
            if self.replay_ssm and copy_tables is not None:
                num_layers = int(copy_tables["num_layers"])
                if (
                    self._verify_commit_read_buf is not None
                    and bs <= self._verify_commit_max_bs
                ):
                    read_indices = self._verify_commit_read_buf[: num_layers * bs].view(
                        num_layers, bs
                    )
                else:
                    read_indices = torch.empty(
                        (num_layers, bs),
                        dtype=torch.int32,
                        device=accepted_length.device,
                    )
                state_in_table = self._state_io_tables[0][:, :bs]
                group_sel = copy_tables["group_sel"]
            prepare_state_verify_commit(
                accepted_length,
                self._state_io_tables[1][:, :bs],
                write_stack,
                steps,
                verify_width=draft_token_num,
                mask_zero_counts=bool(packed or mask_zero_counts),
                state_in_table=state_in_table,
                group_indices=group_sel,
                read_indices_out=read_indices,
            )
            return write_stack, steps, read_indices

        if has_prealloc_write:
            write_stack = self._verify_commit_write_buf[: num_groups * bs].view(
                num_groups, bs
            )
            steps = self._verify_commit_steps_buf[:bs]
        else:
            write_stack = torch.empty(
                (num_groups, bs), dtype=torch.int32, device=accepted_length.device
            )
            steps = torch.empty(bs, dtype=torch.int32, device=accepted_length.device)
        for out_row, group_id in enumerate(group_ids):
            commit_state_pages(
                accepted_length,
                tables[group_id],
                batch_size=bs,
                draft_tokens=draft_token_num,
                pages_out=write_stack,
                out_row=out_row,
                steps_out=steps,
            )
        if packed or mask_zero_counts:
            zero_mask = accepted_length <= 0
            write_stack.masked_fill_(zero_mask[None, :], -1)
            steps.masked_fill_(zero_mask, 0)
        read_indices = None
        if self.replay_ssm and copy_tables is not None:
            num_layers = int(copy_tables["num_layers"])
            if (
                self._state_io_tables is not None
                and self._verify_commit_read_buf is not None
                and bs <= self._state_io_tables.shape[2]
                and bs <= self._verify_commit_max_bs
            ):
                read_indices = self._verify_commit_read_buf[: num_layers * bs].view(
                    num_layers, bs
                )
                torch.index_select(
                    self._state_io_tables[0][:, :bs],
                    0,
                    copy_tables["group_sel"],
                    out=read_indices,
                )
            else:
                read_indices = (
                    torch.stack([read_pages_by_group[gid][:bs] for gid in group_ids])
                    .index_select(0, copy_tables["group_sel"])
                    .to(torch.int32)
                )
        return write_stack, steps, read_indices

    def _replay_commit(
        self, payload: torch.Tensor, parameters: torch.Tensor, **tables: Any
    ) -> None:
        """Rebuild every layer's accepted state from the replay payload.

        Families with another recurrence replace the kernel; the payload,
        tables and page resolution stay shared.
        """
        gdn_replay_commit(
            payload,
            parameters,
            rows_aligned=self._verify_copy_tables_get()["ssm_rows_aligned"],
            num_householder=self._num_householder,
            decay_lower_bound=self._decay_lower_bound,
            **tables,
            request_mask=None,
            selected_requests=None,
        )

    def tree_support(self) -> TreeSupport:
        return TreeSupport(
            verify_blocker=None,
            draft_blocker="draft-tree lanes have no linear-attention path",
        )

    def commit_verified_state(
        self, accepted_length: torch.Tensor, *, accepted_path: torch.Tensor | None
    ) -> None:
        """Commit the accepted draft prefix with fused per-group page resolves;
        ``accepted_path`` is the accepted draft-tree path, ``None`` for a chain."""
        self._commit_verified_state_impl(
            accepted_length,
            accepted_path=accepted_path,
            mask_zero_counts=False,
        )

    def _commit_verified_state_impl(
        self,
        accepted_length: torch.Tensor,
        *,
        accepted_path: torch.Tensor | None,
        mask_zero_counts: bool,
    ) -> None:
        ctx = self._verify_commit_ctx
        if ctx is None:
            return
        _, draft_token_num, _ = ctx
        bs = accepted_length.shape[0]
        if bs == 0:
            self._verify_commit_ctx = None
            return
        group_ids = self._state_groups()
        copy_tables = self._verify_copy_tables_get()
        num_layers = int(copy_tables["num_layers"])
        write_stack, steps, read_indices = self._resolve_verify_commit_pages(
            accepted_length,
            group_ids,
            mask_zero_counts=mask_zero_counts,
            copy_tables=copy_tables,
        )
        if self._verify_commit_rows is not None and bs <= self._verify_commit_max_bs:
            total_rows = num_layers * bs
            src_tiled = self._verify_commit_rows[0, :total_rows]
            dst_rows = self._verify_commit_rows[1, :total_rows]
        else:
            src_tiled, dst_rows = torch.empty(
                (2, num_layers * bs),
                dtype=torch.int32,
                device=accepted_length.device,
            ).unbind(0)
        source_steps = steps
        if accepted_path is not None:
            # Scratch row step s holds node s - 1: the last accepted node is path[steps - 1].
            last = (steps - 1).long().unsqueeze(1)
            source_steps = accepted_path.gather(1, last).squeeze(1) + 1
        state_verify_commit_rows(
            source_steps,
            write_stack,
            src_tiled,
            dst_rows,
            verify_width=draft_token_num,
            num_layers=num_layers,
            group_indices=copy_tables["group_sel"],
        )
        copy_state_rows(
            copy_tables["conv_scratch"],
            copy_tables["conv_comp"],
            src_tiled,
            dst_rows,
            row_bytes=copy_tables["conv_bytes"],
            src_row_strides=copy_tables["conv_scratch_stride"],
            dst_row_strides=copy_tables["conv_comp_stride"],
        )
        if self.replay_ssm:
            replay = self._gdn_replay
            if accepted_path is not None:
                # Replay reads the accepted tokens' payload rows in order from the window's front.
                compact_window_rows(
                    self._replay_payload_addresses,
                    self._replay_payload_rows[: bs * draft_token_num],
                    accepted_path,
                    row_bytes=replay.payload.shape[-1] * replay.payload.element_size(),
                )
            self._replay_commit(
                replay.payload,
                replay.parameters,
                state_addresses=copy_tables["ssm_comp"],
                state_row_strides=copy_tables["ssm_element_stride"],
                read_indices=read_indices,
                write_indices=dst_rows.view(num_layers, bs),
                accepted_length=steps,
                draft_token_num=draft_token_num,
                geometry=replay.geometry,
                state_dtype=replay.state_dtype,
            )
        else:
            copy_state_rows(
                copy_tables["ssm_scratch"],
                copy_tables["ssm_comp"],
                src_tiled,
                dst_rows,
                row_bytes=copy_tables["ssm_bytes"],
                src_row_strides=copy_tables["ssm_scratch_stride"],
                dst_row_strides=copy_tables["ssm_comp_stride"],
            )
        self._verify_commit_ctx = None

    def _cache_contract_state_blocks(
        self,
        tokens_before: torch.Tensor,
        block_tables: Mapping[str, torch.Tensor],
        *,
        validate: bool | None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Per-state-group (state_in, state_out) block-id mappings for this
        forward from the delivered per-group two-slot tables.

        ``tokens_before`` is the per-request token count before this forward
        (see the ``_*_state_tokens_before`` helpers); ``0`` reads no block. The
        resolve runs ONCE per state group per batch -- never per layer. State
        layers select their group's entry via
        ``pool.state_group_by_layer[layer_id]`` at forward time.

        validate: explicit True/False wins; None on the hot path
        validates only under TOKENSPEED_CACHE_DEBUG=1 (the checks host-sync).

        Returns:
            ``(state_in_blocks, state_out_blocks)`` mappings keyed by state
            group id, each value an int32 ``[bs]`` block-id tensor.
        """
        if validate is None:
            validate = cache_debug_enabled()
        return compute_group_state_block_indices(
            {
                group_id: self._state_rows(block_tables, group_id)
                for group_id in self._state_group_ids
            },
            tokens_before,
            validate=validate,
        )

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
        extend_state_checkpoint_lens_cpu: torch.Tensor | None = None,
        **kwargs,
    ) -> None:
        reject_query_shard(query_shard, "MambaStateBackend")
        del extend_with_prefix
        # Chunk plans are keyed by offsets-tensor identity: scope them to one
        # forward, so its layers share them and a reused tensor rebuilds them.
        clear_chunk_plan_cache()
        self._mixed_forward_metadata = None
        del extend_seq_lens, extend_prompt_lens_cpu, kwargs
        reject_bounded_replay(extend_replay_lens_cpu, "MambaStateBackend")
        if not (forward_mode.is_extend_or_mixed() or forward_mode.is_idle()):
            raise RuntimeError(
                "Mamba decode metadata goes through refresh_decode_metadata; "
                f"init_forward_metadata only serves extend/mixed/idle ({forward_mode})"
            )
        if not 0 <= num_extends <= bs:
            raise ValueError("num_extends must be between 0 and bs")
        request_layout = (
            PrefillRequestLayout.from_cpu_lengths(
                num_extends, extend_seq_lens_cpu, extend_prefix_lens_cpu
            )
            if num_extends and not forward_mode.is_idle()
            else None
        )
        if forward_mode.is_idle():
            self._prefill_request_layout = None
            # Idle warmup carries no requests and never reaches the state
            # kernels (the router returns early); the rows only take the
            # decode query shape — one token, or the verify window under
            # speculation — so the warm-up forward is sized like a decode.
            tokens_per_req = self.spec_num_tokens
            query_start_loc = torch.arange(
                0,
                bs * tokens_per_req + 1,
                step=tokens_per_req,
                dtype=torch.int32,
                device=self.device,
            )
            if tokens_per_req > 1:
                set_total_chunks_hint_uniform(bs, tokens_per_req, query_start_loc)
            self.forward_metadata = MambaForwardMetadata(
                query_start_loc=query_start_loc,
                scan_query_start_loc=query_start_loc,
            )
            return

        # The extend rows lead with their new-token counts; a MIXED round's
        # decode rows each carry spec_num_tokens verify tokens.
        extend_seq_lens_cpu = torch.cat(
            (
                extend_seq_lens_cpu[:num_extends],
                torch.full(
                    (bs - num_extends,), self.spec_num_tokens, dtype=torch.int32
                ),
            )
        )
        cu_extend_seq_lens_cpu = _build_cu_extend_seq_lens_cpu(
            extend_seq_lens_cpu, bs + 1
        )
        query_start_loc = host_to_device(
            cu_extend_seq_lens_cpu, dtype=torch.int32, device=self.device
        )
        set_total_chunks_hint(extend_seq_lens_cpu, query_start_loc)

        # A MIXED forward whose decode rows defer their state commit runs them
        # apart from its leading extend rows (_prepare_mixed_verify_metadata).
        split_mixed = (
            forward_mode.is_mixed() and self.deferred_state_commit and num_extends < bs
        )
        state_in_blocks_by_group = None
        state_out_blocks_by_group = None
        state_checkpoints = None
        scan_state_checkpoints = None
        scan_checkpoint_rows = None
        scan_query_start_loc = self._prepare_prefill_scan_query_start_loc(
            query_start_loc
        )
        if bs > 0:
            state_in_blocks_by_group, state_out_blocks_by_group = (
                self._cache_contract_state_blocks(
                    self._extend_state_tokens_before(
                        bs, seq_lens, num_extends, extend_prefix_lens
                    ),
                    block_tables,
                    validate=None,
                )
            )
            state_checkpoints = in_forward_state_checkpoints(
                extend_state_checkpoint_lens_cpu,
                extend_seq_lens_cpu,
                num_extends,
                block_tables,
                self._state_group_ids,
            )
        if (
            state_checkpoints is not None
            and not self._stores_in_forward_state_checkpoints
        ):
            raise RuntimeError(
                f"{type(self).__name__} cannot store in-forward State checkpoints"
            )
        # A split MIXED forward never scans the whole batch: its extend rows'
        # metadata carries the checkpoints and plans them over those rows.
        batch_checkpoints = None if split_mixed else state_checkpoints
        if batch_checkpoints is not None:
            scan_state_checkpoints, scan_checkpoint_rows = self._scan_state_checkpoints(
                batch_checkpoints, extend_seq_lens_cpu
            )

        self.forward_metadata = MambaForwardMetadata(
            query_start_loc=query_start_loc,
            scan_query_start_loc=scan_query_start_loc,
            req_pool_indices=(
                req_pool_indices[:bs] if self._prefill_needs_request_slots else None
            ),
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            cu_extend_seq_lens_cpu=cu_extend_seq_lens_cpu,
            query_start_loc_int64=scan_query_start_loc.to(dtype=torch.int64),
            state_in_blocks_by_group=state_in_blocks_by_group,
            state_out_blocks_by_group=state_out_blocks_by_group,
            state_checkpoints=batch_checkpoints,
            scan_state_checkpoints=scan_state_checkpoints,
            scan_checkpoint_rows=scan_checkpoint_rows,
        )
        if split_mixed:
            self._prepare_mixed_verify_metadata(
                bs,
                num_extends,
                req_pool_indices,
                seq_lens,
                block_tables,
                state_checkpoints=state_checkpoints,
            )
        else:
            # A prefill-graph replay swaps in capacity metadata that plans its own.
            self.forward_metadata.plans_on_first_read = True
        # The split decode tail refreshes its own metadata first; publish the
        # complete forward's extend layout only after that refresh finishes.
        self._prefill_request_layout = request_layout

    def _scan_state_checkpoints(
        self,
        checkpoints: InForwardStateCheckpoints,
        scan_seq_lens_cpu: torch.Tensor,
    ) -> tuple[GdnStateCheckpoints, torch.Tensor]:
        """The scan plan and buffer for this forward's checkpoints.

        The plan is the chunked scan's ``scan_checkpoint_plan`` for this
        forward's in-forward checkpoints; the buffer is what the scan fills.

        Args:
            checkpoints: This forward's checkpoints.
            scan_seq_lens_cpu: Host tokens of each sequence the scan covers,
                in batch-row order: every row, or only the leading extend
                rows when a MIXED forward runs its decode rows apart.

        Returns:
            ``(scan checkpoints, device int64 buffer row of each checkpoint)``.
        """
        every_n_tokens, cu_starts, rows = scan_checkpoint_plan(
            checkpoints, scan_seq_lens_cpu
        )
        # Keep scan planning on the host, then stage both consumer indices in
        # one transfer without waiting for work already on the model stream.
        device_cu_starts, device_rows = upload_packed(
            (cu_starts.to(torch.int32), rows), self.device
        )
        ssm_states = self._state_components(self._state_layer_ids()[0])[1]
        states = torch.empty(
            (int(cu_starts[-1]), *ssm_states.shape[1:]),
            dtype=self._prefill_checkpoint_dtype(ssm_states.dtype),
            device=self.device,
        )
        return (
            GdnStateCheckpoints(
                every_n_tokens=every_n_tokens,
                states=states,
                cu_starts=device_cu_starts,
            ),
            device_rows,
        )

    def _prepare_mixed_verify_metadata(
        self,
        bs: int,
        num_extends: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: Mapping[str, torch.Tensor],
        *,
        state_checkpoints: InForwardStateCheckpoints | None,
    ) -> None:
        """Reuse ordinary prefill and decode metadata for their respective rows.

        ``state_checkpoints`` are the forward's in-forward State checkpoints
        (all on extend rows), or None; the prefill rows' scan stores them.
        """
        full_metadata = self.forward_metadata
        lengths = full_metadata.extend_seq_lens_cpu[:num_extends]
        boundaries = full_metadata.query_start_loc[: num_extends + 1]
        scan_state_checkpoints = None
        scan_checkpoint_rows = None
        if state_checkpoints is not None:
            scan_state_checkpoints, scan_checkpoint_rows = self._scan_state_checkpoints(
                state_checkpoints, lengths
            )
        prefill = MambaForwardMetadata(
            query_start_loc=boundaries,
            req_pool_indices=(
                req_pool_indices[:num_extends]
                if self._prefill_needs_request_slots
                else None
            ),
            scan_query_start_loc=full_metadata.scan_query_start_loc[: num_extends + 1],
            extend_seq_lens_cpu=lengths,
            cu_extend_seq_lens_cpu=full_metadata.cu_extend_seq_lens_cpu[
                : num_extends + 1
            ],
            query_start_loc_int64=full_metadata.query_start_loc_int64[
                : num_extends + 1
            ],
            conv_prefill_metadata=(
                build_causal_conv1d_prefill_metadata(
                    boundaries, lengths, CAUSAL_CONV1D_BLOCK_M
                )
                if num_extends
                else None
            ),
            state_in_blocks_by_group={
                group: pages[:num_extends]
                for group, pages in full_metadata.state_in_blocks_by_group.items()
            },
            state_out_blocks_by_group={
                group: pages[:num_extends]
                for group, pages in full_metadata.state_out_blocks_by_group.items()
            },
            # The extend rows lead the packed input, so the checkpoints' token
            # indices address these rows as they are.
            state_checkpoints=state_checkpoints,
            scan_state_checkpoints=scan_state_checkpoints,
            scan_checkpoint_rows=scan_checkpoint_rows,
            prefill_scan_plan=(
                self._build_prefill_scan_plan(
                    full_metadata.scan_query_start_loc[: num_extends + 1]
                )
                if num_extends
                else None
            ),
        )
        decode_bs = bs - num_extends
        self.refresh_decode_metadata(
            decode_bs,
            decode_bs,
            req_pool_indices[num_extends:bs],
            seq_lens[num_extends:bs],
            forward_mode=ForwardMode.DECODE,
            num_extends=num_extends,
            for_graph_replay=False,
            block_tables={
                group: table[num_extends:bs] for group, table in block_tables.items()
            },
        )
        self._mixed_forward_metadata = _MixedStateMetadata(
            num_extends, int(lengths.sum()), prefill, self.forward_metadata
        )
        self.forward_metadata = full_metadata

    def commit_state_after_acceptance(
        self,
        accepted_lengths: torch.Tensor,
        *,
        num_extends: int,
        accepted_path: torch.Tensor | None,
    ) -> None:
        if num_extends:
            # An ordinary mixed scan has already published its final state.
            if self._mixed_forward_metadata is None:
                return
            accepted_lengths = accepted_lengths[num_extends:]
            if accepted_path is not None:
                accepted_path = accepted_path[num_extends:]
        elif (
            self._verify_commit_ctx is None
            and self._in_graph_verify_captured
            and self.deferred_state_commit
            and self._state_io_tables is not None
            and 0 < accepted_lengths.numel() <= len(self.state_in_tables)
        ):
            bs = int(accepted_lengths.shape[0])
            self._verify_commit_ctx = (
                None,
                int(self.speculative_num_draft_tokens),
                {
                    gid: self.state_in_by_group[gid][bs - 1]
                    for gid in self._state_group_ids
                },
            )
            self._verify_commit_packed = False
        self.commit_verified_state(accepted_lengths, accepted_path=accepted_path)
        self._verify_commit_packed = False
        self._mixed_forward_metadata = None

    # ---- CUDA graph state ----

    def init_cuda_graph_state(self, max_bs: int, **kwargs):
        """Rebuild the index buffers before any graph that reads them is captured."""
        self._reset_graph_state()
        self._graph_state_generation += 1
        max_pitch = -(-max_bs // 32) * 32 if max_bs > 0 else 0
        if max_bs > 0 and self._state_group_ids:
            with self._verify_workspace_region():
                io_tables = torch.full(
                    (2, len(self._state_group_ids), max_pitch),
                    self.pad_slot_id,
                    dtype=torch.int32,
                    device=self.device,
                )
            self._state_io_tables = io_tables
        else:
            io_tables = None
            self._state_io_tables = None
        for i in range(max_bs):
            self.query_start_loc_list.append(
                torch.empty((i + 2,), dtype=torch.int32, device=self.device)
            )
            if io_tables is not None:
                self.state_in_tables.append(io_tables[0, :, : i + 1])
                self.state_out_tables.append(io_tables[1, :, : i + 1])
                for row, gid in enumerate(self._state_group_ids):
                    self.state_in_by_group.setdefault(gid, []).append(
                        io_tables[0, row, : i + 1]
                    )
                    self.state_out_by_group.setdefault(gid, []).append(
                        io_tables[1, row, : i + 1]
                    )
            else:
                empty_table = torch.empty(
                    (0, i + 1), dtype=torch.int32, device=self.device
                )
                self.state_in_tables.append(empty_table)
                self.state_out_tables.append(empty_table)
        self.cached_cuda_graph_decode_query_start_loc = torch.arange(
            0, max_bs + 1, dtype=torch.int32, device=self.device
        )
        if self.speculative_num_draft_tokens > 0:
            # Need max_bs+1 entries (one per request + sentinel).
            # Each entry is request_index * spec_num_draft_tokens.
            self.cached_cuda_graph_verify_query_start_loc = torch.arange(
                0,
                (max_bs + 1) * self.speculative_num_draft_tokens,
                step=self.speculative_num_draft_tokens,
                dtype=torch.int32,
                device=self.device,
            )
        self._qsl_dirty = [False] * max_bs
        self._qsl_last_mode = [None] * max_bs
        incremental_slot_count = int(kwargs.get("incremental_slot_count", 0))
        if incremental_slot_count > 0:
            self.init_incremental_slot_tables(incremental_slot_count)
        if self.deferred_state_commit:
            self._init_verify_commit_scratch(max_bs)
        self._prepare_replay_state_tapes(max_bs)

    def _prepare_replay_state_tapes(self, max_bs: int) -> None:
        """Upload immutable tape descriptions before any serving refresh."""
        gids = self._state_group_ids
        if (
            not self.state_paging_active
            or torch.device(self.device).type != "cuda"
            or len(gids) > _TAPE_MAX_STATE_GROUPS
        ):
            return
        from tokenspeed_kernel.ops.metadata import PrepTape, Reg

        for bs in range(1, max_bs + 1):
            tape = PrepTape(self.device)
            for i, gid in enumerate(gids):
                sin = self.state_in_by_group[gid][bs - 1]
                sout = self.state_out_by_group[gid][bs - 1]
                tape.state_pages(
                    sin,
                    sout,
                    rows_ptr=Reg(Reg.PTR0 + i),
                    bs=Reg.REAL_BS,
                    row_stride=Reg(Reg.USER0 + i),
                )
                tape.filltail(sin, live=Reg.REAL_BS, total=bs, value=self.pad_slot_id)
                tape.filltail(sout, live=Reg.REAL_BS, total=bs, value=self.pad_slot_id)
            tape.finalize()
            self._replay_state_tapes[bs] = tape

    def init_forward_metadata_capture_cuda_graph(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        **kwargs,
    ):
        layout = kwargs.get("verify_layout")
        if layout is not None and not self.supports_packed_verify:
            raise ValueError("recurrent attention does not support packed verify")
        is_target_verify = (
            forward_mode.is_decode_or_idle() and self.deferred_state_commit
        )
        is_draft_extend = (
            forward_mode.is_decode_or_idle()
            and self.is_draft
            and self.spec_num_tokens > 1
        )

        if forward_mode.is_decode_or_idle() and self.spec_num_tokens == 1:
            self.query_start_loc_list[bs - 1].copy_(
                self.cached_cuda_graph_decode_query_start_loc[: bs + 1]
            )
        elif is_target_verify or is_draft_extend:
            self.query_start_loc_list[bs - 1].copy_(
                self.cached_cuda_graph_verify_query_start_loc[: bs + 1]
            )
            # Warmups cached plans built by the ordinary allocator for these
            # offsets, and the next refresh frees them. Drop them so the
            # capture records the plan build into the graph's pool, sized by
            # the host hint the scan binds and recomputed on every replay.
            clear_chunk_plan_cache()
        else:
            raise ValueError(f"Invalid forward mode: {forward_mode=}")

        self._prefill_request_layout = None
        mamba_output_indices = None
        state_in_blocks_by_group = None
        state_out_blocks_by_group = None
        if self.state_paging_active:
            # Real tables only arrive at replay; capture binds the persistent
            # buffers (all pad_slot_id: kernels skip reads/writes at capture,
            # so state slab rows are never dirtied by the capture pass).
            if is_draft_extend:
                raise RuntimeError("state paging on a draft worker is unsupported")
            if is_target_verify:
                # Verify capture/prewarm: pad state_in (reads zeros / writes
                # skip) + the real scratch grid; commit stays disarmed.
                draft_token_num = int(self.speculative_num_draft_tokens)
                self._ensure_verify_scratch(bs, draft_token_num)
                mamba_output_indices = self._verify_scratch_grid(bs, draft_token_num)
                self._verify_commit_ctx = None
            state_in_blocks_by_group = {}
            state_out_blocks_by_group = {}
            for gid in self._state_group_ids:
                state_in = self.state_in_by_group[gid][bs - 1]
                state_out = self.state_out_by_group[gid][bs - 1]
                state_in.fill_(self.pad_slot_id)
                state_out.fill_(self.pad_slot_id)
                state_in_blocks_by_group[gid] = state_in
                state_out_blocks_by_group[gid] = state_out
        self._qsl_dirty[bs - 1] = False
        self._qsl_last_mode[bs - 1] = (forward_mode, self.spec_num_tokens > 1)
        if layout is not None:
            self._qsl_dirty[bs - 1] = True
        self.forward_metadata = MambaForwardMetadata(
            query_start_loc=(
                layout.query_start_loc
                if layout is not None
                else self.query_start_loc_list[bs - 1]
            ),
            scan_query_start_loc=(
                layout.query_start_loc
                if layout is not None
                else self.query_start_loc_list[bs - 1]
            ),
            mamba_output_indices=mamba_output_indices,
            packed_verify=layout is not None,
            state_in_blocks_by_group=state_in_blocks_by_group,
            state_out_blocks_by_group=state_out_blocks_by_group,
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
        layout = kwargs.get("verify_layout")
        if layout is not None and not self.supports_packed_verify:
            raise ValueError("recurrent attention does not support packed verify")
        if num_extends == 0:
            self._prefill_request_layout = None
        del kwargs
        # A draft extend rewrites its offsets in place: plan its scan afresh.
        clear_chunk_plan_cache()
        self._mixed_forward_metadata = None
        real_bs = actual_bs
        num_padding = bs - actual_bs

        is_target_verify = (
            forward_mode.is_decode_or_idle() and self.deferred_state_commit
        )
        is_draft_extend = (
            forward_mode.is_decode_or_idle()
            and self.is_draft
            and self.spec_num_tokens > 1
        )

        mamba_output_indices = None

        if num_padding == 0:
            need_copy = self._qsl_dirty[bs - 1] or self._qsl_last_mode[bs - 1] != (
                forward_mode,
                self.spec_num_tokens > 1,
            )
            if need_copy:
                if forward_mode.is_decode_or_idle() and self.spec_num_tokens == 1:
                    self.query_start_loc_list[bs - 1].copy_(
                        self.cached_cuda_graph_decode_query_start_loc[: bs + 1]
                    )
                elif is_target_verify or is_draft_extend:
                    self.query_start_loc_list[bs - 1].copy_(
                        self.cached_cuda_graph_verify_query_start_loc[: bs + 1]
                    )
                self._qsl_dirty[bs - 1] = False
                self._qsl_last_mode[bs - 1] = (forward_mode, self.spec_num_tokens > 1)
        else:
            if forward_mode.is_decode_or_idle() and self.spec_num_tokens == 1:
                self.query_start_loc_list[bs - 1][:real_bs].copy_(
                    self.cached_cuda_graph_decode_query_start_loc[:real_bs]
                )
                self.query_start_loc_list[bs - 1][real_bs:].fill_(real_bs)
            elif is_target_verify or is_draft_extend:
                self.query_start_loc_list[bs - 1][:real_bs].copy_(
                    self.cached_cuda_graph_verify_query_start_loc[:real_bs]
                )
                self.query_start_loc_list[bs - 1][real_bs:].fill_(
                    real_bs * self.speculative_num_draft_tokens
                )
            else:
                raise ValueError(f"Invalid forward mode: {forward_mode=}")
            self._qsl_dirty[bs - 1] = True
            self._qsl_last_mode[bs - 1] = (forward_mode, self.spec_num_tokens > 1)

        state_in_blocks_by_group = None
        state_out_blocks_by_group = None
        slot_tables = (
            block_tables.slot_tables
            if isinstance(block_tables, BatchBlockTables)
            else {}
        )
        use_slot_tables = (
            self.state_paging_active
            and bool(self._state_group_ids)
            and all(gid in slot_tables for gid in self._state_group_ids)
        )
        if self.state_paging_active and is_target_verify:
            # Target-verify replay: refresh the captured state_in buffers,
            # re-arm the post-round commit, and keep the recorded scratch grid.
            draft_token_num = int(self.speculative_num_draft_tokens)
            self._ensure_verify_scratch(bs, draft_token_num)
            mamba_output_indices = self._verify_scratch_grid(bs, draft_token_num)
            state_in_blocks_by_group = {
                group_id: self.state_in_by_group[group_id][bs - 1]
                for group_id in self._state_groups()
            }
            state_out_blocks_by_group = {
                group_id: self.state_out_by_group[group_id][bs - 1]
                for group_id in self._state_groups()
            }
            if real_bs > 0:
                if use_slot_tables:
                    self._refresh_from_slot_tables(
                        bs, real_bs, req_pool_indices, slot_tables
                    )
                    self._verify_commit_ctx = (
                        None,
                        draft_token_num,
                        state_in_blocks_by_group,
                    )
                    self._verify_commit_packed = layout is not None
                else:
                    # The commit runs before the next refresh, so it may read the captured pages.
                    verify_tables = self._verify_state_blocks(
                        real_bs,
                        bs,
                        block_tables,
                        pages_out=state_in_blocks_by_group,
                        live_pages_out=state_out_blocks_by_group,
                    )
                    self._verify_commit_ctx = (
                        verify_tables,
                        draft_token_num,
                        state_in_blocks_by_group,
                    )
                    self._verify_commit_packed = layout is not None
            else:
                self._verify_commit_ctx = None
                self._verify_commit_packed = False
                for group_id in self._state_groups():
                    state_in_blocks_by_group[group_id].fill_(self.pad_slot_id)
                    state_out_blocks_by_group[group_id].fill_(self.pad_slot_id)
        elif self.state_paging_active:
            if use_slot_tables:
                self._refresh_from_slot_tables(
                    bs, real_bs, req_pool_indices, slot_tables
                )
                state_in_blocks_by_group = {
                    gid: self.state_in_by_group[gid][bs - 1]
                    for gid in self._state_group_ids
                }
                state_out_blocks_by_group = {
                    gid: self.state_out_by_group[gid][bs - 1]
                    for gid in self._state_group_ids
                }
            else:
                # The state block resolve runs once per state group over the real
                # rows. Padded rows get pad_slot_id (-1), which state kernels skip,
                # so they never touch a live page. Validation defaults off on the
                # replay hot path (host sync); TOKENSPEED_CACHE_DEBUG=1 arms it.
                # bs==0 idle replay carries no operation-bound metadata; every row
                # is a dummy padded row, so skip the resolve entirely.
                state_in_blocks_by_group, state_out_blocks_by_group = (
                    self._replay_contract_state_blocks(
                        bs, real_bs, seq_lens, block_tables
                    )
                )

        if layout is not None:
            self._qsl_dirty[bs - 1] = True
        self.forward_metadata = MambaForwardMetadata(
            query_start_loc=(
                layout.query_start_loc
                if layout is not None
                else self.query_start_loc_list[bs - 1]
            ),
            scan_query_start_loc=(
                layout.query_start_loc
                if layout is not None
                else self.query_start_loc_list[bs - 1]
            ),
            mamba_output_indices=mamba_output_indices,
            packed_verify=layout is not None,
            state_in_blocks_by_group=state_in_blocks_by_group,
            state_out_blocks_by_group=state_out_blocks_by_group,
        )

    def _refresh_from_slot_tables(
        self,
        bs: int,
        real_bs: int,
        req_pool_indices: torch.Tensor,
        slot_tables: Mapping[str, SlotBlockTable],
    ) -> None:
        """Fill state_in/state_out tables from slot-indexed state tables."""
        gids = self._state_group_ids
        first_st = slot_tables[gids[0]]
        row_slots = (
            first_st.row_slots if first_st.row_slots is not None else req_pool_indices
        )
        if (
            self._slot_state_tables is not None
            and len(self._slot_state_table_views) == len(gids)
            and all(
                slot_tables[gid].slot_table.data_ptr()
                == self._slot_state_table_views[g].data_ptr()
                for g, gid in enumerate(gids)
            )
        ):
            stacked = self._slot_state_tables
        else:
            stacked = torch.stack(
                [slot_tables[gid].slot_table[:, :STATE_TABLE_SLOTS] for gid in gids]
            ).contiguous()
        tokens_per_req = (
            int(self.speculative_num_draft_tokens) if self.spec_num_tokens > 1 else 1
        )
        refresh_state_decode_metadata(
            stacked,
            row_slots,
            self.state_in_tables[bs - 1],
            self.state_out_tables[bs - 1],
            padded_bs=bs,
            actual_bs=real_bs,
            stopped=self._request_stopped,
            query_start_loc=None,
            tokens_per_req=tokens_per_req,
            pad_slot_id=self.pad_slot_id,
        )

    def _replay_contract_state_blocks(
        self,
        bs: int,
        real_bs: int,
        seq_lens: torch.Tensor,
        block_tables: Mapping[str, torch.Tensor],
    ) -> tuple[dict, dict]:
        """Fill the per-bs persistent state-block buffers for a decode replay.

        Fast path: one prep-tape launch resolves every group's (in, out) blocks
        straight into the persistent buffers and pads the tail (the eager
        chain is several launches per group plus copies/fills). Falls back to
        the eager chain when the tape preconditions do not hold (group count,
        debug validation, a table on the host).
        """
        gids = self._state_group_ids
        use_tape = (
            not cache_debug_enabled()
            and len(gids) <= _TAPE_MAX_STATE_GROUPS
            and all(
                gid in block_tables
                and block_tables[gid].is_cuda
                and block_tables[gid].dtype == torch.int32
                and block_tables[gid].shape[1] >= STATE_TABLE_SLOTS
                for gid in gids
            )
        )
        if use_tape:
            from tokenspeed_kernel.ops.metadata import Reg

            tape = self._replay_state_tapes[bs]
            regs = {Reg.REAL_BS: real_bs}
            for i, gid in enumerate(gids):
                rows = block_tables[gid]
                regs[Reg(Reg.PTR0 + i)] = rows
                regs[Reg(Reg.USER0 + i)] = rows.stride(0)
            tape.run(regs)
            return (
                {g: self.state_in_by_group[g][bs - 1] for g in gids},
                {g: self.state_out_by_group[g][bs - 1] for g in gids},
            )

        state_in_by = state_out_by = None
        if real_bs > 0:
            state_in_by, state_out_by = self._cache_contract_state_blocks(
                self._decode_state_tokens_before(real_bs, seq_lens),
                block_tables,
                validate=None,
            )
        in_by_group: dict[str, torch.Tensor] = {}
        out_by_group: dict[str, torch.Tensor] = {}
        for gid in gids:
            state_in_blocks = self.state_in_by_group[gid][bs - 1]
            state_out_blocks = self.state_out_by_group[gid][bs - 1]
            if real_bs > 0:
                state_in_blocks[:real_bs].copy_(state_in_by[gid][:real_bs])
                state_out_blocks[:real_bs].copy_(state_out_by[gid][:real_bs])
            if real_bs < bs:
                state_in_blocks[real_bs:].fill_(self.pad_slot_id)
                state_out_blocks[real_bs:].fill_(self.pad_slot_id)
            in_by_group[gid] = state_in_blocks
            out_by_group[gid] = state_out_blocks
        return in_by_group, out_by_group

    # ---- Forward ----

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
        """Gather the checkpoint that starts this layer's prefill scan."""
        return _prepare_cache_prefill_state_inputs(
            conv_states,
            recurrent_states,
            source_indices,
            live_indices,
            dtype=None if self._prefill_uses_state_pages else dtype,
        )

    def layer_state(
        self, layer_id: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One recurrent layer's ``(state_in, state_out, conv, ssm)``.

        ``state_in`` / ``state_out`` are the batch rows' input and output state
        pages (-1 for padding rows); ``conv`` / ``ssm`` the layer's state pools.
        """
        metadata = self.forward_metadata
        state_in_by_group = metadata.state_in_blocks_by_group
        group_id = self._state_group_for(layer_id)
        if state_in_by_group is None or group_id not in state_in_by_group:
            raise RuntimeError(
                f"state paging: layer {layer_id} resolves to group {group_id!r}, "
                "but the forward batch has no page indices for that group"
            )
        conv_states, ssm_states = self._state_components(layer_id)
        return (
            state_in_by_group[group_id],
            metadata.state_out_blocks_by_group[group_id],
            conv_states,
            ssm_states,
        )

    def fused_verify_operands(
        self, layer_id: int, a_log: torch.Tensor, dt_bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What a fused kernel needs to run one recurrent layer's target
        verify itself, in place of :meth:`forward_extend`.

        Returns ``(conv scratch [rows, *conv], scratch rows [bs * T] int32,
        replay payload [bs * T, width])``: token ``t`` of request ``r`` writes
        its conv window to scratch row ``r * (T + 1) + 1 + t`` and its
        ``[k | v | a | b]`` to payload row ``r * T + t``, as the regular verify
        does; the post-verify commit then reads them. It also stores the
        layer's replay parameters on first use, as the regular verify does.

        Raises:
            RuntimeError: Not a target verify with ReplaySSM.
        """
        metadata = self.forward_metadata
        replay = self._gdn_replay
        if (
            metadata.mamba_output_indices is None
            or not self.replay_ssm
            or replay is None
        ):
            raise RuntimeError("a fused verify needs a target verify with ReplaySSM")
        slot = replay.layer_ids.index(layer_id)
        if layer_id not in replay.initialized_layers:
            # Model-static; copied once during warmup, before graph capture.
            replay.parameters[slot, 0].copy_(a_log)
            replay.parameters[slot, 1].copy_(dt_bias)
            replay.initialized_layers.add(layer_id)
        grid = metadata.mamba_output_indices
        return (
            self._verify_scratch[layer_id][0],
            grid.reshape(-1),
            replay.payload[slot, : grid.numel()],
        )

    def _layer_decay_lower_bound(self, kwargs: dict) -> float | None:
        """The decay floor a layer's scan uses.

        The ReplaySSM commit, the pending-state commit and the kernel traits
        all use the backend's floor, so a layer must pass that same floor.
        """
        if "lower_bound" not in kwargs:
            return self._decay_lower_bound
        lower_bound = kwargs["lower_bound"]
        if lower_bound != self._decay_lower_bound:
            raise ValueError(
                f"layer decay lower_bound={lower_bound} disagrees with backend "
                f"decay_lower_bound={self._decay_lower_bound}"
            )
        return lower_bound

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        bs: int,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        # Multi-token decode (target verify or drafter compound) reuses
        # the multi-token kernel path in forward_extend. `q` is None for
        # hybrid linear-attn layers; the token count comes from mixed_qkv.
        q_len_per_req = kwargs["mixed_qkv"].shape[0] // bs if bs > 0 else 1
        if q_len_per_req > 1 or self.deferred_state_commit:
            kwargs.setdefault("seq_len", kwargs["mixed_qkv"].shape[0])
            return self.forward_extend(
                q,
                k,
                v,
                layer,
                token_to_kv_pool,
                bs,
                forward_mode=ForwardMode.DECODE,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )

        mixed_qkv = kwargs["mixed_qkv"]
        conv_weights = kwargs["conv_weights"]
        bias = kwargs["bias"]
        activation = kwargs["activation"]
        key_dim = kwargs["key_dim"]
        value_dim = kwargs["value_dim"]
        attn_tp_size = kwargs["attention_tp_size"]
        head_k_dim = kwargs["head_k_dim"]
        head_v_dim = kwargs["head_v_dim"]
        a = kwargs.get("a")
        b = kwargs.get("b")
        f_a_out = kwargs.get("f_a_out")
        f_b_weight = kwargs.get("f_b_weight")
        g_raw = kwargs.get("g_raw")
        beta_raw = kwargs.get("beta_raw")
        gate_lower_bound = self._layer_decay_lower_bound(kwargs)
        n = self._num_householder
        if "num_householder" in kwargs and kwargs["num_householder"] != n:
            raise ValueError(
                f"layer num_householder={kwargs['num_householder']} disagrees "
                f"with backend num_householder={n}"
            )
        A_log = kwargs["A_log"]
        dt_bias = kwargs["dt_bias"]
        D = kwargs.get("D")
        layer_id = kwargs["layer_id"]
        output_norm = kwargs.get("output_norm")

        # Read the page holding position n-1 and write the page holding
        # position n. Padding rows use -1 and are skipped by both kernels.
        state_in_blocks, state_out_blocks, conv_states, ssm_states = self.layer_state(
            layer_id
        )
        read_indices = state_in_blocks

        fused_out = self._decode(
            mixed_qkv,
            conv_weights,
            conv_states,
            ssm_states,
            read_indices,
            state_out_blocks,
            f_a_out=f_a_out,
            f_b_weight=f_b_weight,
            beta_raw=beta_raw,
            A_log=A_log,
            dt_bias=dt_bias,
            value_dim=value_dim,
            attn_tp_size=attn_tp_size,
            head_v_dim=head_v_dim,
            lower_bound=gate_lower_bound,
        )
        if fused_out is not None:
            return apply_kda_output_norm(fused_out, output_norm)

        # Stride-aware decoders consume packed projection views directly.
        # Otherwise a family whose model hands over projection views makes them
        # dense here, and the shared fallback keeps its compact input layout.
        if not self._decode_packed_qkv_views:
            mixed_qkv, a, b = self._pack_projection(mixed_qkv, a, b)
            mixed_qkv = mixed_qkv.contiguous()
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            conv_weights,
            bias,
            activation,
            conv_state_indices=read_indices,
            output_state_indices=state_out_blocks.view(-1, 1),
            parent_indices=None,
            ready_history_row_step=None,
        )

        q_split_dim = key_dim // attn_tp_size
        k_split_dim = q_split_dim * n
        v_split_dim = (value_dim // attn_tp_size) * n
        query, key, value = torch.split(
            mixed_qkv,
            [q_split_dim, k_split_dim, v_split_dim],
            dim=-1,
        )
        seq_len = query.shape[0]
        num_heads = q_split_dim // head_k_dim
        num_value_heads = (value_dim // attn_tp_size) // head_v_dim
        # [B, 1, H, K] / [B, 1, H, (n,) K] / [B, 1, HV, (n,) V]: B=this decode
        # step's request count, T=1. gdn_decode_step's K-last state pool means
        # no transpose is needed between this call and the pool/state-slab.
        query = query.view(seq_len, 1, num_heads, head_k_dim)
        if n == 1:
            key = key.view(seq_len, 1, num_heads, head_k_dim)
            value = value.view(seq_len, 1, num_value_heads, head_v_dim)
        else:
            key = key.view(seq_len, 1, num_heads, n, head_k_dim)
            value = value.view(seq_len, 1, num_value_heads, n, head_v_dim)

        core_attn_out = self._decode_scan(
            query,
            key,
            value,
            ssm_states,
            read_indices,
            state_out_blocks,
            A_log=A_log,
            dt_bias=dt_bias,
            D=D,
            a=a,
            b=b,
            g_raw=g_raw,
            f_a_out=f_a_out,
            f_b_weight=f_b_weight,
            beta_raw=beta_raw,
            lower_bound=gate_lower_bound,
        )
        return apply_kda_output_norm(core_attn_out, output_norm)

    def _decode(
        self,
        mixed_qkv: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        read_indices: torch.Tensor,
        write_indices: torch.Tensor,
        *,
        f_a_out: torch.Tensor | None,
        f_b_weight: torch.Tensor | None,
        beta_raw: torch.Tensor | None,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        value_dim: int,
        attn_tp_size: int,
        head_v_dim: int,
        lower_bound: float | None,
    ) -> torch.Tensor | None:
        """Whole-step decode attempt; ``None`` falls through to the shared flow.

        Sits before the conv update because a family's kernel may absorb it.

        GDN has no fused conv+gate+scan kernel, so the base returns None and
        the caller runs the shared conv update / qkv split / scan flow. KDA
        uses deferred retained verification for one-token decode and does
        not enter this hook.

        Args:
            mixed_qkv: Packed ``[T, key+key+value]`` conv input.
            conv_weights: Depthwise conv filters.
            conv_states: Conv-window component of this layer's state slab.
            ssm_states: Recurrent component of this layer's state slab.
            read_indices: Per-request state page holding position n-1.
            write_indices: Per-request state page receiving position n.
            f_a_out: Low-rank gate activation (KDA); None on GDN.
            f_b_weight: Second gate projection consumed inside the fusion.
            beta_raw: Raw per-head beta logits (KDA).
            A_log: Per-channel decay parameter.
            dt_bias: Per-channel timestep bias.
            value_dim: Pre-TP value width, used to derive the head count.
            attn_tp_size: Attention tensor-parallel size.
            head_v_dim: Value head dimension.
            lower_bound: KDA decay clamp.

        Returns:
            The layer output when a fused kernel ran, else None.
        """
        return None

    def _decode_scan(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        ssm_states: torch.Tensor,
        read_indices: torch.Tensor,
        write_indices: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        D: torch.Tensor | None,
        a: torch.Tensor | None,
        b: torch.Tensor | None,
        g_raw: torch.Tensor | None,
        f_a_out: torch.Tensor | None,
        f_b_weight: torch.Tensor | None,
        beta_raw: torch.Tensor | None,
        lower_bound: float | None,
    ) -> torch.Tensor:
        """Single-token recurrent scan over the split, conv'd projections.

        GDN consumes scalar-per-head decay ``a``/``b`` through
        ``gdn_decode_step`` and returns ``[1, B, Hv, V]``. KDA uses deferred
        retained verification and does not enter this scan.

        Args:
            query: ``[B, 1, H, K]`` conv'd, split query.
            key: ``[B, 1, H, K]`` conv'd, split key.
            value: ``[B, 1, Hv, V]`` conv'd, split value.
            ssm_states: Recurrent component of this layer's state slab.
            read_indices: Per-request state page holding position n-1.
            write_indices: Per-request state page receiving position n.
            A_log: Per-channel decay parameter.
            dt_bias: Per-channel timestep bias.
            D: Mamba2 per-head skip coefficient; None for GDN and KDA.
            a: GDN scalar-per-head decay input.
            b: GDN scalar-per-head beta input.
            g_raw: KDA per-channel gate, when the model precomputed it.
            f_a_out: KDA low-rank gate activation (gate GEMV source).
            f_b_weight: KDA second gate projection.
            beta_raw: KDA raw per-head beta logits.
            lower_bound: KDA decay clamp.

        Returns:
            ``[1, B, Hv, V]`` layer output.
        """
        _reject_skip_term(D)
        n = self._num_householder
        b_in = (
            b.unsqueeze(1) if n == 1 else b.view(query.shape[0], 1, value.shape[2], n)
        )
        core_attn_out = gdn_decode_step(
            q=query,
            k=key,
            v=value,
            A_log=A_log,
            a=a.unsqueeze(1),
            dt_bias=dt_bias,
            b=b_in,
            initial_state=ssm_states,
            initial_state_indices=read_indices,
            num_householder=n,
            decay_lower_bound=lower_bound,
            # Write to the out page, not the possibly shared input page.
            output_state_indices=write_indices,
            use_qk_l2norm=True,
        )
        # [B, 1, Hv, V] (pool/indices-major) -> [1, B, Hv, V], this backend's
        # decode-output convention (matches gdn_chunk_prefill's B=1-leading out).
        return core_attn_out.transpose(0, 1)

    def _forward_mixed_state(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        bs: int,
        save_kv_cache: bool,
        kwargs: dict,
    ) -> torch.Tensor:
        metadata = self._mixed_forward_metadata
        original_metadata = self.forward_metadata
        outputs = []
        token_inputs = ("mixed_qkv", "a", "b", "g_raw", "f_a_out", "beta_raw")
        segments = (
            (
                0,
                metadata.prefill_tokens,
                metadata.num_extends,
                metadata.prefill,
                ForwardMode.EXTEND,
            ),
            (
                metadata.prefill_tokens,
                metadata.prefill_tokens
                + (bs - metadata.num_extends) * self.spec_num_tokens,
                bs - metadata.num_extends,
                metadata.decode,
                ForwardMode.DECODE,
            ),
        )
        try:
            for begin, end, rows, part_metadata, mode in segments:
                if not rows:
                    continue
                inputs = dict(kwargs, seq_len=end - begin)
                for name in token_inputs:
                    value = inputs.get(name)
                    if value is not None:
                        inputs[name] = value[begin:end]
                output_norm = inputs.get("output_norm")
                if output_norm is not None:
                    inputs["output_norm"] = output_norm.rows(begin, end)
                self.forward_metadata = part_metadata
                output = self.forward_extend(
                    q,
                    k,
                    v,
                    layer,
                    token_to_kv_pool,
                    rows,
                    forward_mode=mode,
                    save_kv_cache=save_kv_cache,
                    **inputs,
                )
                if output.ndim == 4:
                    output = output.squeeze(0)
                # With an output norm the extend rows come back normed as
                # [tokens, Hv * V]; GDN's verify rows are still [tokens, Hv, V]
                # here (KDA's are already flat). Flatten the heads so the MIXED
                # output keeps the EXTEND layout a prefill graph captured.
                if output_norm is not None:
                    output = output.flatten(1)
                outputs.append(output)
        finally:
            self.forward_metadata = original_metadata
        output = torch.cat(outputs, dim=0)
        padding = kwargs["seq_len"] - output.shape[0]
        if padding:
            output = torch.cat((output, output.new_zeros((padding, *output.shape[1:]))))
        return output

    def _verify_conv_from_ring(
        self,
        mixed_qkv: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        read_indices: torch.Tensor,
        write_indices: torch.Tensor,
        *,
        layer_id: int,
        batch_size: int,
        verify_width: int,
        activation: str | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Return mixed QKV from the retained convolution ring.

        Return None to use the ordinary verify scratch.
        """
        return None

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: PagedAttention,
        token_to_kv_pool,
        bs: int,
        forward_mode: ForwardMode,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        if forward_mode.is_mixed() and self._mixed_forward_metadata is not None:
            return self._forward_mixed_state(
                q, k, v, layer, token_to_kv_pool, bs, save_kv_cache, kwargs
            )

        mixed_qkv = kwargs["mixed_qkv"]
        conv_weights = kwargs["conv_weights"]
        bias = kwargs["bias"]
        activation = kwargs["activation"]
        key_dim = kwargs["key_dim"]
        value_dim = kwargs["value_dim"]
        attn_tp_size = kwargs["attention_tp_size"]
        head_k_dim = kwargs["head_k_dim"]
        head_v_dim = kwargs["head_v_dim"]
        # Gating inputs are family-specific and are consumed by the scan seams:
        # scalar-per-head a/b here, a per-channel gate plus raw beta logits in
        # the subclass (A_log / dt_bias are per-channel for both).
        a = kwargs.get("a")
        b = kwargs.get("b")
        g_raw = kwargs.get("g_raw")
        f_a_out = kwargs.get("f_a_out")
        f_b_weight = kwargs.get("f_b_weight")
        beta_raw = kwargs.get("beta_raw")
        gate_lower_bound = self._layer_decay_lower_bound(kwargs)
        n = self._num_householder
        if "num_householder" in kwargs and kwargs["num_householder"] != n:
            raise ValueError(
                f"layer num_householder={kwargs['num_householder']} disagrees "
                f"with backend num_householder={n}"
            )
        A_log = kwargs["A_log"]
        dt_bias = kwargs["dt_bias"]
        D = kwargs.get("D")
        layer_id = kwargs["layer_id"]
        seq_len = kwargs["seq_len"]
        output_norm = kwargs.get("output_norm")

        is_target_verify = (
            forward_mode.is_decode_or_idle() and self.deferred_state_commit
        )

        query_start_loc = self.forward_metadata.query_start_loc
        if is_target_verify and self.forward_metadata.packed_verify:
            return self._forward_packed_verify(
                mixed_qkv,
                conv_weights,
                bias,
                activation,
                a,
                b,
                A_log,
                dt_bias,
                layer_id=layer_id,
                key_dim=key_dim // attn_tp_size,
                value_dim=value_dim // attn_tp_size,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                output_norm=output_norm,
                D=D,
            )

        conv_replay = None
        conv_rows = None
        conv_qkv = None
        conv_l2norm_head_dim = None
        prefill_conv = None
        if (
            is_target_verify
            and n > 1
            and self.replay_ssm
            and self.tree_verify is not None
        ):
            # Only GDN captures tree replay payloads; the recipe stages a GDP
            # tree's states instead of enabling ReplaySSM.
            raise NotImplementedError(
                f"num_householder={n} has no ReplaySSM draft-tree verify"
            )
        if is_target_verify:
            # Verify scratch rows keep the full tree's spacing; a single
            # request may verify fewer leading nodes (a narrower decode graph).
            window = self.speculative_num_draft_tokens
            batch_size = bs
            draft_token_num = seq_len // batch_size
            if draft_token_num != window and batch_size != 1:
                raise ValueError(
                    f"a {draft_token_num}-node verify of a {window}-node tree "
                    f"needs one request, got {batch_size}"
                )
            verify_traits = self._verify_kernel_traits(draft_token_num)
            state_in_blocks, state_out_blocks, conv_comp, ssm_comp = self.layer_state(
                layer_id
            )
            fused_out = self._verify(
                mixed_qkv,
                conv_weights,
                conv_comp,
                ssm_comp,
                state_in_blocks,
                layer_id=layer_id,
                bias=bias,
                g_raw=g_raw,
                f_a_out=f_a_out,
                f_b_weight=f_b_weight,
                beta_raw=beta_raw,
                A_log=A_log,
                dt_bias=dt_bias,
                batch_size=batch_size,
                draft_token_num=draft_token_num,
                value_dim=value_dim,
                attn_tp_size=attn_tp_size,
                head_v_dim=head_v_dim,
                lower_bound=gate_lower_bound,
                output_norm=output_norm,
            )
            if fused_out is not None:
                return fused_out
            output_indices = self.forward_metadata.mamba_output_indices
            conv_out = output_indices[:batch_size, :draft_token_num]
            ring_output = self._verify_conv_from_ring(
                mixed_qkv,
                conv_weights,
                conv_comp,
                state_in_blocks,
                state_out_blocks,
                layer_id=layer_id,
                batch_size=batch_size,
                verify_width=draft_token_num,
                activation=activation,
                bias=bias,
            )
            if ring_output is not None:
                mixed_qkv = ring_output
                conv_rows = ring_output.view(batch_size, draft_token_num, -1)
                ssm_scratch = None
                state_in_blocks = state_out_blocks
            else:
                conv_scratch, ssm_scratch = self._verify_scratch[layer_id]
                if self.tree_verify is None and self._verify_conv_writes_rows:
                    # A chain's conv update reads the projection view and writes dense
                    # q/k/v rows and the ReplaySSM payload: no pack and no split. The
                    # verify kernels read the gates as projection views.
                    if self.replay_ssm:
                        conv_replay = self._replay_inputs(
                            layer_id, seq_len, a, b, A_log=A_log, dt_bias=dt_bias
                        )
                    conv_rows = mixed_qkv.new_empty(mixed_qkv.shape).view(
                        batch_size, draft_token_num, -1
                    )
                # Read the committed window and write per-position states into the
                # verify scratch. The accepted position is committed afterward.
                first_state_layer = layer_id == self._state_layer_ids()[0]
                if first_state_layer:
                    self._seed_verify_scratch_batched(
                        batch_size,
                        window,
                        reads_committed=verify_traits.reads_committed_recurrent_state,
                    )
                # The first convolution waits for the seed of every layer.
                # Later chain layers can read their rows during the projection.
                ready_history_row_step = None
                conv_read = None
                if conv_rows is not None and not first_state_layer:
                    ready_history_row_step = window + 1
                else:
                    conv_read = self._verify_scratch_base_rows(batch_size, window)
                conv_states = conv_scratch
                # shouldn't use contiguous here, because causal_conv1d_update
                # support input non-contiguous
                mixed_qkv_reshaped = mixed_qkv.view(
                    batch_size, draft_token_num, -1
                ).transpose(1, 2)
                mixed_qkv_processed = causal_conv1d_update(
                    mixed_qkv_reshaped,
                    conv_states,
                    conv_weights,
                    bias,
                    activation,
                    conv_state_indices=conv_read,
                    ready_history_row_step=ready_history_row_step,
                    output_state_indices=conv_out,
                    parent_indices=self._tree_parents(batch_size, draft_token_num),
                    out=None if conv_rows is None else conv_rows.transpose(1, 2),
                    replay_payload=conv_replay,
                )
                # needn't contiguous here.
                mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
        else:
            state_in_blocks, state_out_blocks, conv_states, ssm_states = (
                self.layer_state(layer_id)
            )
            recurrent_state, has_initial_states = self._prepare_prefill_state_inputs(
                layer_id,
                conv_states,
                ssm_states,
                state_in_blocks,
                state_out_blocks,
                dtype=self._prefill_state_dtype(ssm_states.dtype),
            )
            conv_cache_indices = state_out_blocks
            extend_seq_lens_cpu = self.forward_metadata.extend_seq_lens_cpu

            # Zero padded rows so garbage can't reach recurrent state (see scrub_padding_tail).
            num_real_tokens = seq_len
            if extend_seq_lens_cpu is not None:
                num_real_tokens = self.forward_metadata.prefill_token_extent
                self.forward_metadata.scrub_padding(
                    mixed_qkv, a, b, g_raw, f_a_out, beta_raw
                )

            checkpoints = self.forward_metadata.state_checkpoints
            if checkpoints is not None:
                # The conv state at a checkpoint is the window of the
                # conv's inputs just before it (oldest first). The masked
                # writer skips the -1 blocks of capacity metadata's unused
                # checkpoint slots.
                window = conv_states.shape[-1]
                rows = checkpoints.token_index.unsqueeze(1) + torch.arange(
                    -window, 0, device=checkpoints.token_index.device
                )
                store_state_rows(
                    mixed_qkv[rows].transpose(1, 2).unsqueeze(1),
                    conv_states.unsqueeze(1),
                    checkpoints.blocks_by_group[self._state_group_for(layer_id)],
                )

            mixed_qkv_t = mixed_qkv.transpose(0, 1)
            conv_metadata = self._eager_prefill_metadata().conv_prefill_metadata
            prefill_conv = self._fused_prefill_conv(
                mixed_qkv,
                conv_weights,
                bias,
                activation,
                conv_states=conv_states,
                blocks=conv_cache_indices,
                has_history=has_initial_states,
            )
            if (
                prefill_conv is None
                and n == 1
                and not self._prefill_supports_strided_qkv()
                and _prefill_conv_writes_qkv(
                    key_dim // attn_tp_size, value_dim // attn_tp_size
                )
            ):
                # The convolution writes q, k and v rows directly; no split pass.
                if self._prefill_scan_normalizes_qk() and (
                    causal_conv1d_qkv_l2norm_supported(
                        mixed_qkv_t,
                        conv_weights,
                        bias,
                        conv_states,
                        l2norm_head_dim=head_k_dim,
                        prefill_metadata=conv_metadata,
                    )
                ):
                    conv_l2norm_head_dim = head_k_dim
                conv_qkv = tuple(
                    rows[:seq_len]
                    for rows in causal_conv1d_qkv_fn(
                        mixed_qkv_t,
                        conv_weights,
                        bias,
                        activation=activation,
                        conv_states=conv_states,
                        has_initial_state=has_initial_states,
                        cache_indices=conv_cache_indices,
                        query_start_loc=query_start_loc,
                        prefill_metadata=conv_metadata,
                        key_dim=key_dim // attn_tp_size,
                        l2norm_head_dim=conv_l2norm_head_dim,
                    )
                )
                if extend_seq_lens_cpu is not None:
                    self.forward_metadata.scrub_padding(*conv_qkv)
            elif prefill_conv is None:
                mixed_qkv = causal_conv1d_fn(
                    mixed_qkv_t,
                    conv_weights,
                    bias,
                    activation=activation,
                    conv_states=conv_states,
                    has_initial_state=has_initial_states,
                    cache_indices=conv_cache_indices,
                    query_start_loc=query_start_loc,
                    prefill_metadata=conv_metadata,
                ).transpose(0, 1)[:seq_len]
                if extend_seq_lens_cpu is not None:
                    # The conv leaves padding rows unset; a capacity scan reads them.
                    self.forward_metadata.scrub_padding(mixed_qkv)

        key_split_dim = key_dim // attn_tp_size
        value_split_dim = value_dim // attn_tp_size
        num_heads = key_split_dim // head_k_dim
        num_value_heads = value_split_dim // head_v_dim

        replay_inputs = None
        if is_target_verify and self.replay_ssm and conv_replay is None:
            replay_inputs = self._replay_inputs(
                layer_id, seq_len, a, b, A_log=A_log, dt_bias=dt_bias
            )

        # GDN's chunked tree verify (no node states) fills the replay payload as it reads k/v/a/b.
        scan_replay = None
        if (
            replay_inputs is not None
            and self._verify_scan_writes_replay
            and self.tree_verify is not None
            and self._verify_node_states(batch_size, draft_token_num) is None
        ):
            scan_replay, replay_inputs = replay_inputs[0], None
        # Scans supporting strided QKV consume views of the convolution output,
        # or of the projection rows when they apply the convolution themselves.
        # Replay payloads still need the split kernel to save recovery inputs.
        verify_reads_packed_qkv = is_target_verify and (
            verify_traits.packed_qkv_views
            or scan_replay is not None
            or conv_rows is not None
        )
        prefill_reads_packed_qkv = not is_target_verify and (
            self._prefill_supports_strided_qkv() or prefill_conv is not None
        )
        reads_packed_qkv = (
            (verify_reads_packed_qkv or prefill_reads_packed_qkv)
            and replay_inputs is None
            and mixed_qkv.stride(-1) == 1
        )
        if conv_qkv is not None:
            query, key, value = (
                rows.view(1, seq_len, -1, head_dim)
                for rows, head_dim in zip(
                    conv_qkv, (head_k_dim, head_k_dim, head_v_dim)
                )
            )
        elif reads_packed_qkv:
            query, key, value = _packed_qkv_views(
                mixed_qkv,
                num_q_heads=num_heads,
                num_k_heads=num_heads,
                num_v_heads=num_value_heads,
                head_q=head_k_dim,
                head_k=head_k_dim,
                head_v=head_v_dim,
                num_householder=n,
            )
        else:
            if n > 1:
                # The split kernel and its replay payload are n == 1 only.
                raise NotImplementedError(
                    f"num_householder={n} needs packed q/k/v views without a "
                    "replay payload"
                )
            valid_tokens = (
                query_start_loc[-1:]
                if current_platform().is_hopper and not is_target_verify
                else None
            )
            query, key, value = fused_qkv_split_gdn_prefill(
                mixed_qkv,
                num_q_heads=num_heads,
                num_k_heads=num_heads,
                num_v_heads=num_value_heads,
                head_q=head_k_dim,
                head_k=head_k_dim,
                head_v=head_v_dim,
                replay=replay_inputs,
                valid_tokens=valid_tokens,
            )

        if is_target_verify:
            # The verify scan returns the normed output.
            return self._verify_scan(
                query,
                key,
                value,
                ssm_comp,
                ssm_scratch,
                state_in_blocks,
                conv_out,
                layer_id=layer_id,
                A_log=A_log,
                dt_bias=dt_bias,
                D=D,
                a=a,
                b=b,
                g_raw=g_raw,
                f_a_out=f_a_out,
                f_b_weight=f_b_weight,
                beta_raw=beta_raw,
                batch_size=batch_size,
                draft_token_num=draft_token_num,
                seq_len=seq_len,
                lower_bound=gate_lower_bound,
                replay_payload=scan_replay,
                output_norm=output_norm,
            )
        else:
            metadata = self.forward_metadata
            scan_query_start_loc = metadata.scan_query_start_loc
            if extend_seq_lens_cpu is not None:
                set_total_chunks_hint(extend_seq_lens_cpu, scan_query_start_loc)
            elif forward_mode.is_decode_or_idle() and bs > 0:
                # A multi-token draft decode: bind the host chunk count to the
                # offsets this scan reads, right before it plans, so another
                # backend's metadata never replaces it. Padded rows span zero
                # tokens; prepare_chunk_indices pins their chunks to the last row.
                set_total_chunks_hint_uniform(bs, seq_len // bs, scan_query_start_loc)
            core_attn_out, last_recurrent_state = self._prefill_scan(
                query,
                key,
                value,
                recurrent_state,
                scan_query_start_loc,
                layer_id=layer_id,
                A_log=A_log,
                dt_bias=dt_bias,
                D=D,
                a=a,
                b=b,
                g_raw=g_raw,
                f_a_out=f_a_out,
                f_b_weight=f_b_weight,
                beta_raw=beta_raw,
                seq_len=seq_len,
                num_real_tokens=num_real_tokens,
                lower_bound=gate_lower_bound,
                qk_l2norm=conv_l2norm_head_dim is None,
                cu_seqlens_cpu=metadata.cu_extend_seq_lens_cpu,
                state_checkpoints=metadata.scan_state_checkpoints,
                conv=prefill_conv,
            )
            # Scans with dense state return rows for the masked writer. Scans
            # with state pages already wrote the live slots in place.
            if last_recurrent_state is not None:
                store_state_rows(last_recurrent_state, ssm_states, state_out_blocks)
            if metadata.state_checkpoints is not None:
                store_state_rows(
                    metadata.scan_state_checkpoints.states[
                        metadata.scan_checkpoint_rows
                    ],
                    ssm_states,
                    metadata.state_checkpoints.blocks_by_group[
                        self._state_group_for(layer_id)
                    ],
                )
            if extend_seq_lens_cpu is not None:
                # Padded output rows hold the dummy scan's results (or nothing);
                # the outer forward reads the whole bucket.
                self.forward_metadata.scrub_padding(
                    core_attn_out[0] if core_attn_out.ndim == 4 else core_attn_out
                )

        return apply_kda_output_norm(core_attn_out, output_norm)

    def _forward_packed_verify(
        self,
        mixed_qkv,
        conv_weights,
        bias,
        activation,
        a,
        b,
        A_log,
        dt_bias,
        *,
        layer_id,
        key_dim,
        value_dim,
        head_k_dim,
        head_v_dim,
        output_norm,
        D,
    ):
        """CSR target verify; private state keeps its fixed W scratch coordinates."""
        _reject_skip_term(D)
        metadata = self.forward_metadata
        indptr = metadata.query_start_loc
        bs, width = indptr.numel() - 1, self.speculative_num_draft_tokens
        capacity = mixed_qkv.shape[0]
        state_in, _, _, ssm_comp = self.layer_state(layer_id)
        conv_scratch, ssm_scratch = self._verify_scratch[layer_id]
        read_committed = self.replay_ssm or self._verify_reads_committed_recurrent_state
        if layer_id == self._state_layer_ids()[0]:
            self._seed_verify_scratch_batched(bs, width, reads_committed=read_committed)
        bases = self._verify_scratch_base_rows(bs, width)
        output_indices = metadata.mamba_output_indices
        conv_replay = (
            self._replay_inputs(layer_id, capacity, a, b, A_log=A_log, dt_bias=dt_bias)
            if self.replay_ssm
            else None
        )
        rows = causal_conv1d_packed_verify(
            mixed_qkv,
            conv_scratch,
            conv_weights,
            bias,
            activation,
            query_start_loc=indptr,
            conv_state_indices=bases,
            output_state_indices=output_indices,
            replay_payload=conv_replay,
        )
        q, k, v = _packed_qkv_views(
            rows,
            num_q_heads=key_dim // head_k_dim,
            num_k_heads=key_dim // head_k_dim,
            num_v_heads=value_dim // head_v_dim,
            head_q=head_k_dim,
            head_k=head_k_dim,
            head_v=head_v_dim,
        )
        result = gdn_decode_packed(
            q,
            k,
            v,
            A_log=A_log,
            a=a.reshape(1, capacity, -1),
            dt_bias=dt_bias,
            b=b.reshape(1, capacity, -1),
            initial_state=ssm_comp if read_committed else ssm_scratch,
            initial_state_indices=state_in[:bs] if read_committed else bases,
            output_state=None if self.replay_ssm or not read_committed else ssm_scratch,
            output_state_indices=None if self.replay_ssm else output_indices,
            query_start_loc=indptr,
            verify_width=width,
        )
        if output_norm is None:
            return result
        return apply_kda_output_norm(result, output_norm).view(
            1, capacity, -1, head_v_dim
        )

    def _replay_inputs(
        self,
        layer_id: int,
        seq_len: int,
        a: torch.Tensor,
        b: torch.Tensor | None,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return this layer's ReplaySSM payload rows and their gate rows.

        Overrides may return None when retained records hold the replay inputs.
        In that case, verify receives no separate replay payload.
        """
        replay = self._gdn_replay
        layer_slot = replay.layer_ids.index(layer_id)
        # Model-static A_log and dt_bias copy once per layer in warmup, so capture records no copy.
        if layer_id not in replay.initialized_layers:
            replay.parameters[layer_slot, 0].copy_(A_log)
            replay.parameters[layer_slot, 1].copy_(dt_bias)
            replay.initialized_layers.add(layer_id)
        # A family without a beta gate (Mamba2) repeats a in the unused b slot.
        payload_rows = seq_len
        if self.forward_metadata.packed_verify:
            payload_rows = (
                self.forward_metadata.query_start_loc.numel() - 1
            ) * self.speculative_num_draft_tokens
        return (
            replay.payload[layer_slot, :payload_rows],
            a.view(seq_len, -1),
            (a if b is None else b).view(seq_len, -1),
        )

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
    ) -> torch.Tensor | None:
        """Whole-round verify attempt; ``None`` falls through to the shared flow.

        Runs before the caller accesses per-position scratch.

        GDN has no fused verify kernel, so the base returns None and the caller
        seeds the verify scratch and runs the shared conv update. KDA overrides
        this to prepare its convolution and gate inputs and run verification.
        Its retained path reconstructs the accepted endpoint without seeding
        a state tape and raises if the configuration is unsupported.

        Args:
            mixed_qkv: Packed ``[T, key+key+value]`` conv input.
            conv_weights: Depthwise conv filters.
            conv_comp: Conv-window component of this layer's state slab.
            ssm_comp: Recurrent component of this layer's state slab.
            state_in_blocks: Per-request committed-state page ids.
            layer_id: Model layer whose verify payload is being processed.
            bias: Optional convolution bias before activation.
            g_raw: Precomputed raw per-channel gate (KDA), when supplied.
            f_a_out: Low-rank gate activation (KDA); None on GDN.
            f_b_weight: Second gate projection consumed inside the fusion.
            beta_raw: Raw per-head beta logits (KDA).
            A_log: Per-channel decay parameter.
            dt_bias: Per-channel timestep bias.
            batch_size: Requests in this verify round.
            draft_token_num: Verified positions per request.
            value_dim: Pre-TP value width, used to derive the head count.
            attn_tp_size: Attention tensor-parallel size.
            head_v_dim: Value head dimension.
            lower_bound: KDA decay clamp.
            output_norm: KDA's gated output norm, applied to the returned
                output; None returns the attention output.

        Returns:
            The layer output when a fused kernel ran, else None.
        """
        return None

    def _pending_replay_descriptor(
        self, layer_id: int, batch: int
    ) -> GdnPendingReplay | GdnRetainedReplay | GdnFlashInferReplay | None:
        return None

    def _verify_scan(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        ssm_comp: torch.Tensor,
        ssm_scratch: torch.Tensor | None,
        state_in_blocks: torch.Tensor,
        output_indices: torch.Tensor,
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
        batch_size: int,
        draft_token_num: int,
        seq_len: int,
        lower_bound: float | None,
        replay_payload: torch.Tensor | None,
        output_norm: KdaOutputNorm | None,
    ) -> torch.Tensor:
        """Per-position recurrent scan of a target-verify round.

        The scratch fallback writes one recurrent state per draft position so
        ``commit_verified_state`` can publish the accepted one. ReplaySSM reads
        the committed slab directly, suppresses speculative state writes, and
        reconstructs the accepted prefix during commit.

        Args:
            query: ``[1, seq_len, H, K]`` conv'd, split query.
            key: ``[1, seq_len, H, K]`` conv'd, split key.
            value: ``[1, seq_len, Hv, V]`` conv'd, split value.
            ssm_comp: Recurrent component of this layer's state slab.
            ssm_scratch: Per-position recurrent verify scratch, or None on
                ReplaySSM.
            state_in_blocks: Per-request committed-state page ids.
            output_indices: ``[bs, T]`` verify scratch row grid (the leading
                ``T`` columns of the tree's grid on a narrower verify).
            layer_id: Layer whose previous accepted state the scan may consume.
            A_log: Per-channel decay parameter.
            dt_bias: Per-channel timestep bias.
            D: Mamba2 per-head skip coefficient; None for GDN and KDA.
            a: GDN scalar-per-head decay input.
            b: GDN scalar-per-head beta input.
            g_raw: KDA per-channel gate, when the model precomputed it.
            f_a_out: KDA low-rank gate activation (gate GEMV source).
            f_b_weight: KDA second gate projection.
            beta_raw: KDA raw per-head beta logits.
            batch_size: Requests in this verify round.
            draft_token_num: Verified positions per request.
            seq_len: Total tokens in the round (``batch_size * T``).
            lower_bound: KDA decay clamp.
            replay_payload: ``[seq_len, width]`` ReplaySSM payload the scan
                fills with each token's k, v, a and b, or None when the split
                filled it.
            output_norm: The layer's gated output norm, or None. The verify
                kernel applies it where it can (``_verify_fuses_output_norm``),
                else the scan applies it after the kernel.

        Returns:
            ``[1, seq_len, Hv, V]`` layer output, normed by ``output_norm``
            whether the kernel or the scan applied it.
        """
        _reject_skip_term(D)
        n = self._num_householder
        num_heads = query.shape[2]
        head_k_dim = query.shape[3]
        num_value_heads = value.shape[2]
        head_v_dim = value.shape[-1]
        # Request-major varlen layout: [B, T, H, (n,) D] is a plain view, no movement.
        query_b = query.view(batch_size, draft_token_num, num_heads, head_k_dim)
        if n == 1:
            key_b = key.view(batch_size, draft_token_num, num_heads, head_k_dim)
            value_b = value.view(
                batch_size, draft_token_num, num_value_heads, head_v_dim
            )
            b_b = b.view(batch_size, draft_token_num, num_value_heads)
        else:
            key_b = key.view(batch_size, draft_token_num, num_heads, n, head_k_dim)
            value_b = value.view(
                batch_size, draft_token_num, num_value_heads, n, head_v_dim
            )
            b_b = b.view(batch_size, draft_token_num, num_value_heads, n)
        a_b = a.view(batch_size, draft_token_num, num_value_heads)

        traits = self._verify_kernel_traits(draft_token_num)
        intermediate_states = None
        output_state = None
        if self.replay_ssm:
            initial_state = ssm_comp
            initial_indices = state_in_blocks[:batch_size]
            output_state_indices = None
            intermediate_states = self._verify_node_states(batch_size, draft_token_num)
        elif traits.reads_committed_recurrent_state:
            # Read the committed page in place and stage each position's state
            # in the scratch: no seed copy of the committed state.
            initial_state = ssm_comp
            initial_indices = state_in_blocks[:batch_size]
            output_state_indices = output_indices
            output_state = ssm_scratch
        else:
            initial_state = ssm_scratch
            initial_indices = self._verify_scratch_base_rows(
                batch_size, self.speculative_num_draft_tokens
            )
            output_state_indices = output_indices
        pending_replay = self._pending_replay_descriptor(layer_id, batch_size)
        fused_norm = None
        if traits.fuses_output_norm and not isinstance(
            pending_replay, (GdnRetainedReplay, GdnFlashInferReplay)
        ):
            fused_norm = output_norm
        out = gdn_decode_mtp(
            query_b,
            key_b,
            value_b,
            A_log=A_log,
            a=a_b,
            dt_bias=dt_bias,
            b=b_b,
            initial_state=initial_state,
            initial_state_indices=initial_indices,
            num_householder=n,
            decay_lower_bound=lower_bound,
            use_qk_l2norm=True,
            output_state_indices=output_state_indices,
            output_state=output_state,
            intermediate_states_buffer=intermediate_states,
            tree_ancestors=self._verify_ancestors(batch_size, draft_token_num),
            replay_payload=replay_payload,
            disable_state_update=self.replay_ssm,
            pending_replay=pending_replay,
            output_norm=fused_norm,
        ).reshape(1, seq_len, num_value_heads, head_v_dim)
        if fused_norm is not None or output_norm is None:
            return out
        # The separate norm returns [seq_len, Hv * V]; the view keeps one
        # return shape without a copy.
        return apply_kda_output_norm(out, output_norm).view(
            1, seq_len, num_value_heads, head_v_dim
        )

    def _prefill_state_dtype(self, cache_dtype: torch.dtype) -> torch.dtype:
        return cache_dtype

    def _prefill_checkpoint_dtype(self, cache_dtype: torch.dtype) -> torch.dtype:
        return cache_dtype if self._prefill_uses_state_pages else torch.float32

    def _prefill_supports_strided_qkv(self) -> bool:
        return False

    def _prefill_scan_normalizes_qk(self) -> bool:
        """Whether the prefill scan L2-normalizes q and k, so the q/k/v
        convolution may do it in its place."""
        return True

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
        """The prefill convolution this forward's scan applies itself, if any.

        ``mixed_qkv`` holds the projection rows the convolution would read,
        ``blocks`` the window block of each sequence and ``has_history``
        whether it resumes from that window. When this returns a convolution,
        the scan reads q, k and v as views of ``mixed_qkv`` and is passed it
        as ``conv``; else they are convolved first.
        """
        return None

    def _prefill_scan(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        recurrent_state: torch.Tensor | GdnPrefillStatePages,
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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Chunked scan of an extend/prefill batch, from the gathered state.

        The caller owns the state plumbing on both sides (it gathers
        ``recurrent_state`` before and writes the returned final state to the
        out page after), so the seam is exactly the kernel call: GDN runs
        ``gdn_chunk_prefill`` over gates built from scalar a/b, KDA runs
        ``kda_paged_prefill`` over a per-channel gate under a selectable
        solution.

        Args:
            query: ``[1, seq_len, H, K]`` conv'd, split query.
            key: ``[1, seq_len, H, K]`` conv'd, split key.
            value: ``[1, seq_len, Hv, V]`` conv'd, split value.
            recurrent_state: Initial state rows or indexed read and write pages.
            query_start_loc: Varlen cumulative token offsets.
            A_log: Per-channel decay parameter.
            dt_bias: Per-channel timestep bias.
            D: Mamba2 per-head skip coefficient; None for GDN and KDA.
            a: GDN scalar-per-head decay input.
            b: GDN scalar-per-head beta input.
            g_raw: KDA per-channel gate, when the model precomputed it.
            f_a_out: KDA low-rank gate activation (gate GEMV source).
            f_b_weight: KDA second gate projection.
            beta_raw: KDA raw per-head beta logits.
            seq_len: Padded token extent of the batch.
            num_real_tokens: Input extent to retain: live tokens for ordinary
                metadata, packed storage capacity for capacity metadata.
            lower_bound: KDA decay clamp.
            qk_l2norm: Whether the scan L2-normalizes q and k; False when the
                q/k/v convolution already did (``_prefill_scan_normalizes_qk``
                families only).
            cu_seqlens_cpu: Metadata-built host int64 copy of
                ``query_start_loc``'s contents (see
                ``MambaForwardMetadata.cu_extend_seq_lens_cpu``). The KDA
                override uses it for exact-length host planning or capacity
                admission without a per-layer synchronizing D2H. Prepared KDA
                plans are built on device; GDN plans on device and ignores it.
            state_checkpoints: The in-forward State checkpoints the scan stores
                (``MambaForwardMetadata.scan_state_checkpoints``), or ``None``;
                only a family with ``_stores_in_forward_state_checkpoints``
                takes them.
            conv: The convolution ``_fused_prefill_conv`` left to the scan,
                with q/k/v the raw projection rows, or ``None``.

        Returns:
            ``(core_attn_out, last_recurrent_state)``. The returned state is
            ``None`` when the scan wrote it directly to the pool.
        """
        _reject_skip_term(D)
        if conv is not None:
            raise NotImplementedError(
                f"{type(self).__name__} applies no prefill convolution"
            )
        n = self._num_householder
        head_k_dim = query.shape[3]
        g = fused_gdn_gating(A_log, a, dt_bias, lower_bound=lower_bound).unsqueeze(0)
        if n == 1 and lower_bound is None:
            beta = b.sigmoid().unsqueeze(0)
        else:
            # FP32 sigmoid for GDP, as decode and replay compute it: in BF16,
            # beta > 0.998 snaps to 1.0 and the cached state would depend on
            # where prefill ends. The prefill entry drops a size-1 axis.
            beta = b.float().sigmoid().view(1, seq_len, value.shape[2], n)

        gdn_result = gdn_chunk_prefill(
            query,
            key,
            value,
            g,
            beta,
            scale=head_k_dim**-0.5,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            num_householder=n,
            decay_lower_bound=lower_bound,
            qk_l2norm=qk_l2norm,
            output_final_state=True,
            output_h=False,
            state_checkpoints=state_checkpoints,
        )
        final_state = (
            None
            if isinstance(recurrent_state, GdnPrefillStatePages)
            else gdn_result.final_state
        )
        return gdn_result.out, final_state

    def _prepare_prefill_scan_query_start_loc(
        self, query_start_loc: torch.Tensor
    ) -> torch.Tensor:
        """Return the device boundary tensor consumed by prefill scans."""
        return query_start_loc

    def release_forward_caches(self) -> None:
        """Drop the Triton prefill's cached chunk plans (ordinary allocations)."""
        super().release_forward_caches()
        clear_chunk_plan_cache()

    def _eager_prefill_metadata(self) -> MambaForwardMetadata:
        """``forward_metadata``, with an eager extend's convolution metadata
        and scan plan built on first use (a replay's capacity metadata carries
        its own)."""
        metadata = self.forward_metadata
        if metadata.plans_on_first_read:
            # Where its init allocated; the eager forward reads it, never under capture.
            with self.cache_pool.arena.memory_saver_adapter.named_region(
                "attention_state"
            ):
                metadata.conv_prefill_metadata = build_causal_conv1d_prefill_metadata(
                    metadata.query_start_loc,
                    metadata.extend_seq_lens_cpu,
                    CAUSAL_CONV1D_BLOCK_M,
                )
                metadata.prefill_scan_plan = self._build_prefill_scan_plan(
                    metadata.scan_query_start_loc
                )
            metadata.plans_on_first_read = False
        return metadata

    def _build_prefill_scan_plan(self, scan_query_start_loc: torch.Tensor) -> Any:
        """Plan this forward's prefill scans once for all layers.

        Returns the plan ``_prefill_scan`` reads, owned by this forward, or
        None when the scan plans inside each launch (GDN).
        """
        return None

    def _refresh_prefill_scan_plan(
        self, scan_query_start_loc: torch.Tensor, plan: Any
    ) -> None:
        """Rebuild a captured shape's retained plan in place before its replay."""
