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

"""PLE checkpoint metadata and speculative state, independent of GDN."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenspeed_kernel.ops.attention.kda.triton import (
    commit_state_pages,
    verify_state_blocks,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    copy_state_rows,
    copy_state_rows_compact,
    state_verify_commit_rows,
)
from tokenspeed_kernel.ops.metadata.state_decode import (
    prepare_state_verify_commit,
    refresh_state_decode_metadata,
    update_slot_state_tables,
)
from tokenspeed_kernel.workspace import persistent_workspace_region

from tokenspeed.runtime.engine.scheduler_utils import SlotBlockTable
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    CudaGraphSupport,
    GraphStateCommit,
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
    compute_state_block_indices,
    in_forward_state_checkpoints,
)
from tokenspeed.runtime.layers.attention.backends.state.utils import row_stride_i32
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    QWEN4_EXP_PLE_CACHE_GROUP,
    qwen4_exp_ple_conv_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    cache_debug_enabled,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    cache_field_layer_id,
    cache_field_plane,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.configs.base import (
        AttnConfig,
        SoftmaxAttnConfig,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool


@dataclass
class PLEForwardMetadata:
    """PLE's block ids and query shape; no recurrent-attention metadata."""

    input_blocks: torch.Tensor
    output_blocks: torch.Tensor
    query_lengths: list[int]
    verify_width: int | None
    # The in-forward State checkpoints this extend forward writes (the PLE
    # context and short-conv windows at each), or None.
    state_checkpoints: InForwardStateCheckpoints | None = None


class _PLEGraphStateCommit:
    """In-graph PLE verify state commit bound to one captured decode bucket."""

    def __init__(
        self,
        backend: Qwen4ExpPLEBackend,
        *,
        bs: int,
        width: int,
        generation: int,
    ) -> None:
        self._backend = backend
        self._bs = bs
        self._width = width
        self._generation = generation

    def prepare_replay(self) -> None:
        if self._backend._graph_state_generation != self._generation:
            raise RuntimeError(
                "PLE GraphStateCommit binding is stale after backend rebind or reset"
            )
        self._backend._verify_commit_ctx = None

    @contextmanager
    def during_draft(self, accepted_lengths: torch.Tensor):
        if self._backend._graph_state_generation != self._generation:
            raise RuntimeError(
                "PLE GraphStateCommit binding is stale after backend rebind or reset"
            )
        self._backend._commit_verified_state_in_graph(
            accepted_lengths,
            bs=self._bs,
            width=self._width,
        )
        yield


class Qwen4ExpPLEBackend(AttentionBackend):
    """Bind PLE cache fields and own their metadata and verify workspace."""

    cache_consumer_attn_kinds = frozenset({"state"})
    # Scheduler-rebuilt slot-indexed PLE state block table; never copied into
    # retraction snapshots (import_slot_state invalidates host mirrors).
    token_derived_slot_state: tuple[str, ...] = ("_slot_state_tables",)
    # The PLE layer stores its context and short-conv window at every
    # in-forward State checkpoint (Qwen4ExpPLELayer._write_checkpoints).
    stores_in_forward_state_checkpoints = True
    # The PLE layer's break runs request-shaped state updates eagerly, using
    # live query lengths to exclude padded rows from state writes.
    cuda_graph_support = CudaGraphSupport(prefill_graph=True)

    def __init__(self, config: AttnConfig, spec: SoftmaxAttnConfig) -> None:
        super().__init__(config, spec)
        self.forward_metadata: PLEForwardMetadata | None = None
        self._context_field_id: str | None = None
        self._conv_field_ids: tuple[str, ...] = ()
        self._ple_verify_scratch: dict[str, torch.Tensor] = {}
        self._ple_verify_tables: dict | None = None
        self._ple_commit_rows: torch.Tensor | None = None
        self._ple_verify_output_blocks: torch.Tensor | None = None
        self._ple_commit_pages_buf: torch.Tensor | None = None
        self._ple_commit_steps_buf: torch.Tensor | None = None
        self._verify_commit_ctx: tuple[torch.Tensor | None, int, int] | None = None
        self._decode_input_blocks: torch.Tensor | None = None
        self._decode_output_blocks: torch.Tensor | None = None
        self._decode_views_by_bs: dict[int, PLEForwardMetadata] = {}
        self._request_stopped: torch.Tensor | None = None
        self._slot_state_tables: torch.Tensor | None = None
        self._slot_state_table_obj: SlotBlockTable | None = None
        self._all_slot_tables_result: Mapping[str, SlotBlockTable] = MappingProxyType(
            {}
        )
        self._slot_table_fast_cache: tuple | None = None
        self._slot_state_host: np.ndarray | None = None
        self._slot_state_adm: np.ndarray | None = None
        self._graph_state_generation: int = 0
        self._in_graph_verify_captured: bool = False

    def _cache_fields(
        self, cache_pool: CachePool
    ) -> tuple[str | None, tuple[str, ...]]:
        """Validate the local PLE fields before the backend tree publishes a pool."""
        if self.is_draft:
            return None, ()
        fields = tuple(
            field
            for field in cache_pool.arena.plan.fields
            if field.group_id == QWEN4_EXP_PLE_CACHE_GROUP
            and cache_field_layer_id(field.field_id) in cache_pool.field_layer_range
        )
        conv_fields = tuple(
            field.field_id
            for field in fields
            if cache_field_plane(field.field_id) == "qwen4_exp.ple.conv"
        )
        if not conv_fields:
            return None, ()
        context_fields = tuple(
            field.field_id
            for field in fields
            if cache_field_plane(field.field_id) == "qwen4_exp.ple.context"
        )
        if len(context_fields) != 1:
            raise RuntimeError(
                "PLE cache view requires exactly one shared context field"
            )
        contract = cache_pool.arena.runtime_contract
        group = next(
            (
                spec
                for spec in contract.group_specs
                if spec.group_id == QWEN4_EXP_PLE_CACHE_GROUP
            ),
            None,
        )
        if group is None or group.attn_kind != "state":
            raise RuntimeError("PLE requires a state cache group")
        return (
            context_fields[0],
            tuple(sorted(conv_fields, key=cache_field_layer_id)),
        )

    def validate_cache_pool(self, cache_pool: CachePool) -> None:
        super().validate_cache_pool(cache_pool)
        self._cache_fields(cache_pool)

    def _state_region(self):
        pool = self.cache_pool
        adapter = (
            None if pool is None else getattr(pool.arena, "memory_saver_adapter", None)
        )
        if adapter is None:
            return persistent_workspace_region()
        return adapter.named_region("attention_state")

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        already_bound = self.cache_pool is cache_pool
        super()._publish_cache_pool(cache_pool)
        if already_bound:
            return
        self._context_field_id, self._conv_field_ids = self._cache_fields(cache_pool)
        # The commit tables point into the old arena; preallocation rebuilds them.
        self._ple_verify_tables = None
        self._ple_commit_rows = None
        self._ple_verify_output_blocks = None
        self._ple_commit_pages_buf = None
        self._ple_commit_steps_buf = None
        self._verify_commit_ctx = None
        self._slot_state_tables = None
        self._slot_state_table_obj = None
        self._all_slot_tables_result = MappingProxyType({})
        self._slot_table_fast_cache = None
        self._slot_state_host = None
        self._slot_state_adm = None
        self._in_graph_verify_captured = False
        self._graph_state_generation += 1

    def bind_request_stop_flags(self, stopped: torch.Tensor) -> None:
        """Bind per-request stop flags used to mask stopped rows on decode."""
        if stopped.ndim != 1 or stopped.dtype != torch.bool:
            raise ValueError("request stop flags must be a bool vector")
        self._request_stopped = stopped

    def _block_rows(self, block_tables: Mapping[str, torch.Tensor]) -> torch.Tensor:
        rows = block_tables.get(QWEN4_EXP_PLE_CACHE_GROUP)
        if rows is None:
            raise RuntimeError("block_tables is missing the PLE cache group")
        return rows

    def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
        if self._decode_input_blocks is None:
            with self._state_region():
                self._decode_input_blocks = torch.full(
                    (max_bs,), -1, dtype=torch.int32, device=self.device
                )
                self._decode_output_blocks = torch.full_like(
                    self._decode_input_blocks, -1
                )
        elif max_bs > self._decode_input_blocks.numel():
            raise RuntimeError("PLE decode batch exceeds the preallocated capacity")

        if (
            self.spec_num_tokens > 1
            and not self.is_draft
            and max_bs > 0
            and (
                self._ple_commit_pages_buf is None
                or self._ple_commit_pages_buf.shape[1] < max_bs
                or self._ple_verify_output_blocks is None
                or self._ple_verify_output_blocks.numel() < max_bs
            )
        ):
            if self._ple_commit_pages_buf is not None:
                self._graph_state_generation += 1
            with self._state_region():
                self._ple_verify_output_blocks = torch.full(
                    (max_bs,), -1, dtype=torch.int32, device=self.device
                )
                self._ple_commit_pages_buf = torch.empty(
                    (1, max_bs), dtype=torch.int32, device=self.device
                )
                self._ple_commit_steps_buf = torch.empty(
                    (max_bs,), dtype=torch.int32, device=self.device
                )

        incremental_slot_count = int(kwargs.get("incremental_slot_count", 0))
        if incremental_slot_count > 0:
            self.init_incremental_slot_tables(incremental_slot_count)

    def init_incremental_slot_tables(self, num_slots: int) -> None:
        """Allocate persistent ``[1, num_slots, 2]`` slot-indexed PLE state table."""
        device_type = torch.device(self.device).type
        if (
            device_type not in ("cuda", "cpu")
            or num_slots <= 0
            or self.is_draft
            or not self._conv_field_ids
        ):
            return
        shape = (1, int(num_slots), STATE_TABLE_SLOTS)
        if (
            self._slot_state_tables is not None
            and tuple(self._slot_state_tables.shape) == shape
        ):
            return
        with self._state_region():
            self._slot_state_tables = torch.full(
                shape, -1, dtype=torch.int32, device=self.device
            )
        self._slot_state_table_obj = SlotBlockTable(
            slot_table=self._slot_state_tables[0],
            row_slots=None,
            row_pages=None,
            columns=STATE_TABLE_SLOTS,
        )
        self._all_slot_tables_result = MappingProxyType(
            {QWEN4_EXP_PLE_CACHE_GROUP: self._slot_state_table_obj}
        )
        self._slot_table_fast_cache = None
        self._slot_state_host = np.full(shape, -1, dtype=np.int32)
        self._slot_state_adm = np.full((1, int(num_slots)), -1, dtype=np.int64)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        """Restore slot state and invalidate cached slot-table mirrors."""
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
        """Incrementally upload changed PLE state block-table entries into slots."""
        if not self._conv_field_ids:
            return self._all_slot_tables_result
        if (
            self._slot_state_tables is None
            or admission_ids is None
            or self.is_draft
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
        win_entry = windows_raw.get(QWEN4_EXP_PLE_CACHE_GROUP)
        spans = spans_raw.get(QWEN4_EXP_PLE_CACHE_GROUP)

        # Zero-delta steady-state fast path via contiguous buffer memcmp.
        fast_cache = self._slot_table_fast_cache
        if (
            fast_cache is not None
            and slots_tuple == fast_cache[0]
            and adms_tuple == fast_cache[1]
            and win_entry is not None
            and spans is not None
        ):
            arr, columns = win_entry
            (
                _,
                _,
                prev_cols,
                prev_arr_shape,
                prev_spans_shape,
                prev_spans_mv,
                prev_arr_mv,
            ) = fast_cache
            if (
                columns == prev_cols
                and isinstance(arr, np.ndarray)
                and isinstance(spans, np.ndarray)
                and arr.dtype == np.int32
                and spans.dtype == np.int32
                and arr.shape == prev_arr_shape
                and spans.shape == prev_spans_shape
                and arr.flags.c_contiguous
                and spans.flags.c_contiguous
                and memoryview(spans).cast("B") == prev_spans_mv
                and memoryview(arr).cast("B") == prev_arr_mv
            ):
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

        if win_entry is None:
            win_entry = {str(k): v for k, v in windows_raw.items()}.get(
                QWEN4_EXP_PLE_CACHE_GROUP
            )
        if spans is None:
            spans = {str(k): v for k, v in spans_raw.items()}.get(
                QWEN4_EXP_PLE_CACHE_GROUP
            )
        if win_entry is None or spans is None:
            self._slot_table_fast_cache = None
            return {}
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
            self._slot_table_fast_cache = None
            return {}
        width = int(arr.shape[1])
        spans_list = spans.tolist()
        if any(
            cur_lo < 0
            or cur_lo > cur_hi
            or cur_hi > columns
            or (cur_hi - cur_lo) > width
            for cur_lo, cur_hi in spans_list
        ):
            self._slot_table_fast_cache = None
            return {}

        host_mirror = self._slot_state_host[0]
        adm_arr = self._slot_state_adm[0]
        updates: list[tuple[int, int, int, int]] = []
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
                updates.append((0, slot, s0, s1))
                host_mirror[slot, STATE_INPUT_SLOT] = s0
                host_mirror[slot, STATE_LIVE_SLOT] = s1
                adm_arr[slot] = adm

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

        if arr.flags.c_contiguous and spans.flags.c_contiguous:
            self._slot_table_fast_cache = (
                slots_tuple,
                adms_tuple,
                columns,
                arr.shape,
                spans.shape,
                memoryview(spans.tobytes()),
                memoryview(arr.tobytes()),
            )
        else:
            self._slot_table_fast_cache = None
        return self._all_slot_tables_result

    def supports_in_graph_decode_refresh(self) -> bool:
        """Whether pure decode/verify PLE metadata refresh can run in-graph."""
        if (
            torch.device(self.device).type != "cuda"
            or self.is_draft
            or cache_debug_enabled()
        ):
            return False
        if not self._conv_field_ids:
            return True
        return (
            self._slot_state_tables is not None
            and self._decode_input_blocks is not None
            and self._decode_output_blocks is not None
            and (
                self.spec_num_tokens == 1 or self._ple_verify_output_blocks is not None
            )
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
        """Refresh PLE decode/verify input and output block ids in one launch."""
        if not self.supports_in_graph_decode_refresh():
            raise RuntimeError(
                "Qwen4ExpPLEBackend does not support in-graph decode refresh"
            )
        self._verify_commit_ctx = None
        self.forward_metadata = None
        if not self._conv_field_ids:
            return
        metadata = self._decode_view(padded_bs)
        if metadata.verify_width is not None and self._ple_commit_rows is None:
            raise RuntimeError("PLE verify workspace was not preallocated")
        stop_flags = stopped if stopped is not None else self._request_stopped
        # Plain decode (width == 1) writes live output_blocks directly and
        # checks seq_len > 1 for EOS default context; speculative verify
        # (width > 1) keeps forward_metadata.output_blocks at -1 (so layers do
        # not overwrite live pages before acceptance) and writes verify
        # destinations into _ple_verify_output_blocks.
        is_verify = metadata.verify_width is not None
        eos_seq_lens = None if is_verify else seq_lens[:padded_bs]
        out_blocks = (
            self._ple_verify_output_blocks[:padded_bs]
            if is_verify
            else self._decode_output_blocks[:padded_bs]
        )
        refresh_state_decode_metadata(
            self._slot_state_tables,
            req_pool_indices[:padded_bs],
            self._decode_input_blocks[:padded_bs].unsqueeze(0),
            out_blocks.unsqueeze(0),
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            stopped=stop_flags,
            seq_lens=eos_seq_lens,
            query_start_loc=None,
            tokens_per_req=self.spec_num_tokens,
            pad_slot_id=-1,
        )
        if is_verify:
            self._verify_commit_ctx = (None, padded_bs, metadata.verify_width)
            self._in_graph_verify_captured = True
        self.forward_metadata = metadata

    def warmup_decode_kernels(self) -> None:
        """Precompile PLE slot-table and in-graph refresh/commit kernels."""
        super().warmup_decode_kernels()
        if (
            torch.device(self.device).type != "cuda"
            or self.is_draft
            or not self._conv_field_ids
        ):
            return
        scratch_slot_tables = torch.full(
            (1, 2, STATE_TABLE_SLOTS), -1, dtype=torch.int32, device=self.device
        )
        scratch_updates = torch.tensor(
            [[0, 1, 0, 1]], dtype=torch.int32, device=self.device
        )
        update_slot_state_tables(scratch_slot_tables, scratch_updates)
        scratch_req_i64 = torch.tensor([1], dtype=torch.int64, device=self.device)
        scratch_actual_dev = torch.tensor([1], dtype=torch.int32, device=self.device)
        scratch_stopped = torch.zeros((2,), dtype=torch.bool, device=self.device)
        scratch_seq_lens = torch.tensor([2], dtype=torch.int32, device=self.device)
        scratch_sin = torch.empty((1, 1), dtype=torch.int32, device=self.device)
        scratch_sout = torch.empty((1, 1), dtype=torch.int32, device=self.device)
        seq_args = (scratch_seq_lens,) if self.spec_num_tokens == 1 else (None,)
        for seq_arg in seq_args:
            for stop_arg in (scratch_stopped, None):
                refresh_state_decode_metadata(
                    scratch_slot_tables,
                    scratch_req_i64,
                    scratch_sin,
                    scratch_sout,
                    padded_bs=1,
                    actual_bs_dev=scratch_actual_dev,
                    stopped=stop_arg,
                    seq_lens=seq_arg,
                    query_start_loc=None,
                    tokens_per_req=self.spec_num_tokens,
                    pad_slot_id=-1,
                )
                refresh_state_decode_metadata(
                    scratch_slot_tables,
                    scratch_req_i64,
                    scratch_sin,
                    scratch_sout,
                    padded_bs=1,
                    actual_bs=1,
                    stopped=stop_arg,
                    seq_lens=seq_arg,
                    query_start_loc=None,
                    tokens_per_req=self.spec_num_tokens,
                    pad_slot_id=-1,
                )
        if self.spec_num_tokens > 1:
            scratch_pages = torch.empty((1, 1), dtype=torch.int32, device=self.device)
            scratch_steps = torch.empty((1,), dtype=torch.int32, device=self.device)
            for acc_dtype in (torch.int32, torch.int64):
                scratch_acc = torch.ones((1,), dtype=acc_dtype, device=self.device)
                for mask_zero in (False, True):
                    prepare_state_verify_commit(
                        scratch_acc,
                        scratch_sout,
                        scratch_pages,
                        scratch_steps,
                        verify_width=self.spec_num_tokens,
                        mask_zero_counts=mask_zero,
                    )

    def _decode_view(self, bs: int) -> PLEForwardMetadata:
        if (
            self._decode_input_blocks is None
            or not 0 < bs <= self._decode_input_blocks.numel()
        ):
            raise RuntimeError("PLE decode batch exceeds the preallocated capacity")
        metadata = self._decode_views_by_bs.get(bs)
        if metadata is None:
            metadata = PLEForwardMetadata(
                input_blocks=self._decode_input_blocks[:bs],
                output_blocks=self._decode_output_blocks[:bs],
                # Capture records a full bucket. Invalid blocks isolate the
                # padded rows; model eager breaks slice by the live ctx.bs.
                query_lengths=[self.spec_num_tokens] * bs,
                verify_width=self.spec_num_tokens if self.spec_num_tokens > 1 else None,
            )
            self._decode_views_by_bs[bs] = metadata
        return metadata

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
        reject_query_shard(query_shard, "Qwen4ExpPLEBackend")
        reject_bounded_replay(extend_replay_lens_cpu, "Qwen4ExpPLEBackend")
        del (
            req_pool_indices,
            extend_seq_lens,
            extend_prefix_lens_cpu,
            extend_prompt_lens_cpu,
            extend_with_prefix,
            kwargs,
        )
        self._verify_commit_ctx = None
        self.forward_metadata = None
        if not (forward_mode.is_extend_or_mixed() or forward_mode.is_idle()):
            raise RuntimeError(
                "PLE decode metadata goes through refresh_decode_metadata"
            )
        if not 0 <= num_extends <= bs:
            raise ValueError("num_extends must be between 0 and bs")
        if not self._conv_field_ids or forward_mode.is_idle():
            return
        after = seq_lens[:bs]
        before = torch.cat(
            (
                extend_prefix_lens[:num_extends].to(
                    device=after.device, dtype=after.dtype
                ),
                after[num_extends:] - self.spec_num_tokens,
            )
        )
        input_blocks, output_blocks = compute_state_block_indices(
            self._block_rows(block_tables),
            before,
            validate=cache_debug_enabled(),
            group_id=QWEN4_EXP_PLE_CACHE_GROUP,
        )
        self.forward_metadata = PLEForwardMetadata(
            input_blocks=input_blocks,
            output_blocks=output_blocks,
            query_lengths=[
                int(value) for value in extend_seq_lens_cpu[:num_extends].tolist()
            ]
            + [self.spec_num_tokens] * (bs - num_extends),
            # Mixed rounds keep their existing direct final-state writes.
            verify_width=None,
            state_checkpoints=in_forward_state_checkpoints(
                extend_state_checkpoint_lens_cpu,
                extend_seq_lens_cpu,
                num_extends,
                block_tables,
                (QWEN4_EXP_PLE_CACHE_GROUP,),
            ),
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
        **kwargs,
    ) -> None:
        del kwargs
        self._verify_commit_ctx = None
        self.forward_metadata = None
        if not forward_mode.is_decode_or_idle():
            raise ValueError("PLE decode refresh requires decode or idle mode")
        if not 0 <= actual_bs <= bs:
            raise ValueError("actual_bs must be between 0 and bs")
        if not self._conv_field_ids:
            return
        metadata = self._decode_view(bs)
        slot_tables = (
            block_tables.slot_tables
            if isinstance(block_tables, BatchBlockTables)
            else {}
        )
        ple_slot_table = slot_tables.get(QWEN4_EXP_PLE_CACHE_GROUP)
        if ple_slot_table is not None:
            if metadata.verify_width is not None and self._ple_commit_rows is None:
                raise RuntimeError("PLE verify workspace was not preallocated")
            row_slots = (
                ple_slot_table.row_slots
                if ple_slot_table.row_slots is not None
                else req_pool_indices
            )
            stacked = (
                self._slot_state_tables
                if self._slot_state_tables is not None
                and ple_slot_table.slot_table.data_ptr()
                == self._slot_state_tables[0].data_ptr()
                else ple_slot_table.slot_table[:, :STATE_TABLE_SLOTS]
                .unsqueeze(0)
                .contiguous()
            )
            is_verify = metadata.verify_width is not None
            eos_seq_lens = seq_lens[:actual_bs] if not is_verify else None
            if is_verify:
                metadata.output_blocks.fill_(-1)
                if (
                    self._ple_verify_output_blocks is None
                    or bs > self._ple_verify_output_blocks.numel()
                ):
                    raise RuntimeError(
                        "PLE verify output blocks were not initialized for this batch"
                    )
                out_blocks = self._ple_verify_output_blocks[:bs]
            else:
                out_blocks = self._decode_output_blocks[:bs]
            refresh_state_decode_metadata(
                stacked,
                row_slots,
                self._decode_input_blocks[:bs].unsqueeze(0),
                out_blocks.unsqueeze(0),
                padded_bs=bs,
                actual_bs=actual_bs,
                stopped=self._request_stopped,
                seq_lens=eos_seq_lens,
                query_start_loc=None,
                tokens_per_req=self.spec_num_tokens,
                pad_slot_id=-1,
            )
            if actual_bs and is_verify and forward_mode.is_decode():
                self._verify_commit_ctx = (None, actual_bs, metadata.verify_width)
            self.forward_metadata = metadata
            return

        metadata.input_blocks.fill_(-1)
        metadata.output_blocks.fill_(-1)
        # Captured commits read these destinations even on dense refresh.
        live_pages = None
        if (
            metadata.verify_width is not None
            and self._ple_verify_output_blocks is not None
        ):
            live_pages = self._ple_verify_output_blocks[:bs]
            live_pages[actual_bs:].fill_(-1)
        if actual_bs:
            rows = self._block_rows(block_tables)
            if metadata.verify_width is not None:
                if self._ple_commit_rows is None:
                    raise RuntimeError("PLE verify workspace was not preallocated")
                verify_state_blocks(
                    rows,
                    batch_size=actual_bs,
                    pages_out=metadata.input_blocks,
                    live_pages_out=live_pages,
                )
                if forward_mode.is_decode():
                    self._verify_commit_ctx = (rows, actual_bs, metadata.verify_width)
            else:
                input_blocks, output_blocks = compute_state_block_indices(
                    rows,
                    seq_lens[:actual_bs] - 1,
                    validate=cache_debug_enabled(),
                    group_id=QWEN4_EXP_PLE_CACHE_GROUP,
                )
                metadata.input_blocks[:actual_bs].copy_(input_blocks)
                metadata.output_blocks[:actual_bs].copy_(output_blocks)
        self.forward_metadata = metadata

    def preallocate_verify_workspace(self, max_bs: int, draft_token_num: int) -> int:
        """Allocate rollback rows once and return the recipe-budgeted bytes."""
        if not self._conv_field_ids or self.is_draft or self.spec_num_tokens <= 1:
            return 0
        if draft_token_num != self.spec_num_tokens:
            raise ValueError("PLE verify workspace width differs from the target width")
        if self._ple_commit_rows is not None:
            if max_bs * len(self._conv_field_ids) > self._ple_commit_rows.shape[1]:
                raise RuntimeError("PLE verify batch exceeds the preallocated capacity")
        else:
            rows = max_bs * (draft_token_num + 1)
            with self._state_region():
                for field_id in (self._context_field_id, *self._conv_field_ids):
                    field = self.cache_pool.arena.field(field_id)
                    self._ple_verify_scratch[field_id] = field.new_zeros(
                        (rows, *field.shape[1:])
                    )
                self._ple_commit_rows = torch.empty(
                    (2, max_bs * len(self._conv_field_ids)),
                    dtype=torch.int64,
                    device=self.device,
                )
                self._ple_verify_tables = self._build_verify_tables()
        return (
            sum(tensor.nbytes for tensor in self._ple_verify_scratch.values())
            + self._ple_verify_tables["conv_dst_stride"].nbytes
            + self._ple_commit_rows.nbytes
        )

    def ple_verify_scratch(
        self, context_field_id: str, layer_id: int, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return shared-context and local-layer rollback views for ``bs`` requests."""
        if context_field_id != self._context_field_id:
            raise RuntimeError("PLE layer names a context outside its cache view")
        global_layer_id = self.cache_pool._field_layer_id(layer_id)
        try:
            context = self._ple_verify_scratch[context_field_id]
            conv = self._ple_verify_scratch[qwen4_exp_ple_conv_field(global_layer_id)]
        except KeyError as exc:
            raise RuntimeError(
                "PLE verify workspace was not preallocated for this layer"
            ) from exc
        rows = bs * (self.spec_num_tokens + 1)
        if context.shape[0] < rows or conv.shape[0] < rows:
            raise RuntimeError(
                f"PLE verify workspace needs {rows} rows, exceeding preallocated capacity"
            )
        return context[:rows], conv[:rows]

    @staticmethod
    def _u64(values: list[int], device: torch.device) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.uint64, device=device)

    @staticmethod
    def _i64(values: list[int], device: torch.device) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device=device)

    def _build_verify_tables(self) -> dict:
        """Build pointer and stride tables for the batched PLE commit."""

        arena = self.cache_pool.arena
        context_field = arena.field(self._context_field_id)
        conv_fields = [arena.field(field_id) for field_id in self._conv_field_ids]
        context_scratch = self._ple_verify_scratch[self._context_field_id]
        conv_scratches = [
            self._ple_verify_scratch[field_id] for field_id in self._conv_field_ids
        ]
        conv_shape = tuple(conv_fields[0].shape[1:])
        conv_dtype = conv_fields[0].dtype
        for layer, field in zip(self._conv_field_ids, conv_fields, strict=True):
            if tuple(field.shape[1:]) != conv_shape or field.dtype != conv_dtype:
                raise RuntimeError(
                    f"PLE layer {layer} convolution cache geometry "
                    f"{tuple(field.shape[1:])}/{field.dtype} differs from layer "
                    f"{self._conv_field_ids[0]} {conv_shape}/{conv_dtype}"
                )
        device = context_field.device
        return {
            "context_src": self._u64([context_scratch.data_ptr()], device),
            "context_dst": self._u64([context_field.data_ptr()], device),
            "context_src_stride": self._i64([row_stride_i32(context_scratch)], device),
            "context_dst_stride": self._i64([row_stride_i32(context_field)], device),
            "context_row_bytes": context_field[0].numel()
            * context_field.element_size(),
            "conv_compact": (
                (conv_scratches[0], self.spec_num_tokens)
                if context_field.is_cuda
                else None
            ),
            "conv_src": self._u64(
                [scratch.data_ptr() for scratch in conv_scratches], device
            ),
            "conv_dst": self._u64([field.data_ptr() for field in conv_fields], device),
            "conv_src_stride": (
                None
                if context_field.is_cuda
                else self._i64(
                    [row_stride_i32(scratch) for scratch in conv_scratches], device
                )
            ),
            # A plane spaces its pages by its widest tenant, so PLE layers on
            # different planes can have different page strides.
            "conv_dst_stride": self._i64(
                [
                    field.stride(0) if context_field.is_cuda else row_stride_i32(field)
                    for field in conv_fields
                ],
                device,
            ),
            "conv_row_bytes": conv_fields[0][0].numel() * conv_fields[0].element_size(),
        }

    def prepare_graph_state_commit(self, bs: int) -> GraphStateCommit | None:
        """Bind an in-graph PLE verify commit for one captured decode bucket."""
        if (
            not self._conv_field_ids
            or self.is_draft
            or self.spec_num_tokens <= 1
            or bs <= 0
            or self._ple_verify_output_blocks is None
            or bs > self._ple_verify_output_blocks.numel()
            or self._ple_commit_pages_buf is None
            or bs > self._ple_commit_pages_buf.shape[1]
            or self._ple_commit_steps_buf is None
            or bs > self._ple_commit_steps_buf.numel()
            or self._ple_commit_rows is None
            or bs * len(self._conv_field_ids) > self._ple_commit_rows.shape[1]
            or self._ple_verify_tables is None
        ):
            return None
        return _PLEGraphStateCommit(
            self,
            bs=bs,
            width=self.spec_num_tokens,
            generation=self._graph_state_generation,
        )

    def _commit_verified_state_in_graph(
        self, accepted_lengths: torch.Tensor, *, bs: int, width: int
    ) -> None:
        """Record zero-allocation PLE verify commit directly into the active graph."""
        if accepted_lengths.shape[0] != bs:
            raise ValueError(
                f"in-graph PLE commit expected {bs} accepted lengths, "
                f"got {accepted_lengths.shape[0]}"
            )
        self._verify_commit_ctx = (None, bs, width)
        self._commit_verified_state_impl(accepted_lengths, mask_zero_counts=True)

    def commit_verified_state(self, accepted_lengths: torch.Tensor) -> None:
        """Commit the accepted PLE checkpoint with a fused page resolve."""
        if (
            self._verify_commit_ctx is None
            and self._in_graph_verify_captured
            and self._conv_field_ids
            and not self.is_draft
            and self.spec_num_tokens > 1
            and self._ple_verify_output_blocks is not None
            and 0 < accepted_lengths.numel() <= self._ple_verify_output_blocks.numel()
        ):
            self._verify_commit_ctx = (
                None,
                int(accepted_lengths.shape[0]),
                self.spec_num_tokens,
            )
        self._commit_verified_state_impl(accepted_lengths, mask_zero_counts=False)

    def _commit_verified_state_impl(
        self, accepted_lengths: torch.Tensor, *, mask_zero_counts: bool
    ) -> None:
        context = self._verify_commit_ctx
        if context is None:
            return
        rows_table, actual_bs, width = context
        bs = accepted_lengths.shape[0]
        if bs != actual_bs:
            raise ValueError(
                "PLE accepted lengths must cover exactly the live verify batch"
            )
        rows = self._ple_commit_rows
        num_layers = len(self._conv_field_ids)
        row_count = bs * num_layers
        if rows is None or rows.shape[1] < row_count:
            raise RuntimeError("PLE commit rows exceed the preallocated capacity")
        has_prealloc = (
            self._ple_commit_pages_buf is not None
            and self._ple_commit_steps_buf is not None
            and bs <= self._ple_commit_pages_buf.shape[1]
        )
        if rows_table is None:
            if (
                self._ple_verify_output_blocks is None
                or bs > self._ple_verify_output_blocks.numel()
            ):
                raise RuntimeError("PLE verify output blocks exceed capacity")
            if has_prealloc:
                pages_2d = self._ple_commit_pages_buf[:, :bs]
                steps = self._ple_commit_steps_buf[:bs]
            else:
                pages_2d = torch.empty(
                    (1, bs), dtype=torch.int32, device=accepted_lengths.device
                )
                steps = torch.empty(
                    (bs,), dtype=torch.int32, device=accepted_lengths.device
                )
            prepare_state_verify_commit(
                accepted_lengths,
                self._ple_verify_output_blocks[:bs].unsqueeze(0),
                pages_2d,
                steps,
                verify_width=width,
                mask_zero_counts=mask_zero_counts,
            )
            pages = pages_2d[0]
        else:
            if has_prealloc:
                pages_2d = self._ple_commit_pages_buf[:, :bs]
                steps = self._ple_commit_steps_buf[:bs]
                pages = pages_2d[0]
            else:
                pages, steps = torch.empty(
                    (2, bs), dtype=torch.int32, device=accepted_lengths.device
                ).unbind(0)
                pages_2d = pages.unsqueeze(0)
            commit_state_pages(
                accepted_lengths,
                rows_table,
                batch_size=bs,
                draft_tokens=width,
                pages_out=pages_2d,
                out_row=0,
                steps_out=steps,
            )
            if mask_zero_counts:
                zero_mask = accepted_lengths <= 0
                pages.masked_fill_(zero_mask, -1)
                steps.masked_fill_(zero_mask, 0)
        src_rows, dst_rows = rows[0, :row_count], rows[1, :row_count]
        state_verify_commit_rows(
            steps,
            pages,
            src_rows,
            dst_rows,
            verify_width=width,
            num_layers=num_layers,
            group_indices=None,
        )
        tables = self._ple_verify_tables
        if tables["context_row_bytes"]:
            copy_state_rows(
                tables["context_src"],
                tables["context_dst"],
                src_rows[:bs],
                dst_rows[:bs],
                row_bytes=tables["context_row_bytes"],
                src_row_strides=tables["context_src_stride"],
                dst_row_strides=tables["context_dst_stride"],
            )
        compact = tables["conv_compact"]
        if compact is None:
            copy_state_rows(
                tables["conv_src"],
                tables["conv_dst"],
                src_rows,
                dst_rows,
                row_bytes=tables["conv_row_bytes"],
                src_row_strides=tables["conv_src_stride"],
                dst_row_strides=tables["conv_dst_stride"],
            )
        else:
            scratch, verify_width = compact
            copy_state_rows_compact(
                tables["conv_src"],
                tables["conv_dst"],
                src_rows,
                dst_rows,
                row_bytes=tables["conv_row_bytes"],
                dst_row_strides=tables["conv_dst_stride"],
                scratch=scratch,
                verify_width=verify_width,
            )
        self._verify_commit_ctx = None
