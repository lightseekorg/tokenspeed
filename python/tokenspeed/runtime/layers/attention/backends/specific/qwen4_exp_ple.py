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
from dataclasses import dataclass
from typing import TYPE_CHECKING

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

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    CudaGraphSupport,
    reject_bounded_replay,
    reject_query_shard,
)
from tokenspeed.runtime.layers.attention.backends.state.checkpoint import (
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
from tokenspeed.runtime.utils.tensor import upload_packed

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


@dataclass(frozen=True)
class PLEPrefillIndex:
    """A prefill graph's PLE row index at fixed addresses.

    ``req``/``col`` give each of a token bucket's rows its request and its
    position in it; rows past the live tokens (``live_rows``) continue the
    last live request past its length, so they read in-bounds rows and never
    reach a request's final state, and the layer zeroes their output. ``lengths``/``starts``/blocks hold one entry per request
    slot; an unused slot has no tokens and block ``-1`` (no state read or
    write). ``checkpoint_offsets``/``checkpoint_blocks`` hold each slot's
    in-forward State checkpoint: the tokens of its chunk before it and the
    block that stores it, or offset 0 and block ``-1`` for a slot that
    writes none, which the page writer skips. The refresh before each use
    rewrites them in place.
    """

    req: torch.Tensor
    col: torch.Tensor
    lengths: torch.Tensor
    starts: torch.Tensor
    input_blocks: torch.Tensor
    output_blocks: torch.Tensor
    checkpoint_offsets: torch.Tensor
    checkpoint_blocks: torch.Tensor
    positions: torch.Tensor
    # ``[1]``: the live token count; the layer zeroes its output rows past it.
    live_rows: torch.Tensor

    def leading(self, rows: int, bs: int) -> PLEPrefillIndex:
        """The first ``rows`` token rows and ``bs`` request slots, in place."""
        return PLEPrefillIndex(
            req=self.req[:rows],
            col=self.col[:rows],
            lengths=self.lengths[:bs],
            starts=self.starts[:bs],
            input_blocks=self.input_blocks[:bs],
            output_blocks=self.output_blocks[:bs],
            checkpoint_offsets=self.checkpoint_offsets[:bs],
            checkpoint_blocks=self.checkpoint_blocks[:bs],
            positions=self.positions[:rows],
            live_rows=self.live_rows,
        )


class Qwen4ExpPLEBackend(AttentionBackend):
    """Bind PLE cache fields and own their metadata and verify workspace."""

    cache_consumer_attn_kinds = frozenset({"state"})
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
        self._verify_commit_ctx: tuple[torch.Tensor, int, int] | None = None
        self._decode_input_blocks: torch.Tensor | None = None
        self._decode_output_blocks: torch.Tensor | None = None
        self._decode_views_by_bs: dict[int, PLEForwardMetadata] = {}
        # Prefill graphs: one index as wide as the widest captured bucket and
        # the most requests (every captured shape uses its leading entries;
        # replays run serially), the (tokens, requests) shapes whose inline
        # captures read it, and the index prepared for the current forward.
        self._prefill_index_storage: PLEPrefillIndex | None = None
        self._prefill_shapes: set[tuple[int, int]] = set()
        self._prefill_index: PLEPrefillIndex | None = None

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

    def _publish_cache_pool(self, cache_pool: CachePool) -> None:
        already_bound = self.cache_pool is cache_pool
        super()._publish_cache_pool(cache_pool)
        if already_bound:
            return
        self._context_field_id, self._conv_field_ids = self._cache_fields(cache_pool)
        # The commit tables point into the old arena; preallocation rebuilds them.
        self._ple_verify_tables = None
        self._ple_commit_rows = None
        self._verify_commit_ctx = None
        # Captured graphs read the old pool's fields: graphs are released
        # and recaptured with a new pool (init_prefill_graph_state).
        self._prefill_shapes.clear()
        self._prefill_index = None

    def _block_rows(self, block_tables: Mapping[str, torch.Tensor]) -> torch.Tensor:
        rows = block_tables.get(QWEN4_EXP_PLE_CACHE_GROUP)
        if rows is None:
            raise RuntimeError("block_tables is missing the PLE cache group")
        return rows

    def init_cuda_graph_state(self, max_bs: int, **kwargs) -> None:
        del kwargs
        if self._decode_input_blocks is not None:
            if max_bs > self._decode_input_blocks.numel():
                raise RuntimeError("PLE decode batch exceeds the preallocated capacity")
            return
        self._decode_input_blocks = torch.full(
            (max_bs,), -1, dtype=torch.int32, device=self.device
        )
        self._decode_output_blocks = torch.full_like(self._decode_input_blocks, -1)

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
        self._prefill_index = None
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
        del req_pool_indices, kwargs
        self._verify_commit_ctx = None
        self.forward_metadata = None
        self._prefill_index = None
        if not forward_mode.is_decode_or_idle():
            raise ValueError("PLE decode refresh requires decode or idle mode")
        if not 0 <= actual_bs <= bs:
            raise ValueError("actual_bs must be between 0 and bs")
        if not self._conv_field_ids:
            return
        metadata = self._decode_view(bs)
        metadata.input_blocks.fill_(-1)
        metadata.output_blocks.fill_(-1)
        if actual_bs:
            rows = self._block_rows(block_tables)
            if metadata.verify_width is not None:
                if self._ple_commit_rows is None:
                    raise RuntimeError("PLE verify workspace was not preallocated")
                verify_state_blocks(
                    rows, batch_size=actual_bs, pages_out=metadata.input_blocks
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

    # ---- Prefill graphs (docs/design/unified_path.md, "PLE in the prefill graph")

    def init_prefill_graph_state(self, max_num_tokens: int, max_bs: int) -> None:
        # Called before (re)capture, under the memory saver's attention-state
        # region: the index every captured shape reads.
        if not self._conv_field_ids:
            return
        device = self.device

        def rows(count: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(count, dtype=dtype, device=device)

        self._prefill_index_storage = PLEPrefillIndex(
            req=rows(max_num_tokens, torch.long),
            col=rows(max_num_tokens, torch.long),
            lengths=rows(max_bs, torch.long),
            starts=rows(max_bs, torch.long),
            input_blocks=rows(max_bs, torch.int32),
            output_blocks=rows(max_bs, torch.int32),
            checkpoint_offsets=rows(max_bs, torch.long),
            checkpoint_blocks=rows(max_bs, torch.int32),
            positions=torch.arange(max_num_tokens, dtype=torch.long, device=device),
            live_rows=rows(1, torch.long),
        )
        self._prefill_shapes.clear()
        self._prefill_index = None

    def admits_prefill_graph(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode
    ) -> bool:
        """Whether a prefill graph can capture the PLE layer for this shape.

        A target pure extend: the layer's kernels take each row's request
        and position and each request's length, start and blocks from device
        tensors. A layerwise PD transfer keeps the break.
        """
        del token_capacity, bs
        return (
            bool(self._conv_field_ids)
            and self.step_counter is None
            and forward_mode.is_extend()
        )

    def prepare_prefill_metadata(
        self, token_capacity: int, bs: int, forward_mode: ForwardMode, *, capture: bool
    ) -> bool:
        """Lay this forward's PLE rows out over ``token_capacity`` fixed rows.

        Only a shape an inline capture retained (or is capturing) gets the
        fixed index; any other forward keeps the live layout and the PLE
        break. A retained shape's graph recorded the layer over the index,
        so every forward that replays it is laid out here, its in-forward
        State checkpoints included: each goes to its request's slot.
        """
        if not self.admits_prefill_graph(token_capacity, bs, forward_mode):
            return False
        key = (token_capacity, bs)
        if key not in self._prefill_shapes and not capture:
            return True
        metadata = self.forward_metadata
        if metadata is None:
            raise RuntimeError("Qwen4-Exp PLE metadata was not prepared")
        storage = self._prefill_index_storage
        if (
            storage is None
            or storage.req.shape[0] < token_capacity
            or storage.lengths.shape[0] < bs
        ):
            raise RuntimeError(
                "PLE prefill rows exceed the capacity init_prefill_graph_state sized"
            )
        lengths = metadata.query_lengths
        live_bs, live_tokens = len(lengths), sum(lengths)
        if not 0 < live_bs <= bs or live_tokens > token_capacity:
            raise ValueError("PLE prefill rows: the forward exceeds the captured shape")
        index = storage.leading(token_capacity, bs)
        # Unused slots: no tokens, starting at the live total.
        slot_lengths = [*lengths, *([0] * (bs - live_bs))]
        slot_starts = [sum(slot_lengths[:slot]) for slot in range(bs)]
        # A slot without an in-forward checkpoint: offset 0 and no block.
        slot_checkpoint_offsets = [0] * bs
        checkpoints = metadata.state_checkpoints
        if checkpoints is not None:
            for row, offset in zip(
                checkpoints.rows.tolist(), checkpoints.offsets.tolist(), strict=True
            ):
                slot_checkpoint_offsets[row] = offset
        # One pinned, stream-ordered upload: no host wait on queued work.
        slot_values, live_rows = upload_packed(
            (
                torch.tensor(
                    [slot_lengths, slot_starts, slot_checkpoint_offsets],
                    dtype=torch.long,
                ),
                torch.tensor([live_tokens], dtype=torch.long),
            ),
            self.device,
        )
        index.lengths.copy_(slot_values[0])
        index.starts.copy_(slot_values[1])
        index.checkpoint_offsets.copy_(slot_values[2])
        index.live_rows.copy_(live_rows)
        # Rows past the live tokens continue the last live request.
        torch.searchsorted(
            index.starts[1:live_bs] if live_bs > 1 else index.starts[:0],
            index.positions,
            right=True,
            out=index.req,
        )
        torch.sub(index.positions, index.starts[index.req], out=index.col)
        index.input_blocks.fill_(-1)
        index.output_blocks.fill_(-1)
        index.input_blocks[:live_bs].copy_(metadata.input_blocks[:live_bs])
        index.output_blocks[:live_bs].copy_(metadata.output_blocks[:live_bs])
        index.checkpoint_blocks.fill_(-1)
        if checkpoints is not None:
            index.checkpoint_blocks[checkpoints.device_rows] = (
                checkpoints.blocks_by_group[QWEN4_EXP_PLE_CACHE_GROUP]
            )
        if capture:
            self._prefill_shapes.add(key)
        self._prefill_index = index
        return True

    @property
    def prefill_metadata_is_capture_ready(self) -> bool:
        """Whether this forward's PLE rows are a captured shape's fixed index."""
        return self._prefill_index is not None

    def prefill_index(self) -> PLEPrefillIndex | None:
        """This forward's fixed PLE index, or None for the live layout."""
        return self._prefill_index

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

    def commit_verified_state(self, accepted_lengths: torch.Tensor) -> None:
        """Commit the accepted PLE checkpoint with a fused page resolve."""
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
        pages, steps = torch.empty(
            (2, bs), dtype=torch.int32, device=accepted_lengths.device
        ).unbind(0)
        commit_state_pages(
            accepted_lengths,
            rows_table,
            batch_size=bs,
            draft_tokens=width,
            pages_out=pages.unsqueeze(0),
            out_row=0,
            steps_out=steps,
        )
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
