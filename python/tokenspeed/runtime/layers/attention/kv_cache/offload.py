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

"""Arena-owned KV offloading: authoritative Host rows and GPU compute buffers."""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields

import torch
from tokenspeed_kernel.ops.kvcache.offload import (
    accepted_ids,
    copy_rows,
    current_slots,
    materialize,
    reset_lru,
    seed_rows,
)

from tokenspeed.runtime.layers.attention.kv_cache.offload_config import (
    KVOffloadConfig,
    metadata_element_size,
)

_INVALID_INDEX_FIELDS = frozenset(
    {"keys", "miss_ids", "miss_dst", "indices", "current_full", "accepted_full"}
)
_ZERO_METADATA_FIELDS = frozenset(
    {
        "seeded",
        "entry_dest",
        "hash_keys",
        "hash_owners",
        "slot_order",
        "free_counts",
        "miss_counts",
        "current_hot",
    }
)


@dataclass
class OffloadField:
    """Per-field KV storage, residency scratch and prefetch/writeback state."""

    host: torch.Tensor  # Authoritative full-history KV in pinned CPU memory.
    device: torch.Tensor  # GPU hot/reserved KV.
    keys: torch.Tensor  # History row ID per request-owned GPU slot; -1 if empty.
    seeded: torch.Tensor  # Per-request flag preventing repeated history preload.
    miss_ids: torch.Tensor  # Miss history IDs at first occurrences; -1 otherwise.
    miss_dst: torch.Tensor  # GPU destination rows paired with miss_ids.
    indices: torch.Tensor  # Int32 Top-K read rows; order/duplicates are preserved.
    entry_dest: torch.Tensor  # GPU row per first selection occurrence (scratch).
    hash_keys: torch.Tensor  # Global hash IDs; empty when using a shared table.
    hash_owners: torch.Tensor  # Global hash owner indices; empty for shared tables.
    lru_slots: torch.Tensor  # Ordinary slot IDs per request, oldest first.
    slot_order: torch.Tensor  # Protected slots, then reversed unprotected slots.
    free_counts: torch.Tensor  # Eviction-candidate count per batch row; write-only.
    miss_counts: torch.Tensor  # Unique misses per batch row, used by validation.
    current_full: torch.Tensor  # History destinations for decode inputs.
    current_hot: torch.Tensor  # GPU write rows paired with current_full.
    accepted_full: torch.Tensor  # Writeback history IDs; rejected inputs are -1.
    ready: torch.cuda.Event  # Signals prefetch metadata and swap-in completion.
    prefetched: bool = False  # resolve() must wait for ready instead of reloading.
    active_tokens: int = 0  # Prepared write rows awaiting commit.

    @property
    def device_buffers(self) -> tuple[torch.Tensor, ...]:
        """Device allocations owned here; Host history belongs to the arena."""
        return (
            self.device,
            self.keys,
            self.seeded,
            self.miss_ids,
            self.miss_dst,
            self.indices,
            self.entry_dest,
            self.hash_keys,
            self.hash_owners,
            self.lru_slots,
            self.slot_order,
            self.free_counts,
            self.miss_counts,
            self.current_full,
            self.current_hot,
            self.accepted_full,
        )

    @property
    def device_nbytes(self) -> int:
        return sum(t.nbytes for t in self.device_buffers)


_OFFLOAD_DEVICE_TENSOR_FIELDS = frozenset(
    f.name
    for f in dataclass_fields(OffloadField)
    if f.type is torch.Tensor and f.name != "host"
)
_CLEAR_COVERED_DEVICE_FIELDS = (
    frozenset({"device", "lru_slots"}) | _INVALID_INDEX_FIELDS | _ZERO_METADATA_FIELDS
)
if _CLEAR_COVERED_DEVICE_FIELDS != _OFFLOAD_DEVICE_TENSOR_FIELDS:
    raise AssertionError(
        "OffloadField clear() coverage mismatch: "
        f"{sorted(_OFFLOAD_DEVICE_TENSOR_FIELDS ^ _CLEAR_COVERED_DEVICE_FIELDS)}"
    )


def _is_contiguous_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(strides), strict=True):
        if dim != 1 and stride != expected:
            return False
        expected *= dim
    return True


def _validate_offload_host_tensor(
    host: torch.Tensor, row_shape: tuple[int, ...], *, require_pinned: bool = True
) -> None:
    if host.device.type != "cpu" or (require_pinned and not host.is_pinned()):
        raise ValueError("offloaded fields require contiguous pinned host rows")
    if tuple(host.shape[1:]) == row_shape:
        if not host.is_contiguous():
            raise ValueError("offloaded fields require contiguous pinned host rows")
        return
    if host.ndim == len(row_shape) + 2 and tuple(host.shape[2:]) == row_shape:
        page_tokens = int(host.shape[1])
        if page_tokens <= 0:
            raise ValueError(
                "paged offloaded host tensor requires positive page_tokens, "
                f"got {page_tokens}"
            )
        page_elems = page_tokens * math.prod(row_shape)
        if host.stride(0) < page_elems or not _is_contiguous_strides(
            (page_tokens, *row_shape), tuple(host.stride()[1:])
        ):
            raise ValueError(
                "paged offloaded host tensor requires contiguous intra-page rows"
            )
        return
    raise ValueError(
        f"offloaded host shape {tuple(host.shape)} is incompatible with "
        f"row shape {row_shape}"
    )


class SparseKVOffload:
    """Load selected Host KV and write accepted GPU rows back to history."""

    def __init__(
        self, arena, config: KVOffloadConfig, *, workspaces, host_storage=None
    ):
        self.config = config
        self.fields: dict[str, OffloadField] = {}
        self.prefetch_stream = torch.cuda.Stream(device=arena.device)
        self.write_stream = torch.cuda.Stream(device=arena.device)
        self.write_done = torch.cuda.Event()
        self.requests: torch.Tensor | None = None
        self.valid_requests: torch.Tensor | None = None
        self.valid_queries: torch.Tensor | None = None
        self.batch_size = 0
        self.execution_stream: torch.cuda.Stream | None = None

        host_owner = arena if host_storage is None else host_storage
        require_pinned = torch.device(arena.device).type != "cpu"
        validated = []
        for workspace in workspaces:
            name = workspace.field_id
            host = host_owner.field(name)
            _validate_offload_host_tensor(
                host, tuple(workspace.row_shape), require_pinned=require_pinned
            )
            validated.append((name, workspace, host))

        # Persistent hot KV and residency metadata belong to the kv_cache
        # memory-saver pool so sleep releases them and wake remaps them at the
        # same virtual addresses; keep ephemeral warmup tensors outside.
        memory_saver = getattr(arena, "memory_saver_adapter", None)
        kv_region = (
            memory_saver.kv_cache_region(
                device=arena.device,
                has_device_regions=True,
                enable_cpu_backup=False,
            )
            if memory_saver is not None and validated
            else nullcontext()
        )
        with kv_region:
            for name, workspace, host in validated:
                # Initialize index buffers with the invalid-row sentinel.
                metadata = {
                    key: torch.full(
                        (count,),
                        -1 if key in _INVALID_INDEX_FIELDS else 0,
                        dtype=(
                            torch.int64
                            if metadata_element_size(key) == 8
                            else torch.int32
                        ),
                        device=arena.device,
                    )
                    for key, count in workspace.metadata
                }
                self.fields[name] = OffloadField(
                    host=host,
                    device=torch.zeros(
                        (workspace.device_rows, *workspace.row_shape),
                        dtype=host.dtype,
                        device=arena.device,
                    ),
                    **metadata,
                    ready=torch.cuda.Event(),
                )
        for name, _, _ in validated:
            reset_lru(self.fields[name].lru_slots, None, hot=config.hot_tokens)
            # Admission uses scheduler int64 IDs and may first occur after graph
            # warmup. Compile this reset before accepting any live request.
            reset_lru(
                self.fields[name].lru_slots,
                torch.zeros(1, dtype=torch.int64, device=arena.device),
                hot=config.hot_tokens,
            )

    @property
    def device_nbytes(self) -> int:
        return sum(state.device_nbytes for state in self.fields.values())

    def begin(
        self, requests: torch.Tensor, *, num_extends: int, stream: torch.cuda.Stream
    ):
        """Bind a decode batch and mask null/padded scheduler slots.

        Reset per-field prefetch/current-write bookkeeping.
        """
        if num_extends:
            raise ValueError("KV offloading supports decode only, not local prefill")
        self.execution_stream = stream
        if requests.numel() > self.config.request_slots:
            raise ValueError("batch exceeds offload admission capacity")
        self.batch_size = requests.numel()
        with torch.cuda.stream(self.execution_stream):
            # Null and graph padding cannot install tags or copy KV.
            self.valid_requests = (requests > 0) & (
                requests < self.config.request_slots - 1
            )
            self.requests = torch.where(self.valid_requests, requests, 0)
            self.valid_queries = (
                self.valid_requests
                if self.config.queries == 1
                else self.valid_requests.repeat_interleave(self.config.queries)
            )
            for state in self.fields.values():
                state.prefetched = False
                state.active_tokens = 0

    def seed(self, name, history_rows, hot_rows, *, stream=None):
        """Copy initial offloading history rows and install their hot tags.

        The GPU seed flags avoid reinitializing established request slots.
        """
        if name not in self.fields:
            return
        state = self.fields[name]
        target_stream = self.execution_stream if stream is None else stream
        if target_stream is not self.execution_stream:
            target_stream.wait_stream(self.execution_stream)

        with torch.cuda.stream(target_stream):
            # The kernel skips reads and writes for request slot zero.
            seed_rows(
                state.host,
                state.device,
                state.keys,
                state.seeded,
                self.requests,
                history_rows,
                hot_rows,
            )
        if target_stream is not self.execution_stream:
            self.requests.record_stream(target_stream)
            history_rows.record_stream(target_stream)
            hot_rows.record_stream(target_stream)

    def _prepare(self, state, positions, full, *, stream=None):
        """Install current-token history tags and reserve GPU write rows.

        This prepares offloading metadata, not the consumer's KV projection.
        Current rows resolve to reserved/ring storage rather than stale Host KV.
        """
        if self.requests is None:
            raise RuntimeError("offload request metadata has not been prepared")
        n = full.numel()
        if n != self.batch_size * self.config.queries:
            raise ValueError(
                "offload query width differs from the configured verify width"
            )
        target_stream = self.execution_stream if stream is None else stream
        with torch.cuda.stream(target_stream):
            if not self.config.cyclic_tokens:
                state.keys.view(self.config.request_slots, -1)[
                    :, self.config.hot_tokens :
                ].index_fill_(0, self.requests.long(), -1)

            full = torch.where(self.valid_queries, full, -1)
            state.current_full[:n].copy_(full)
            state.active_tokens = n
            current_slots(
                self.requests,
                positions,
                full,
                state.keys,
                state.current_hot[:n],
                hot=self.config.hot_tokens,
                stride=self.config.buffer_tokens,
                queries=self.config.queries,
                cyclic=self.config.cyclic_tokens,
            )

    def _load(self, name, state, topk):
        """Resolve offloading hits/misses, update LRU, and load Host misses.

        materialize writes one hot slot per selection entry, retaining masks,
        order, and duplicates while coalescing physical loads internally.
        """
        n = topk.numel()
        with torch.profiler.record_function(f"kv_offload.swap_in.{name}"):
            # The resolver returns invalid indices for request slot zero.
            materialize(
                topk,
                self.requests,
                state.keys,
                state.current_hot,
                state.miss_ids,
                state.miss_dst,
                state.indices[:n],
                state.host,
                state.device,
                state.lru_slots,
                state.slot_order,
                state.free_counts,
                state.miss_counts,
                state.entry_dest,
                state.hash_keys,
                state.hash_owners,
                hot=self.config.hot_tokens,
                stride=self.config.buffer_tokens,
                queries=self.config.queries,
            )

    def prefetch(self, name: str, topk, positions, full):
        """Prepare offloading writes and load this consumer on a side stream.

        ready covers lookup, mapping, and Host-to-hot copies. It does not
        cover the consumer's later projection of its current-token KV.
        """
        if not self.config.overlap or name not in self.fields:
            return
        state = self.fields[name]
        # seed -> _prepare -> _load on prefetch_stream overlaps
        # q_b_proj + w_kc on execution_stream before attention waits on ready.
        self.prefetch_stream.wait_stream(self.execution_stream)
        with torch.cuda.stream(self.prefetch_stream):
            self._prepare(state, positions, full, stream=self.prefetch_stream)
            self._load(name, state, topk)
            state.ready.record()
        self.requests.record_stream(self.prefetch_stream)
        self.valid_queries.record_stream(self.prefetch_stream)
        topk.record_stream(self.prefetch_stream)
        positions.record_stream(self.prefetch_stream)
        full.record_stream(self.prefetch_stream)
        state.prefetched = True

    def resolve(self, name: str, topk, positions, full):
        """Join offloading prefetch or load inline, then return GPU reads/writes."""
        state = self.fields[name]
        if state.prefetched:
            self.execution_stream.wait_event(state.ready)
            state.prefetched = False
        else:
            self._prepare(state, positions, full)
            with torch.cuda.stream(self.execution_stream):
                self._load(name, state, topk)
        return (
            state.indices[: topk.numel()].view_as(topk),
            state.current_hot[: full.numel()],
        )

    def commit(self, accepted: torch.Tensor):
        """Write accepted offloading compute rows back to authoritative Host KV.

        Decode masks rejected verify inputs.
        The execution stream joins write_done before scheduler completion,
        including EOS rounds, cancellation cleanup, and request-slot reuse.
        """
        self.write_stream.wait_stream(self.execution_stream)
        with torch.cuda.stream(self.write_stream):
            for name, state in self.fields.items():
                n = state.active_tokens
                if not n:
                    continue
                with torch.profiler.record_function(f"kv_offload.write_through.{name}"):
                    accepted_ids(
                        state.current_full[:n],
                        accepted,
                        state.accepted_full[:n],
                        queries=self.config.queries,
                    )
                    copy_rows(
                        state.host,
                        state.device,
                        state.accepted_full[:n],
                        state.current_hot[:n],
                        writeback=True,
                    )
            self.write_done.record()
        self.execution_stream.wait_event(self.write_done)
        # Drop per-step ordinary-allocator tensors once writeback is ordered;
        # keep execution_stream and active_tokens for repeated graph replays.
        self.requests = None
        self.valid_requests = None
        self.valid_queries = None

    def synchronize(self):
        self.prefetch_stream.synchronize()
        self.write_stream.synchronize()

    def clear_step_state(self) -> None:
        """Drop per-step batch tensors so sleep retains no ordinary GPU memory."""
        self.requests = None
        self.valid_requests = None
        self.valid_queries = None
        self.batch_size = 0
        self.execution_stream = None
        for state in self.fields.values():
            state.prefetched = False
            state.active_tokens = 0

    def prepare_release(self) -> None:
        """Drain offload copy streams and release transient step tensors."""
        self.synchronize()
        self.clear_step_state()

    def reset_requests(self, requests: torch.Tensor, *, stream: torch.cuda.Stream):
        """Invalidate KV offloading slots when their history view is reset.

        Used before PD landing reassigns a recycled request slot.
        After PD, the scheduler waits for transfer completion before decode;
        only then may the hot buffer be seeded from the new history.
        """
        # GPU fences preserve slot ownership without blocking the forward
        # thread on unrelated requests' side-stream work.
        stream.wait_stream(self.prefetch_stream)
        stream.wait_stream(self.write_stream)

        with torch.cuda.stream(stream):
            req_idx = requests.long()
            for state in self.fields.values():
                state.keys.view(self.config.request_slots, -1).index_fill_(
                    0, req_idx, -1
                )
                state.seeded.index_fill_(0, req_idx, 0)
                reset_lru(state.lru_slots, req_idx, hot=self.config.hot_tokens)

    def release_probe_storage(self) -> None:
        """Discard a quiesced probe's hot KV, metadata and prepared batch storage.

        The caller has drained the device and destroyed the captured graphs.
        Retained views must not execute again. The arena releases Host history.
        """
        for state in self.fields.values():
            for buffer in state.device_buffers:
                buffer.untyped_storage().resize_(0)
        for buffer in (self.requests, self.valid_requests, self.valid_queries):
            if buffer is not None and buffer.untyped_storage().size() > 0:
                buffer.untyped_storage().resize_(0)

    def clear(self):
        self.clear_step_state()
        for state in self.fields.values():
            state.device.zero_()
            for name in _INVALID_INDEX_FIELDS:
                getattr(state, name).fill_(-1)
            for name in _ZERO_METADATA_FIELDS:
                getattr(state, name).zero_()
            reset_lru(state.lru_slots, None, hot=self.config.hot_tokens)
