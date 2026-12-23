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

"""Stream-ordered verify capture with asynchronous Track A JSONL output."""

from __future__ import annotations

import atexit
import json
import math
import os
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum, auto
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.drafter.base import VerifyObservation


_TRACE_DRAFT_WIDTH = 7
_DUMP_DIR_ENV = "TOKENSPEED_VERIFY_DUMP_DIR"
_PROB_FIELDS = ("q_max", "q_selected", "excluded_mass")
_ROUND_LINKAGE_FIELDS = ("graph_replay", "checkpoint_path")
_REQUEST_LINKAGE_FIELDS = ("temperature", "seed", "prompt_sha256")
_EXPERT_FIELDS = {
    "layer_id",
    "active_expert_count",
    "expert_ids_topk_or_hist",
    "zero_expert_count",
    "real_expert_count",
    "max_rows_per_expert",
    "padded_rows_excluded",
}


def is_dump_enabled() -> bool:
    """Return whether TOKENSPEED_VERIFY_DUMP_DIR requests capture."""
    return bool(os.environ.get(_DUMP_DIR_ENV))


class SlotState(Enum):
    FREE = auto()
    COPY_IN_FLIGHT = auto()
    READY = auto()
    WRITING = auto()


class _CopyEvent(Protocol):
    def record(self, stream: Any = None) -> None: ...
    def query(self) -> bool: ...
    def synchronize(self) -> None: ...


class _CpuEvent:
    def record(self, stream: Any = None) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


@dataclass(frozen=True, kw_only=True)
class VerifyRound:
    """Scheduling metadata. Request and slot IDs are in active row order.

    Replica, EP group and rank are configured once on the observer. Supply
    routing statistics only after excluding graph padding in the producer.
    A missing step ID advances the observer's step counter. Missing request
    IDs are derived from the active slot IDs.
    """

    step_id: int | None
    graph_bs: int
    query_capacity: int
    request_ids: Sequence[str | int] | torch.Tensor | None
    slot_ids: Sequence[int]
    proposal_step_id: int | None = None
    feedback_available_step: int | None = None
    proposal_kind: str = "dflash"
    forced_single: bool = False
    replay_variant: str = "default"
    routed_expert_stats: dict | list[dict] | None = None
    graph_replay: bool | None = None
    checkpoint_path: str | None = None
    temperature: float | Sequence[float | None] | None = None
    seed: int | Sequence[int | None] | None = None
    prompt_sha256: str | Sequence[str | None] | None = None


@dataclass(frozen=True)
class _DroppedGeneration:
    request_id: str | int
    first_generation: int | None
    count: int = 1


@dataclass(frozen=True)
class _Batch:
    fields: dict
    host_rows: dict[str, tuple]
    copied: dict[str, int]
    dropped_generations: dict[int, _DroppedGeneration]
    expert_stats: dict | list[dict] | None


@dataclass
class _Slot:
    host: dict[str, torch.Tensor]
    event: _CopyEvent
    state: SlotState = SlotState.FREE
    batch: _Batch | None = None


def _snapshot_expert_stats(stats: dict | list[dict] | None) -> dict | list[dict] | None:
    if stats is None:
        return None
    entries = stats if isinstance(stats, list) else [stats]
    if not entries or any(
        not isinstance(entry, dict)
        or not _EXPERT_FIELDS.issubset(entry)
        or entry["padded_rows_excluded"] is not True
        for entry in entries
    ):
        raise ValueError(
            "Routing stats must include all Track A fields and exclude padding"
        )
    return deepcopy(stats)


class VerifyObserver:
    """One rank's four-slot copy ring and FIFO JSONL writer.

    The producer owns the device tensors and supplies the stream on which they
    are produced and reused. The observer owns the host buffers. The optional
    expert sidecar should be outside the input directory when scanning a trace
    with the Track A tools, which recursively read every JSONL file.
    """

    def __init__(
        self,
        dump_dir: str | Path,
        *,
        max_bs: int,
        device: str | torch.device = "cpu",
        spec_num_tokens: int = 8,
        replica_id: int = 0,
        ep_group_id: int | str = 0,
        rank: int = 0,
        async_writer: bool = True,
        emit_padded_rows: bool = False,
        expert_stats_path: str | Path | None = None,
        event_factory: Callable[[], _CopyEvent] | None = None,
        stream: Any = None,
    ) -> None:
        if max_bs < 1 or spec_num_tokens < 2:
            raise ValueError(
                "Verify capture requires max_bs >= 1 and spec_num_tokens >= 2"
            )
        if (
            type(replica_id) is not int
            or replica_id < 0
            or type(rank) is not int
            or rank < 0
        ):
            raise ValueError("replica_id and rank must be non-negative integers")
        self.device = torch.device(device)
        self.max_bs = max_bs
        self.draft_width = spec_num_tokens - 1
        self._identity = dict(replica_id=replica_id, ep_group_id=ep_group_id, rank=rank)
        self._emit_padded_rows = emit_padded_rows
        self._stream = stream
        self._device_module = (
            None if self.device.type == "cpu" else torch.get_device_module(self.device)
        )
        if self._device_module is not None:
            if not self._device_module.is_available():
                raise ValueError(f"Verify capture device {self.device} is unavailable")
            if self.device.index is None:
                self.device = torch.device(
                    self.device.type, self._device_module.current_device()
                )
            if stream is not None and stream.device != self.device:
                raise ValueError(f"Verify copy stream must be on {self.device}")
        if event_factory is None:
            event_factory = (
                _CpuEvent if self._device_module is None else self._device_module.Event
            )

        buffers = {
            "request_id": ((max_bs,), torch.int64),
            "slot_id": ((max_bs,), torch.int64),
            "slot_generation": ((max_bs,), torch.int64),
            "forced_single": ((max_bs,), torch.bool),
            "raw_verify_accept_len": ((max_bs,), torch.int32),
            "committed_len": ((max_bs,), torch.int32),
            "ended": ((max_bs,), torch.int32),
            "qlen": ((max_bs,), torch.int32),
            "query_start_loc": ((max_bs + 1,), torch.int64),
            "seq_lens": ((max_bs,), torch.int32),
            "frontier": ((max_bs,), torch.int32),
            "candidate_ids": ((max_bs, self.draft_width), torch.int32),
            "confidence": ((max_bs, self.draft_width, 3), torch.float32),
            "valid_flag": ((max_bs,), torch.bool),
        }
        self._slots = tuple(
            _Slot(
                {
                    name: torch.empty(
                        shape,
                        dtype=dtype,
                        device="cpu",
                        pin_memory=self._device_module is not None,
                    )
                    for name, (shape, dtype) in buffers.items()
                },
                event_factory(),
            )
            for _ in range(4)
        )
        self._pending: deque[_Slot] = deque()
        self._next_slot = 0
        self._condition = Condition()
        self._write_lock = Lock()
        self._close_lock = Lock()
        self._closed = False
        self._writer_error: Exception | None = None
        self._dropped_count = 0
        self._dropped_batches = 0
        self._last_step_id = -1
        self._generations: dict[int, tuple[str | int, int]] = {}
        self._dropped_generations: dict[int, _DroppedGeneration] = {}
        self._callback: Callable[[VerifyObservation], bool] | None = None

        directory = Path(dump_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.trace_path = (
            directory / f"verify-r{replica_id}-{rank}-{os.getpid()}-{uuid4().hex}.jsonl"
        )
        self.expert_stats_path = (
            Path(expert_stats_path) if expert_stats_path is not None else None
        )
        with ExitStack() as stack:
            self._trace = stack.enter_context(
                self.trace_path.open("x", encoding="utf-8")
            )
            self._expert_trace = None
            if self.expert_stats_path is not None:
                self.expert_stats_path.parent.mkdir(parents=True, exist_ok=True)
                self._expert_trace = stack.enter_context(
                    self.expert_stats_path.open("x", encoding="utf-8")
                )
            self._files = stack.pop_all()

        self._worker = (
            Thread(target=self._writer_loop, name="verify-observer", daemon=True)
            if async_writer
            else None
        )
        if self._worker is not None:
            self._worker.start()
        atexit.register(self.close)

    @classmethod
    def from_env(cls, **kwargs) -> VerifyObserver | None:
        """Create an observer with the given options when dump capture is enabled."""
        directory = os.environ.get(_DUMP_DIR_ENV)
        return cls(directory, **kwargs) if directory else None

    @property
    def dropped_count(self) -> int:
        with self._condition:
            return self._dropped_count

    @property
    def dropped_batches(self) -> int:
        with self._condition:
            return self._dropped_batches

    @property
    def slot_states(self) -> tuple[SlotState, ...]:
        with self._condition:
            return tuple(slot.state for slot in self._slots)

    def prepare_round(
        self,
        round_info: VerifyRound,
        *,
        seq_lens: torch.Tensor,
        frontier: torch.Tensor | None = None,
        candidate_ids: torch.Tensor | None = None,
        valid_flag: torch.Tensor | None = None,
    ) -> None:
        """Supply the scheduling fields for the next execution-thread callback."""

        def observe(observation: VerifyObservation) -> bool:
            return self.observe_device_round(
                replace(round_info, **_observation_linkage(observation)),
                seq_lens=seq_lens,
                frontier=frontier,
                candidate_ids=candidate_ids,
                valid_flag=valid_flag,
                raw_verify_accept_len=observation.raw_verify_accept_len,
                committed_len=observation.committed_len,
                request_ends=observation.request_ends,
                query_lengths=observation.query_lengths,
                draft_confidence=observation.draft_confidence,
            )

        with self._condition:
            if self._closed:
                raise RuntimeError("Verify observer is closed")
            if self._callback is not None:
                raise RuntimeError(
                    "Previous VerifyObservation callback is still pending"
                )
            self._callback = observe

    def __call__(self, observation: VerifyObservation) -> bool:
        """Accept a prepared snapshot or a self-contained observation."""
        with self._condition:
            callback = self._callback
            self._callback = None
        if callback is not None:
            return callback(observation)

        seq_lens = getattr(observation, "seq_lens", None)
        if seq_lens is None:
            raise RuntimeError(
                "Call prepare_round or provide seq_lens on VerifyObservation"
            )
        raw_actual_bs = getattr(observation, "actual_bs", None)
        raw_graph_bs = getattr(observation, "graph_bs", None)
        if raw_actual_bs is None or (raw_actual_bs == 0 and not raw_graph_bs):
            actual_bs = seq_lens.shape[0]
        else:
            actual_bs = raw_actual_bs
        graph_bs = raw_graph_bs if raw_graph_bs else max(1, actual_bs)
        query_capacity = getattr(observation, "query_capacity", 0) or (
            graph_bs * (self.draft_width + 1)
        )
        request_ids = getattr(observation, "request_id", None)
        if (
            request_ids is not None
            and not isinstance(request_ids, torch.Tensor)
            and len(request_ids) == 0
            and actual_bs > 0
        ):
            request_ids = None
        return self.observe_device_round(
            VerifyRound(
                step_id=getattr(observation, "step_id", None),
                graph_bs=graph_bs,
                query_capacity=query_capacity,
                request_ids=request_ids,
                slot_ids=(),
                proposal_step_id=getattr(observation, "proposal_step_id", None),
                feedback_available_step=getattr(
                    observation, "feedback_available_step", None
                ),
                proposal_kind=getattr(observation, "proposal_kind", "dflash"),
                replay_variant=getattr(observation, "replay_variant", "default"),
                routed_expert_stats=getattr(observation, "routed_expert_stats", None),
                **_observation_linkage(observation),
            ),
            actual_bs=actual_bs,
            slot_ids=getattr(observation, "slot_id", None),
            slot_generations=getattr(observation, "slot_generation", None),
            forced_single=getattr(observation, "forced_single", None),
            raw_verify_accept_len=getattr(observation, "raw_verify_accept_len", None),
            committed_len=getattr(observation, "committed_len", None),
            request_ends=getattr(observation, "request_ends", None),
            query_lengths=getattr(observation, "query_lengths", None),
            query_start_loc=getattr(observation, "query_start_loc", None),
            draft_confidence=getattr(observation, "draft_confidence", None),
            seq_lens=seq_lens,
            frontier=getattr(observation, "frontier", None),
            candidate_ids=getattr(observation, "candidate_ids", None),
            valid_flag=getattr(observation, "valid_flag", None),
        )

    def observe_device_round(
        self,
        round_info: VerifyRound,
        *,
        raw_verify_accept_len: torch.Tensor | None = None,
        committed_len: torch.Tensor | None = None,
        request_ends: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        query_lengths: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        frontier: torch.Tensor | None = None,
        candidate_ids: torch.Tensor | None = None,
        draft_confidence: torch.Tensor | None = None,
        valid_flag: torch.Tensor | None = None,
        slot_ids: Sequence[int] | torch.Tensor | None = None,
        slot_generations: Sequence[int] | torch.Tensor | None = None,
        forced_single: bool | Sequence[bool] | torch.Tensor | None = None,
        actual_bs: int | None = None,
    ) -> bool:
        """Enqueue active prefixes, returning False when all four slots are busy.

        Active rows require raw and committed lengths, end flags and sequence
        lengths. An idle round needs only round_info. Pass either query_lengths
        or the CSR query_start_loc for shortened verification. Candidate IDs
        exclude the frontier token. Missing frontier/candidates use -1.
        Draft confidence columns are peak, selected and excluded mass.
        Track A vectors keep the first seven proposal positions and pad
        unfilled positions.
        Overrides use active row order. actual_bs selects the active prefix
        when metadata includes graph padding. A scalar forced_single applies
        to every active row, as do scalar request linkage fields.
        """
        slots = round_info.slot_ids if slot_ids is None else slot_ids
        requests = round_info.request_ids
        forced = round_info.forced_single if forced_single is None else forced_single
        if actual_bs is None:
            actual_bs = len(slots) if requests is None else len(requests)
            if len(slots) != actual_bs:
                raise ValueError(
                    "Supply a non-negative slot ID for every active request"
                )
        feedback_step = round_info.feedback_available_step
        graph_bs = round_info.graph_bs
        capacity = round_info.query_capacity
        if (
            type(actual_bs) is not int
            or type(graph_bs) is not int
            or not 0 <= actual_bs <= graph_bs <= self.max_bs
            or graph_bs < 1
            or type(capacity) is not int
            or not max(1, actual_bs) <= capacity <= graph_bs * (self.draft_width + 1)
        ):
            raise ValueError("Invalid actual_bs, graph_bs or query_capacity")
        host_rows = {}
        tensor_rows = {}
        row_metadata = (
            ("slot_id", slots),
            ("request_id", requests),
            ("slot_generation", slot_generations),
            ("forced_single", None if isinstance(forced, bool) else forced),
        )
        for name, values in row_metadata:
            if isinstance(values, torch.Tensor):
                tensor_rows[name] = values
            elif values is not None:
                if len(values) < actual_bs:
                    raise ValueError(f"Supply {name} for every active request")
                host_rows[name] = tuple(values[:actual_bs])
        for name in _REQUEST_LINKAGE_FIELDS:
            values = getattr(round_info, name)
            if values is None:
                continue
            if isinstance(values, Sequence) and not isinstance(values, str):
                if len(values) < actual_bs:
                    raise ValueError(f"Supply {name} for every active request")
                host_rows[name] = tuple(values[:actual_bs])
            else:
                host_rows[name] = (values,) * actual_bs
        if "slot_id" in host_rows:
            self._validate_slots(host_rows["slot_id"])
        if any(
            type(request) not in (str, int)
            for request in host_rows.get("request_id", ())
        ):
            raise ValueError("Request IDs must be strings or integers")
        if query_lengths is not None and query_start_loc is not None:
            raise ValueError("Supply query lengths or CSR starts")
        if actual_bs and any(
            source is None
            for source in (raw_verify_accept_len, committed_len, request_ends, seq_lens)
        ):
            raise ValueError("Active verify rows require lengths and end flags")

        with self._condition:
            if self._closed:
                raise RuntimeError("Verify observer is closed")
            self._raise_writer_error()
            step = round_info.step_id
            if step is None:
                step = self._last_step_id + 1
            prop_step = round_info.proposal_step_id
            if prop_step is None:
                prop_step = step
            if (
                type(step) is not int
                or type(prop_step) is not int
                or not 0 <= prop_step <= step
                or (
                    feedback_step is not None
                    and (type(feedback_step) is not int or feedback_step < prop_step)
                )
            ):
                raise ValueError("Invalid verification, proposal or feedback step")
            if step <= self._last_step_id:
                raise ValueError(
                    "Verify rounds must be submitted in increasing step order"
                )

            # FIFO retirement means the next slot is busy only when the ring is full.
            slot = self._slots[self._next_slot]
            if slot.state is not SlotState.FREE:
                self._note_dropped_generations(host_rows, tensor_rows)
                self._last_step_id = step
                self._dropped_batches += 1
                self._dropped_count += (
                    graph_bs
                    if (actual_bs > 0 and self._emit_padded_rows)
                    else max(1, actual_bs)
                )
                return False

            sources = {}
            if actual_bs:
                for name, source in (
                    ("raw_verify_accept_len", raw_verify_accept_len),
                    ("committed_len", committed_len),
                    ("ended", request_ends),
                    ("qlen", query_lengths),
                    ("query_start_loc", query_start_loc),
                    ("seq_lens", seq_lens),
                    ("frontier", frontier),
                    ("candidate_ids", candidate_ids),
                    ("confidence", draft_confidence),
                    ("valid_flag", valid_flag),
                    *tensor_rows.items(),
                ):
                    if source is None:
                        continue
                    host = slot.host[name]
                    count = actual_bs + (name == "query_start_loc")
                    if name == "forced_single" and source.ndim == 0:
                        source = source.view(1)
                        count = 1
                    if (
                        source.ndim != host.ndim
                        or source.shape[0] < count
                        or source.shape[1:] != host.shape[1:]
                    ):
                        raise ValueError(
                            f"Invalid shape for verify field {name}: {source.shape}"
                        )
                    if source.device.type != "cpu" and source.device != self.device:
                        raise ValueError(
                            f"Verify field {name} is on {source.device}; expected {self.device}"
                        )
                    sources[name] = source[:count]

            batch = _Batch(
                fields=dict(
                    **self._identity,
                    step_id=step,
                    proposal_step_id=prop_step,
                    feedback_available_step=feedback_step,
                    actual_bs=actual_bs,
                    graph_bs=graph_bs,
                    query_capacity=capacity,
                    proposal_kind=round_info.proposal_kind,
                    forced_single=forced if isinstance(forced, bool) else False,
                    replay_variant=round_info.replay_variant,
                    **{
                        name: value
                        for name in _ROUND_LINKAGE_FIELDS
                        if (value := getattr(round_info, name)) is not None
                    },
                ),
                host_rows=host_rows,
                copied={name: source.shape[0] for name, source in sources.items()},
                dropped_generations=self._dropped_generations,
                expert_stats=(
                    _snapshot_expert_stats(round_info.routed_expert_stats)
                    if actual_bs
                    else None
                ),
            )
            self._enqueue(slot, batch, sources)
            self._dropped_generations = {}
            self._last_step_id = step
            return True

    @staticmethod
    def _validate_slots(slots: Sequence[int]) -> None:
        if any(type(slot) is not int or slot < 0 for slot in slots):
            raise ValueError("Supply a non-negative slot ID for every active request")
        if len(set(slots)) != len(slots):
            raise ValueError("Active slot IDs must be distinct")

    def _note_dropped_generations(self, host_rows: dict, tensor_rows: dict) -> None:
        # Keep the last run of host-visible requests for each slot. Apply it
        # after earlier copies retire so inferred generations include these drops.
        if {"slot_id", "request_id", "slot_generation"}.intersection(tensor_rows):
            return
        slots = host_rows.get("slot_id", ())
        requests = host_rows.get("request_id")
        generations = host_rows.get("slot_generation")
        for i, slot in enumerate(slots):
            request = requests[i] if requests is not None else f"slot-{slot}"
            previous = self._dropped_generations.get(slot)
            if generations is not None:
                update = _DroppedGeneration(request, generations[i])
            elif previous is None:
                update = _DroppedGeneration(request, None)
            elif previous.request_id != request:
                update = _DroppedGeneration(request, 0)
            else:
                update = _DroppedGeneration(
                    request, previous.first_generation, previous.count + 1
                )
            self._dropped_generations[slot] = update

    def _enqueue(
        self, slot: _Slot, batch: _Batch, sources: dict[str, torch.Tensor]
    ) -> None:
        module = self._device_module
        stream = self._stream
        context = nullcontext()
        if module is not None:
            if stream is None:
                stream = module.current_stream(self.device)
            else:
                context = module.stream(stream)
        with context, torch.no_grad():
            slot.state = SlotState.COPY_IN_FLIGHT
            try:
                for name, source in sources.items():
                    slot.host[name][: source.shape[0]].copy_(source, non_blocking=True)
                slot.batch = batch
            finally:
                # Fence any copies already submitted if a later copy raises.
                try:
                    slot.event.record(stream)
                except Exception as exc:
                    self._writer_error = exc
                    self._condition.notify_all()
                    raise
                self._pending.append(slot)
                self._next_slot = (self._next_slot + 1) % len(self._slots)
                self._condition.notify_all()

    def poll(self) -> int:
        """Publish completed copies as READY without waiting on device work."""
        ready = 0
        with self._condition:
            for slot in self._pending:
                if slot.state is SlotState.COPY_IN_FLIGHT and slot.event.query():
                    slot.state = SlotState.READY
                    ready += 1
        return ready

    def write_ready_slots(self) -> int:
        """Write the READY prefix in enqueue order and return its round count."""
        with self._write_lock:
            self._raise_writer_error()
            return self._write_ready_slots()

    def _write_ready_slots(self) -> int:
        written = 0
        while True:
            with self._condition:
                if not self._pending or self._pending[0].state is not SlotState.READY:
                    return written
                slot = self._pending.popleft()
                slot.state = SlotState.WRITING
                dropped = self._dropped_count
            try:
                if slot.batch is not None:
                    self._write_batch(slot, slot.batch, dropped)
                    written += 1
            finally:
                with self._condition:
                    slot.batch = None
                    slot.state = SlotState.FREE

    def _write_batch(self, slot: _Slot, batch: _Batch, dropped: int) -> None:
        actual_bs = batch.fields["actual_bs"]
        data = dict(batch.host_rows)
        data.update(
            (name, slot.host[name][:count].tolist())
            for name, count in batch.copied.items()
        )
        if "query_start_loc" in data:
            starts = data["query_start_loc"]
            data["qlen"] = [end - start for start, end in zip(starts, starts[1:])]
        self._resolve_generations(data, batch.dropped_generations)
        common = dict(**batch.fields, dropped_count=dropped)
        rows = [self._active_row(common, batch, data, i) for i in range(actual_bs)]
        num_padded = (
            batch.fields["graph_bs"] - actual_bs if self._emit_padded_rows else 0
        )
        if not actual_bs:
            num_padded = 1
        padded_row = dict(
            **common,
            request_id=None,
            slot_id=-1,
            slot_generation=0,
            seq_lens=0,
            frontier=-1,
            candidate_ids=[-1] * _TRACE_DRAFT_WIDTH,
            **{name: [0.0] * _TRACE_DRAFT_WIDTH for name in _PROB_FIELDS},
            raw_verify_accept_len=0,
            committed_len=0,
            qlen=0,
            valid_flag=False,
            ended=False,
            padded=True,
            routed_expert_stats=None,
        )
        rows.extend([padded_row] * num_padded)

        trace = "".join(f"{json.dumps(row, allow_nan=False)}\n" for row in rows)
        if self._expert_trace is not None and batch.expert_stats is not None:
            keys = (
                *self._identity,
                "step_id",
                "request_id",
                "slot_id",
                "slot_generation",
                "routed_expert_stats",
            )
            sidecar = [{key: row[key] for key in keys} for row in rows[:actual_bs]]
            self._expert_trace.write(
                "".join(f"{json.dumps(row, allow_nan=False)}\n" for row in sidecar)
            )
        self._trace.write(trace)

    def _resolve_generations(
        self, data: dict, dropped_generations: dict[int, _DroppedGeneration]
    ) -> None:
        for slot, dropped in dropped_generations.items():
            first = dropped.first_generation
            if first is None:
                first = self._next_generation(slot, dropped.request_id)
            self._generations[slot] = (dropped.request_id, first + dropped.count - 1)

        slots = data.get("slot_id", ())
        self._validate_slots(slots)
        if "request_id" not in data:
            data["request_id"] = tuple(f"slot-{slot}" for slot in slots)
        requests = data["request_id"]
        if "slot_generation" not in data:
            data["slot_generation"] = tuple(
                self._next_generation(slot, request)
                for slot, request in zip(slots, requests, strict=True)
            )
        for slot, request, generation in zip(
            slots, requests, data["slot_generation"], strict=True
        ):
            self._generations[slot] = (request, generation)

    def _next_generation(self, slot: int, request: str | int) -> int:
        previous_request, previous_generation = self._generations.get(slot, (None, -1))
        return previous_generation + 1 if previous_request == request else 0

    def _active_row(self, common: dict, batch: _Batch, data: dict, i: int) -> dict:
        slot_id = data["slot_id"][i]
        seq_len = data["seq_lens"][i]
        qlen = data["qlen"][i] if "qlen" in data else self.draft_width + 1
        raw = data["raw_verify_accept_len"][i]
        committed = data["committed_len"][i]
        ended = bool(data["ended"][i])
        min_committed = 0 if ended else 1
        if (
            seq_len < 1
            or not 1 <= qlen <= self.draft_width + 1
            or not 1 <= raw <= qlen
            or not min_committed <= committed <= raw
            or (not ended and committed != raw)
        ):
            raise ValueError(
                f"Invalid verify row at step {common['step_id']}, slot {slot_id}: "
                f"seq_len={seq_len}, qlen={qlen}, raw={raw}, committed={committed}, ended={ended}"
            )

        confidence = data["confidence"][i] if "confidence" in data else None
        valid = (
            data["valid_flag"][i] if "valid_flag" in data else confidence is not None
        )
        probability_vectors = [[0.0] * _TRACE_DRAFT_WIDTH for _ in _PROB_FIELDS]
        if valid:
            if confidence is None or any(
                not all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in values)
                or values[1] > values[0] + 1e-6
                for values in confidence
            ):
                raise ValueError(
                    f"Invalid draft confidence at step {common['step_id']}, slot {slot_id}"
                )
            for pos, values in enumerate(confidence[:_TRACE_DRAFT_WIDTH]):
                for vector, value in zip(probability_vectors, values, strict=True):
                    vector[pos] = value
        candidate_ids = (
            data["candidate_ids"][i][:_TRACE_DRAFT_WIDTH]
            if "candidate_ids" in data
            else []
        )
        forced = data.get("forced_single")
        return dict(
            common,
            request_id=data["request_id"][i],
            slot_id=slot_id,
            slot_generation=data["slot_generation"][i],
            forced_single=(
                common["forced_single"]
                if forced is None
                else forced[0 if len(forced) == 1 else i]
            ),
            seq_lens=seq_len,
            frontier=data["frontier"][i] if "frontier" in data else -1,
            candidate_ids=candidate_ids
            + [-1] * (_TRACE_DRAFT_WIDTH - len(candidate_ids)),
            **dict(zip(_PROB_FIELDS, probability_vectors, strict=True)),
            raw_verify_accept_len=raw,
            committed_len=committed,
            qlen=qlen,
            valid_flag=valid,
            ended=ended,
            padded=False,
            routed_expert_stats=batch.expert_stats,
            **{
                name: data[name][i]
                for name in _REQUEST_LINKAGE_FIELDS
                if name in data and data[name][i] is not None
            },
        )

    def _raise_writer_error(self) -> None:
        if self._writer_error is not None:
            raise RuntimeError("Verify observer writer failed") from self._writer_error

    def _writer_loop(self) -> None:
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._closed or self._pending or self._writer_error
                    )
                    if self._closed or self._writer_error is not None:
                        return
                self.poll()
                if not self.write_ready_slots():
                    with self._condition:
                        if not self._closed:
                            self._condition.wait(timeout=0.001)
        except Exception as exc:
            with self._condition:
                self._writer_error = exc
                self._condition.notify_all()

    def flush(self) -> None:
        """Wait for copies pending at entry, write completed rows and flush files."""
        with self._write_lock:
            with self._condition:
                pending_events = [
                    slot.event
                    for slot in self._pending
                    if slot.state is SlotState.COPY_IN_FLIGHT
                ]
            for event in pending_events:
                event.synchronize()
            self.poll()
            self._raise_writer_error()
            self._write_ready_slots()
            self._trace.flush()
            if self._expert_trace is not None:
                self._expert_trace.flush()

    def close(self) -> None:
        """Stop submissions, drain the ring and close both outputs."""
        with self._close_lock:
            with self._condition:
                if self._closed:
                    return
                self._closed = True
                self._callback = None
                self._condition.notify_all()
            try:
                if self._worker is not None:
                    self._worker.join()
                self.flush()
            finally:
                atexit.unregister(self.close)
                self._files.close()

    def __enter__(self) -> VerifyObserver:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def _observation_linkage(observation: VerifyObservation) -> dict:
    return {
        name: value
        for name in (*_ROUND_LINKAGE_FIELDS, *_REQUEST_LINKAGE_FIELDS)
        if (value := getattr(observation, name, None)) is not None
    }
