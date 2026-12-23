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

"""Behavioral tests for stream-ordered Track A trace capture."""

import hashlib
import json
import os
import runpy
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

if find_spec("torch_npu") is not None:
    import torch_npu  # noqa: F401

from tokenspeed.runtime.execution.drafter.verify_observer import (
    SlotState,
    VerifyObserver,
    VerifyRound,
    is_dump_enabled,
)

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


class ManualCopyEvent:
    def __init__(self, device_event=None):
        self.device_event = device_event
        self.complete = False
        self.stream = None
        self.queried = Event()

    def record(self, stream=None):
        if self.device_event is not None:
            self.device_event.record(stream)
        self.stream = stream
        self.complete = False

    def query(self):
        complete = self.complete and (
            self.device_event is None or self.device_event.query()
        )
        self.queried.set()
        return complete

    def synchronize(self):
        if self.device_event is not None:
            self.device_event.synchronize()
        self.complete = True


def _round(step=0, *, requests=("request",), slots=(4,), graph_bs=1, **kwargs):
    return VerifyRound(
        step_id=step,
        request_ids=requests,
        slot_ids=slots,
        graph_bs=graph_bs,
        query_capacity=graph_bs * 8,
        **kwargs,
    )


def _tensors(bs=1, *, device="cpu", raw=6, committed=None, ended=False):
    return {
        "raw_verify_accept_len": torch.full(
            (bs,), raw, dtype=torch.int32, device=device
        ),
        "committed_len": torch.full(
            (bs,),
            raw if committed is None else committed,
            dtype=torch.int32,
            device=device,
        ),
        "request_ends": torch.full((bs,), int(ended), dtype=torch.int32, device=device),
        "seq_lens": torch.full((bs,), 128, dtype=torch.int32, device=device),
        "frontier": torch.full((bs,), 10, dtype=torch.int32, device=device),
        "candidate_ids": torch.arange(11, 18, dtype=torch.int32, device=device).repeat(
            bs, 1
        ),
        "draft_confidence": torch.tensor([0.75, 0.5, 0.25], device=device).repeat(
            bs, 7, 1
        ),
    }


def _read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_slot_transitions_and_backpressure(tmp_path, monkeypatch):
    events = [ManualCopyEvent() for _ in range(4)]
    stream = object()
    with VerifyObserver(
        tmp_path,
        max_bs=1,
        async_writer=False,
        event_factory=iter(events).__next__,
        stream=stream,
    ) as observer:
        free, copying, ready, writing = SlotState
        assert observer.slot_states == (free,) * 4
        inputs = _tensors()
        for step in range(4):
            inputs["frontier"].fill_(step + 10)
            assert observer.observe_device_round(_round(step), **inputs)
            assert observer.slot_states == (copying,) * (step + 1) + (free,) * (
                3 - step
            )
        assert all(event.stream is stream for event in events)
        assert observer.poll() == observer.write_ready_slots() == 0

        assert not observer.observe_device_round(_round(4), **inputs)
        assert observer.dropped_count == 1
        events[1].complete = True
        assert observer.poll() == 1
        assert observer.slot_states == (copying, ready, copying, copying)
        assert observer.write_ready_slots() == 0
        events[0].complete = True
        assert observer.poll() == 1
        assert observer.slot_states == (ready, ready, copying, copying)

        tolist = torch.Tensor.tolist
        seen_writing = []

        def check_writing(tensor):
            states = observer.slot_states
            assert states.count(writing) == 1
            if not seen_writing:
                assert states == (writing, ready, copying, copying)
                assert not observer.observe_device_round(_round(5), **inputs)
                assert observer.dropped_count == 2
            seen_writing.append(states)
            return tolist(tensor)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "tolist", check_writing)
            assert observer.write_ready_slots() == 2
        assert seen_writing
        assert observer.slot_states == (free, free, copying, copying)

        inputs["frontier"].fill_(16)
        assert observer.observe_device_round(_round(6), **inputs)
        inputs["frontier"].fill_(-99)
        observer.flush()
        assert observer.slot_states == (free,) * 4

    rows = _read_rows(observer.trace_path)
    assert [row["step_id"] for row in rows] == [0, 1, 2, 3, 6]
    assert [row["frontier"] for row in rows] == [10, 11, 12, 13, 16]
    assert [row["dropped_count"] for row in rows] == [1, 2, 2, 2, 2]
    assert [row["slot_generation"] for row in rows] == [0, 1, 2, 3, 6]
    observer.close()
    with pytest.raises(RuntimeError, match="closed"):
        observer.observe_device_round(_round(7), **inputs)


def test_async_writer_waits_for_copy_then_drains_on_close(tmp_path, monkeypatch):
    events = [ManualCopyEvent() for _ in range(4)]
    wrote = Event()
    tolist = torch.Tensor.tolist

    def signal_read(tensor):
        assert events[0].query()
        wrote.set()
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", signal_read)
    with VerifyObserver(
        tmp_path, max_bs=1, async_writer=True, event_factory=iter(events).__next__
    ) as observer:
        assert observer.observe_device_round(_round(), **_tensors())
        assert events[0].queried.wait(timeout=5)
        assert not wrote.is_set()
        events[0].complete = True
        assert wrote.wait(timeout=5)
        assert observer.observe_device_round(_round(1), **_tensors())
        # close must finish queued copies even when the worker did not see completion.
    assert [row["step_id"] for row in _read_rows(observer.trace_path)] == [0, 1]


def test_raw_and_committed_lengths_keep_censoring_distinction(tmp_path):
    with VerifyObserver(tmp_path, max_bs=1, async_writer=False) as observer:
        assert observer.observe_device_round(_round(0), **_tensors(raw=6))
        assert observer.observe_device_round(
            _round(1), **_tensors(raw=6, committed=2, ended=True)
        )
        assert observer.observe_device_round(
            _round(2), **_tensors(raw=3, committed=0, ended=True)
        )
        assert observer.observe_device_round(_round(3), **_tensors(raw=6, committed=2))
        observer.poll()
        with pytest.raises(ValueError, match="committed=2, ended=False"):
            observer.write_ready_slots()
    rows = _read_rows(observer.trace_path)
    assert [
        (row["raw_verify_accept_len"], row["committed_len"], row["ended"])
        for row in rows
    ] == [(6, 6, False), (6, 2, True), (3, 0, True)]


def test_backpressure_counts_dropped_records_and_rejects_raw_exceeding_qlen(tmp_path):
    events = [ManualCopyEvent() for _ in range(4)]
    with VerifyObserver(
        tmp_path,
        max_bs=4,
        async_writer=False,
        event_factory=iter(events).__next__,
    ) as observer:
        inputs = _tensors(4, raw=4)
        for step in range(4):
            assert observer.observe_device_round(
                _round(
                    step,
                    requests=tuple(f"req-{i}" for i in range(4)),
                    slots=(0, 1, 2, 3),
                    graph_bs=4,
                ),
                **inputs,
            )
        assert not observer.observe_device_round(
            _round(
                4,
                requests=tuple(f"req-{i}" for i in range(4)),
                slots=(0, 1, 2, 3),
                graph_bs=4,
            ),
            **inputs,
        )
        assert observer.dropped_batches == 1
        assert observer.dropped_count == 4
        for event in events:
            event.complete = True
        observer.flush()
        # raw > qlen must be rejected cleanly
        assert observer.observe_device_round(
            _round(5, requests=("req-0",), slots=(0,), graph_bs=4),
            **_tensors(1, raw=5),
            query_lengths=torch.tensor([3], dtype=torch.int32),
        )
        events[0].synchronize()
        observer.poll()
        with pytest.raises(ValueError, match="Invalid verify row"):
            observer.write_ready_slots()


def test_slot_generation_follows_identity_across_row_reordering_and_reuse(tmp_path):
    with VerifyObserver(tmp_path, max_bs=2, async_writer=False) as observer:
        for step, requests, slots in (
            (5, ("a", "b"), (2, 3)),
            (9, ("b", "a"), (3, 2)),
            (10, ("b", "c"), (3, 2)),
            (11, ("b", "c"), (3, 2)),
        ):
            assert observer.observe_device_round(
                _round(step, requests=requests, slots=slots, graph_bs=2), **_tensors(2)
            )
    assert [
        (r["request_id"], r["slot_id"], r["slot_generation"])
        for r in _read_rows(observer.trace_path)
    ] == [
        ("a", 2, 0),
        ("b", 3, 0),
        ("b", 3, 1),
        ("a", 2, 1),
        ("b", 3, 2),
        ("c", 2, 0),
        ("b", 3, 3),
        ("c", 2, 1),
    ]


def _expert_stats():
    return {
        "layer_id": 3,
        "active_expert_count": 2,
        "expert_ids_topk_or_hist": [4, 5],
        "zero_expert_count": 0,
        "real_expert_count": 2,
        "max_rows_per_expert": 3,
        "padded_rows_excluded": True,
    }


@pytest.fixture
def validate_trace():
    validator = Path(
        os.environ.get(
            "DCUT_VALIDATE_TRACE",
            Path.home() / "rl-lite-image/scripts/dcut/validate_trace.py",
        )
    )
    if not validator.is_file():
        pytest.skip(f"Track A validator unavailable at {validator}")
    return runpy.run_path(str(validator))["validate_trace"]


def test_track_a_ep8_jsonl_passes_validator(tmp_path, validate_trace):
    directory = tmp_path / "traces"
    for replica in range(2):
        for rank in range(8):
            with VerifyObserver(
                directory,
                max_bs=4,
                replica_id=replica,
                ep_group_id=replica,
                rank=rank,
                async_writer=False,
                emit_padded_rows=(rank % 2 == 0),
                expert_stats_path=(
                    tmp_path / "experts.jsonl" if (replica, rank) == (0, 0) else None
                ),
            ) as observer:
                actual_bs = 0 if rank == 7 else 2
                for step in (0, 1, 2):
                    stats = [_expert_stats()]
                    inputs = _tensors(
                        4, committed=2 if step == 2 else 6, ended=step == 2
                    )
                    inputs["valid_flag"] = torch.tensor([True, False, True, True])
                    inputs["draft_confidence"][1:].fill_(float("nan"))
                    if not actual_bs:
                        inputs = {}
                    assert observer.observe_device_round(
                        _round(
                            step,
                            requests=tuple(
                                f"r{replica}-{rank}-{i}" for i in range(actual_bs)
                            ),
                            slots=tuple(range(actual_bs)),
                            graph_bs=4,
                            proposal_step_id=max(0, step - 1),
                            feedback_available_step=step + 2,
                            forced_single=True,
                            replay_variant="native8",
                            routed_expert_stats=stats,
                        ),
                        **inputs,
                    )
                    stats[0]["expert_ids_topk_or_hist"].clear()

            rows = _read_rows(observer.trace_path)
            assert len(rows) == 3 * (1 if rank == 7 else (4 if rank % 2 == 0 else 2))
            for row in rows:
                assert set(row) == {
                    "replica_id",
                    "ep_group_id",
                    "rank",
                    "step_id",
                    "proposal_step_id",
                    "feedback_available_step",
                    "request_id",
                    "slot_id",
                    "slot_generation",
                    "actual_bs",
                    "graph_bs",
                    "query_capacity",
                    "seq_lens",
                    "frontier",
                    "proposal_kind",
                    "candidate_ids",
                    "q_max",
                    "q_selected",
                    "excluded_mass",
                    "raw_verify_accept_len",
                    "committed_len",
                    "qlen",
                    "valid_flag",
                    "dropped_count",
                    "ended",
                    "forced_single",
                    "padded",
                    "replay_variant",
                    "routed_expert_stats",
                }
                assert row["actual_bs"] == actual_bs
                assert row["query_capacity"] == 32
                assert row["replay_variant"] == "native8"
                assert len(row["candidate_ids"]) == 7
                assert row["routed_expert_stats"] == (
                    None if row["padded"] else [_expert_stats()]
                )
                if not row["valid_flag"]:
                    for field in ("q_max", "q_selected", "excluded_mass"):
                        assert row[field] == [0.0] * 7
                        assert all(type(value) is float for value in row[field])
    report = validate_trace(directory, require_expert_stats=True)
    assert report["status"] == "PASS", report["errors"]
    assert report["ep_consensus_steps"] == report["ep_steps_total"] == 6
    assert report["valid_active_records"] == 42
    assert report["ended_records"] == 28
    sidecar = _read_rows(tmp_path / "experts.jsonl")
    assert len(sidecar) == 6
    assert {(row["step_id"], row["slot_id"]) for row in sidecar} == {
        (step, slot) for step in range(3) for slot in range(2)
    }
    assert all(row["routed_expert_stats"] == [_expert_stats()] for row in sidecar)


def test_linkage_metadata_is_sparse_and_replay_covers_every_row(tmp_path):
    digest = hashlib.sha256(b"[8,9]").hexdigest()
    path = "/models/mora"
    with VerifyObserver(
        tmp_path, max_bs=3, emit_padded_rows=True, async_writer=False
    ) as observer:
        assert observer.observe_device_round(
            _round(
                requests=("seeded", "unseeded"),
                slots=(1, 0),
                graph_bs=3,
                graph_replay=True,
                checkpoint_path=path,
                temperature=(0.6, None),
                seed=(0, None),
                prompt_sha256=digest,
            ),
            **_tensors(2),
        )
        assert observer.observe_device_round(
            _round(1, requests=(), slots=(), graph_bs=3, graph_replay=True)
        )
        assert observer(
            SimpleNamespace(
                **_tensors(),
                request_id=("eager",),
                slot_id=(4,),
                step_id=2,
                graph_replay=False,
                temperature=0.0,
                seed=0,
            )
        )
    seeded, unseeded, padded, idle, eager = _read_rows(observer.trace_path)

    assert all(row["graph_replay"] is True for row in (seeded, unseeded, padded, idle))
    assert all(row["checkpoint_path"] == path for row in (seeded, unseeded, padded))
    assert (seeded["request_id"], seeded["temperature"], seeded["seed"]) == (
        "seeded",
        0.6,
        0,
    )
    assert seeded["prompt_sha256"] == unseeded["prompt_sha256"] == digest
    assert "temperature" not in unseeded and "seed" not in unseeded
    for row in (padded, idle):
        assert row["padded"] is True
        assert {"temperature", "seed", "prompt_sha256"}.isdisjoint(row)
    assert "checkpoint_path" not in idle
    assert eager["graph_replay"] is False
    assert (eager["request_id"], eager["temperature"], eager["seed"]) == (
        "eager",
        0.0,
        0,
    )


@pytest.mark.parametrize("confidence", [[0.3, 0.4, 0.7], [0.5, 0.4, float("inf")]])
def test_invalid_valid_flag_confidence_cannot_reach_jsonl(tmp_path, confidence):
    inputs = _tensors()
    inputs["draft_confidence"][:] = torch.tensor(confidence)
    with VerifyObserver(tmp_path, max_bs=1, async_writer=False) as observer:
        assert observer.observe_device_round(_round(), **inputs)
        observer.poll()
        with pytest.raises(ValueError, match="Invalid draft confidence"):
            observer.write_ready_slots()
    assert _read_rows(observer.trace_path) == []


def test_expert_stats_must_exclude_padding(tmp_path):
    with VerifyObserver(tmp_path, max_bs=1, async_writer=False) as observer:
        stats = dict(_expert_stats(), padded_rows_excluded=False)
        with pytest.raises(ValueError, match="exclude padding"):
            observer.observe_device_round(
                _round(routed_expert_stats=stats), **_tensors()
            )
    assert _read_rows(observer.trace_path) == []


def _forbid_host_reads(patch):
    def fail(*args, **kwargs):
        pytest.fail("Tensor host read or device synchronization during enqueue")

    for method in (
        "item",
        "tolist",
        "numpy",
        "cpu",
        "to",
        "__int__",
        "__float__",
        "__bool__",
    ):
        patch.setattr(torch.Tensor, method, fail)
    if _HAS_NPU:
        patch.setattr(torch.npu, "synchronize", fail)
        patch.setattr(torch.npu.Stream, "synchronize", fail)
        patch.setattr(torch.npu.Event, "synchronize", fail)


def test_device_enqueue_has_no_host_reads_even_for_csr(tmp_path, monkeypatch):
    inputs = _tensors()
    starts = torch.tensor([0, 6])
    with VerifyObserver(tmp_path, max_bs=1, async_writer=False) as observer:
        with monkeypatch.context() as patch:
            _forbid_host_reads(patch)
            assert observer.observe_device_round(
                _round(), query_start_loc=starts, **inputs
            )
    (row,) = _read_rows(observer.trace_path)
    assert row["qlen"] == 6
    assert row["candidate_ids"] == list(range(11, 18))
    assert row["q_max"] == [0.75] * 7
    assert row["q_selected"] == [0.5] * 7
    assert row["excluded_mass"] == [0.25] * 7


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "npu", marks=pytest.mark.skipif(not _HAS_NPU, reason="requires NPU")
        ),
    ],
)
def test_direct_observation_async_ring(tmp_path, monkeypatch, validate_trace, device):
    events = [
        ManualCopyEvent(torch.npu.Event() if device == "npu" else None)
        for _ in range(4)
    ]
    observation = SimpleNamespace(
        **_tensors(3, device=device),
        slot_id=torch.tensor([4, 9, -1], dtype=torch.int64, device=device),
        slot_generation=torch.zeros(3, dtype=torch.int64, device=device),
        forced_single=torch.tensor([False, True, True], device=device),
        query_lengths=torch.tensor([6, 8, 0], dtype=torch.int32, device=device),
        valid_flag=torch.tensor([True, False, True], device=device),
        actual_bs=2,
        graph_bs=3,
        query_capacity=16,
        request_id=None,
        proposal_kind="point",
        replay_variant="packed",
        proposal_step_id=0,
        feedback_available_step=2,
        routed_expert_stats=_expert_stats(),
    )
    request_ids = torch.tensor([200, 201, -1], dtype=torch.int64, device=device)

    with VerifyObserver(
        tmp_path, max_bs=3, device=device, event_factory=iter(events).__next__
    ) as observer:
        with monkeypatch.context() as patch:
            _forbid_host_reads(patch)

            def fail_wait():
                pytest.fail("Waiting on a copy event during enqueue")

            for event in events:
                patch.setattr(event, "synchronize", fail_wait)
            for step in range(4):
                if step == 2:
                    observation.request_id = request_ids
                observation.slot_generation.fill_(step + 30)
                observation.frontier.fill_(step + 10)
                observation.slot_id[0].fill_(4 + step)
                observation.forced_single[0].fill_(step % 2 == 1)
                assert observer(observation)
            assert observer.slot_states == (SlotState.COPY_IN_FLIGHT,) * 4
            observation.slot_generation.fill_(-1)
            observation.frontier.fill_(-1)
            observation.slot_id.fill_(-1)
            observation.forced_single.fill_(False)
            request_ids.fill_(-1)
        for event in events:
            event.complete = True

    rows = _read_rows(observer.trace_path)
    assert [row["step_id"] for row in rows] == [0, 0, 1, 1, 2, 2, 3, 3]
    for step, (first, second) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        assert (first["slot_id"], second["slot_id"]) == (4 + step, 9)
        expected_requests = (f"slot-{4 + step}", "slot-9") if step < 2 else (200, 201)
        assert (first["request_id"], second["request_id"]) == expected_requests
        assert first["slot_generation"] == second["slot_generation"] == step + 30
        assert first["frontier"] == second["frontier"] == step + 10
        assert first["forced_single"] is (step % 2 == 1)
        assert second["forced_single"] is True
        assert (first["qlen"], second["qlen"]) == (6, 8)
        assert (first["valid_flag"], second["valid_flag"]) == (True, False)
        assert first["candidate_ids"] == list(range(11, 18))
        assert all(
            (
                row["actual_bs"],
                row["graph_bs"],
                row["query_capacity"],
                row["proposal_step_id"],
                row["feedback_available_step"],
                row["proposal_kind"],
                row["replay_variant"],
            )
            == (2, 3, 16, 0, 2, "point", "packed")
            for row in (first, second)
        )
    report = validate_trace(tmp_path, replicas=1, ep_size=1, require_expert_stats=True)
    assert report["status"] == "PASS", report["errors"]


def test_direct_observation_tracks_missing_generations_and_accepts_overrides(
    tmp_path, monkeypatch
):
    inputs = _tensors(3)
    observation = SimpleNamespace(
        **inputs,
        slot_id=torch.tensor([4, 9, -1]),
        request_id=("a", "b", "padding"),
        forced_single=torch.tensor(True),
        query_start_loc=torch.tensor([0, 6, 14, 14]),
        actual_bs=2,
        step_id=5,
    )
    with VerifyObserver(tmp_path, max_bs=3, async_writer=False) as observer:
        with monkeypatch.context() as patch:
            _forbid_host_reads(patch)
            assert observer(observation)
            assert observer.observe_device_round(
                _round(6, requests=("b", "a", "padding"), graph_bs=3),
                actual_bs=2,
                slot_ids=[9, 4, -1],
                slot_generations=[11, 18, -1],
                forced_single=[False, True, False],
                **inputs,
            )
            observation.step_id = None
            observation.slot_id = [4, 9, -1]
            observation.request_id = ("a", "c", "padding")
            observation.forced_single = False
            assert observer(observation)

    rows = _read_rows(observer.trace_path)
    assert [row["qlen"] for row in rows] == [6, 8, 8, 8, 6, 8]
    assert [
        (
            row["step_id"],
            row["request_id"],
            row["slot_id"],
            row["slot_generation"],
            row["forced_single"],
        )
        for row in rows
    ] == [
        (5, "a", 4, 0, True),
        (5, "b", 9, 0, True),
        (6, "b", 9, 11, False),
        (6, "a", 4, 18, True),
        (7, "a", 4, 19, False),
        (7, "c", 9, 0, False),
    ]


def test_observation_without_seq_lens_requires_prepare_round(tmp_path):
    observation = SimpleNamespace(
        raw_verify_accept_len=torch.tensor([5]),
        committed_len=torch.tensor([5]),
        request_ends=torch.tensor([False]),
        query_lengths=torch.tensor([8]),
        draft_confidence=None,
    )
    with VerifyObserver(tmp_path, max_bs=1) as observer:
        with pytest.raises(
            RuntimeError,
            match="Call prepare_round or provide seq_lens on VerifyObservation",
        ):
            observer(observation)
        observer.prepare_round(_round(), seq_lens=torch.tensor([128]))
        assert observer(observation)
    (row,) = _read_rows(observer.trace_path)
    assert (row["request_id"], row["seq_lens"], row["committed_len"]) == (
        "request",
        128,
        5,
    )


def test_dump_directory_activates_observer(tmp_path, monkeypatch):
    monkeypatch.delenv("TOKENSPEED_VERIFY_DUMP_DIR", raising=False)
    assert not is_dump_enabled()
    assert VerifyObserver.from_env(max_bs=1, async_writer=False) is None
    monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", "")
    assert not is_dump_enabled()
    monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    assert is_dump_enabled()
    with VerifyObserver.from_env(max_bs=1, async_writer=False) as observer:
        assert observer.observe_device_round(_round(), **_tensors())
    assert observer.trace_path.parent == tmp_path
    assert len(_read_rows(observer.trace_path)) == 1


def test_from_env_defaults_to_async_writer(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    copied = Event()
    tolist = torch.Tensor.tolist

    def signal_read(tensor):
        copied.set()
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", signal_read)
    with VerifyObserver.from_env(max_bs=2) as observer:
        assert observer.observe_device_round(_round(), **_tensors())
        assert copied.wait(timeout=5)
    assert len(_read_rows(observer.trace_path)) == 1


def test_from_env_rank_distinct_paths_and_idle_observation(
    tmp_path, monkeypatch, validate_trace
):
    monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    obs_r0 = VerifyObserver.from_env(
        max_bs=4,
        device="cpu",
        spec_num_tokens=8,
        replica_id=0,
        ep_group_id=0,
        rank=0,
        async_writer=False,
    )
    obs_r1 = VerifyObserver.from_env(
        max_bs=4,
        device="cpu",
        spec_num_tokens=8,
        replica_id=0,
        ep_group_id=0,
        rank=1,
        async_writer=False,
    )
    assert obs_r0 is not None and obs_r1 is not None
    assert obs_r0.trace_path != obs_r1.trace_path
    assert "verify-r0-0-" in obs_r0.trace_path.name
    assert "verify-r0-1-" in obs_r1.trace_path.name

    with obs_r0, obs_r1:
        active_obs = SimpleNamespace(
            **_tensors(2),
            slot_id=torch.tensor([0, 1], dtype=torch.int64),
            slot_generation=torch.tensor([0, 0], dtype=torch.int64),
            request_id=(11, 12),
            query_lengths=torch.tensor([8, 8], dtype=torch.int32),
            actual_bs=2,
            graph_bs=4,
            query_capacity=32,
            padded=True,
            replay_variant="native",
            proposal_kind="point",
            step_id=3,
        )
        empty_i32 = torch.empty(0, dtype=torch.int32)
        idle_obs = SimpleNamespace(
            raw_verify_accept_len=empty_i32,
            committed_len=empty_i32,
            request_ends=empty_i32,
            query_lengths=empty_i32,
            draft_confidence=None,
            seq_lens=empty_i32,
            frontier=empty_i32,
            candidate_ids=empty_i32.view(0, 7),
            request_id=(),
            slot_id=torch.empty(0, dtype=torch.int64),
            slot_generation=torch.empty(0, dtype=torch.int64),
            forced_single=None,
            actual_bs=0,
            graph_bs=4,
            query_capacity=32,
            padded=True,
            replay_variant="native",
            proposal_kind="point",
            step_id=3,
        )
        assert obs_r0(active_obs)
        assert obs_r1(idle_obs)

    r0_rows = _read_rows(obs_r0.trace_path)
    r1_rows = _read_rows(obs_r1.trace_path)
    assert len(r0_rows) == 2
    assert len(r1_rows) == 1
    assert r1_rows[0]["padded"] is True
    assert r1_rows[0]["actual_bs"] == 0
    assert r1_rows[0]["graph_bs"] == 4
    assert r1_rows[0]["query_capacity"] == 32
    assert r1_rows[0]["step_id"] == 3
    report = validate_trace(tmp_path, replicas=1, ep_size=2)
    assert report["status"] == "PASS", report["errors"]
    assert report["ep_steps_total"] == 1
    assert report["ep_consensus_steps"] == 1


@pytest.mark.skipif(
    not (_HAS_NPU or torch.cuda.is_available()),
    reason="DFlash runtime imports require an accelerator",
)
@pytest.mark.parametrize("forced_native", [False, True])
def test_env_enabled_callback_observes_dflash_fixed_width(
    tmp_path, monkeypatch, forced_native
):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter, VerifyObservation
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.utils.env import envs

    monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    device = "npu" if _HAS_NPU else "cpu"
    observer = VerifyObserver.from_env(max_bs=1, device=device, async_writer=False)
    buffers = InputBuffers(1, 8, device=device, state_write_padding_pool_index=1)
    states = RuntimeStates(1, 16, 16, 8, device=device)
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, 8, input_buffers=buffers, runtime_states=states)
    drafter.device = torch.device(device)
    drafter._adaptive_enabled = forced_native
    drafter._native_bs1 = forced_native
    drafter._adaptive_query_extent = 8 if forced_native else None
    drafter._adaptive_verify = object() if forced_native else None
    drafter._verify_dump_dir = envs.TOKENSPEED_VERIFY_DUMP_DIR.get()
    drafter._observed_confidence = None
    drafter._next_draft_confidence = None
    drafter._pending_confidence_out = None
    drafter._confidence_recorder = None
    drafter._adaptive_layout = None
    drafter._verify_inputs = None
    drafter._verify_request_ids = ()
    drafter._verify_slot_owners = {}
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 1, 8),
        input_num_tokens=8,
        forward_mode=ForwardMode.DECODE,
    )

    with observer:
        drafter.register_verify_observer(observer)
        drafter.initialize_verify_capture()
        drafter._raw_verify_accept_len.fill_(6)
        if _HAS_NPU:
            drafter._observed_confidence.fill_(0.5)
        observer.prepare_round(
            _round(replay_variant="native8"), seq_lens=torch.tensor([128])
        )
        drafter.observe_round_outcomes(
            ctx,
            output_lengths=torch.tensor([2], device=device),
            request_ends=torch.tensor([True], device=device),
        )
        observer.prepare_round(_round(1), seq_lens=torch.tensor([133]))
        assert observer(
            VerifyObservation(
                raw_verify_accept_len=torch.tensor([5]),
                committed_len=torch.tensor([5]),
                request_ends=torch.tensor([False]),
                query_lengths=torch.tensor([8]),
                draft_confidence=None,
            )
        )
    first, second = _read_rows(observer.trace_path)
    assert (first["raw_verify_accept_len"], first["committed_len"], first["qlen"]) == (
        6,
        2,
        8,
    )
    assert first["replay_variant"] == "native8"
    assert first["valid_flag"] is _HAS_NPU
    assert first["q_max"] == ([0.5] if _HAS_NPU else [0.0]) * 7
    assert second["raw_verify_accept_len"] == second["committed_len"] == 5
    assert second["slot_generation"] == 1


@pytest.mark.skipif(not _HAS_NPU, reason="requires NPU")
def test_npu_event_fences_pinned_host_copy(tmp_path, monkeypatch):
    device = torch.device("npu")
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        inputs = _tensors(device=device)
        starts = torch.tensor([0, 6], device=device)
    with VerifyObserver(
        tmp_path, max_bs=1, device=device, stream=stream, async_writer=False
    ) as observer:
        with monkeypatch.context() as patch:
            _forbid_host_reads(patch)
            assert observer.observe_device_round(
                _round(), query_start_loc=starts, **inputs
            )
        assert observer.slot_states[0] is SlotState.COPY_IN_FLIGHT
        with torch.npu.stream(stream):
            inputs["frontier"].fill_(-99)
        observer.flush()
    (row,) = _read_rows(observer.trace_path)
    assert row["frontier"] == 10
    assert row["qlen"] == 6
    assert row["q_max"] == [0.75] * 7


@pytest.mark.skipif(
    not (_HAS_NPU or torch.cuda.is_available()),
    reason="DFlash runtime imports require an accelerator",
)
@pytest.mark.parametrize("forced_native", [False, True])
def test_dflash_direct_observation_end_to_end_passes_validator(
    tmp_path, monkeypatch, validate_trace, forced_native
):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.utils.env import envs

    monkeypatch.setenv("TOKENSPEED_VERIFY_DUMP_DIR", str(tmp_path))
    device = "npu" if _HAS_NPU else "cuda"
    observer = VerifyObserver.from_env(max_bs=2, device=device, async_writer=False)
    buffers = InputBuffers(2, 16, device=device, state_write_padding_pool_index=2)
    buffers.req_pool_indices_buf[:2].copy_(torch.tensor([1, 0], device=device))
    buffers.input_ids_buf[:16].copy_(
        torch.arange(100, 116, dtype=torch.int32, device=device)
    )
    buffers.seq_lens_buf[:2].copy_(
        torch.tensor([64, 128], dtype=torch.int32, device=device)
    )
    buffers.force_single_token_verify_buf[:2].copy_(
        torch.tensor([False, True], device=device)
    )
    states = RuntimeStates(2, 16, 16, 8, device=device)
    states.valid_cache_lengths[:2].copy_(torch.tensor([120, 56], device=device))
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, 8, input_buffers=buffers, runtime_states=states)
    drafter.device = torch.device(device)
    drafter._adaptive_enabled = forced_native
    drafter._native_bs1 = forced_native
    drafter._adaptive_query_extent = None
    drafter._adaptive_state = None
    drafter._adaptive_verify = (
        SimpleNamespace(
            prepare_requests=lambda *a, **k: None,
            feedback=SimpleNamespace(active=(1, 0)),
        )
        if forced_native
        else None
    )
    drafter._adaptive_npu = (
        SimpleNamespace(
            provider=SimpleNamespace(
                prepare_step=lambda *a, **k: None,
                finish_round=lambda *a, **k: None,
            )
        )
        if forced_native
        else None
    )
    drafter._adaptive_sampler = SimpleNamespace(speculative_sampling_pools=lambda: None)
    drafter._adaptive_layout = None
    drafter._verify_dump_dir = envs.TOKENSPEED_VERIFY_DUMP_DIR.get()
    drafter._observed_confidence = None
    drafter._next_draft_confidence = None
    drafter._pending_confidence_out = None
    drafter._confidence_recorder = None
    drafter._verify_inputs = None
    drafter._verify_request_ids = ()
    drafter._verify_slot_owners = {}
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 2, 8),
        input_num_tokens=16,
        forward_mode=ForwardMode.DECODE,
    )

    with observer:
        drafter.register_verify_observer(observer)
        drafter.initialize_verify_capture()
        if _HAS_NPU:
            states.draft_confidence[0].fill_(0.6)
            states.draft_confidence[1].fill_(0.4)
        drafter.prepare_request_state([501, 502], [1, 0], 0)
        raw_t = torch.tensor([7, 4], dtype=torch.int32, device=device)
        committed_t = torch.tensor([3, 4], dtype=torch.int32, device=device)
        ends_t = torch.tensor([True, False], dtype=torch.bool, device=device)
        with monkeypatch.context() as patch:
            _forbid_host_reads(patch)
            with drafter.target_forward_context(ctx):
                drafter.capture_raw_verify_accept_len(ctx, raw_t)
            drafter.observe_round_outcomes(
                ctx,
                output_lengths=committed_t,
                request_ends=ends_t,
                graph_bs=2,
                replay_variant="native",
            )
    rows = _read_rows(observer.trace_path)
    assert len(rows) == 2
    assert [(r["request_id"], r["slot_id"], r["slot_generation"]) for r in rows] == [
        (501, 1, 0),
        (502, 0, 0),
    ]
    assert [
        (r["raw_verify_accept_len"], r["committed_len"], r["ended"]) for r in rows
    ] == [
        (7, 3, True),
        (4, 4, False),
    ]
    assert [r["candidate_ids"] for r in rows] == [
        list(range(101, 108)),
        list(range(109, 116)),
    ]
    assert [r["seq_lens"] for r in rows] == [64, 128]
    assert [r["frontier"] for r in rows] == [56, 120]
    assert [r["forced_single"] for r in rows] == [False, True]
    assert all(r["replay_variant"] == "native" for r in rows)
    report = validate_trace(tmp_path, replicas=1, ep_size=1)
    assert report["status"] == "PASS", report["errors"]


def test_dflash_verify_links_chunked_prompts_and_replay(tmp_path, monkeypatch):
    if not (_HAS_NPU or torch.cuda.is_available()):
        from tokenspeed_kernel._triton import triton

        if getattr(triton.runtime.driver, "_active", None) is None:
            monkeypatch.setattr(
                triton.runtime.driver,
                "_active",
                SimpleNamespace(
                    get_current_target=lambda: SimpleNamespace(backend="cuda")
                ),
            )

    from tokenspeed.runtime.execution.adaptive_verify_layout import AdaptiveVerifyLayout
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    path = "/models/mora"
    monkeypatch.setitem(global_server_args_dict, "model_path", path)
    device = "npu" if _HAS_NPU else ("cuda" if torch.cuda.is_available() else "cpu")
    buffers = InputBuffers(3, 24, device=device, state_write_padding_pool_index=3)
    states = RuntimeStates(3, 16, 16, 8, device=device)
    states.init_draft_confidence(8)
    states.draft_confidence.fill_(0.5)
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, 8, input_buffers=buffers, runtime_states=states)
    drafter.device = torch.device(device)
    drafter._verify_dump_dir = None
    drafter._verify_slot_owners = {}

    def prepare(
        admissions, slots, requests, lengths, *, ids=(), prefixes=(), prompts=()
    ):
        drafter.prepare_request_state(admissions, slots, len(prefixes))
        drafter.prepare_verify_request_metadata(
            admission_ids=admissions,
            request_pool_indices=slots,
            request_ids=requests,
            input_ids=ids,
            input_lengths=lengths,
            extend_prefix_lens=prefixes,
            prefill_lengths=prompts,
        )

    with VerifyObserver(
        tmp_path, max_bs=3, device=device, emit_padded_rows=True, async_writer=False
    ) as observer:
        drafter.register_verify_observer(observer)
        drafter.initialize_verify_capture()
        prepare(
            (501, 502),
            (1, 0),
            ("cmpl-case", "cmpl-cached"),
            (2, 1),
            ids=(8, 9, 99),
            prefixes=(0, 2),
            prompts=(4, 3),
        )
        prepare(
            (501,),
            (1,),
            ("cmpl-case",),
            (3,),
            ids=(9, 10, 11),
            prefixes=(1,),
            prompts=(4,),
        )

        prepare((502, 501), (0, 1), ("cmpl-cached", "cmpl-case"), (8, 8))
        drafter.prepare_round_sampling(
            [SamplingParams(temperature=0.8), SamplingParams(temperature=0.6, seed=17)]
        )
        buffers.req_pool_indices_buf[:2].copy_(torch.tensor([0, 1], device=device))
        buffers.seq_lens_buf[:2].fill_(64)
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=2,
            num_extends=0,
            output_layout=ForwardOutputLayout(0, 0, 2, 8),
            input_num_tokens=16,
            forward_mode=ForwardMode.DECODE,
        )
        accepted = torch.tensor([2, 3], dtype=torch.int32, device=device)
        ends = torch.zeros(2, dtype=torch.bool, device=device)
        with drafter.target_forward_context(ctx):
            drafter.capture_raw_verify_accept_len(ctx, accepted)
        layout = AdaptiveVerifyLayout(
            6,
            8,
            torch.tensor([0, 2, 5, 5], device=device),
            torch.tensor([0, 1, 8, 9, 10, 0], device=device),
        )
        drafter.observe_round_outcomes(
            replace(ctx, adaptive_verify_layout=layout),
            output_lengths=accepted,
            request_ends=ends,
            graph_bs=3,
            replay_variant="packed:query6",
        )
        drafter.observe_round_outcomes(
            replace(ctx, bs=0, adaptive_verify_layout=layout),
            output_lengths=accepted[:0],
            request_ends=ends[:0],
            graph_bs=3,
            replay_variant="packed:query6",
        )

        # Reusing slot 1 must not attach the previous admission's digest.
        monkeypatch.delitem(global_server_args_dict, "model_path")
        monkeypatch.setitem(global_server_args_dict, "model", path)
        prepare((503,), (1,), ("cmpl-reused",), (8,))
        drafter.prepare_round_sampling([SamplingParams(temperature=0.7)])
        buffers.req_pool_indices_buf[0] = 1
        ctx = replace(
            ctx, bs=1, input_num_tokens=8, output_layout=ForwardOutputLayout(0, 0, 1, 8)
        )
        with drafter.target_forward_context(ctx):
            drafter.capture_raw_verify_accept_len(ctx, accepted[:1])
        drafter.observe_round_outcomes(
            ctx, output_lengths=accepted[:1], request_ends=ends[:1]
        )

    cached, seeded, padded, idle, reused = _read_rows(observer.trace_path)
    assert all(row["graph_replay"] is True for row in (cached, seeded, padded, idle))
    assert all(
        row["checkpoint_path"] == path for row in (cached, seeded, padded, idle, reused)
    )
    assert (seeded["request_id"], seeded["seed"], seeded["temperature"]) == (
        "case",
        17,
        0.6,
    )
    assert seeded["prompt_sha256"] == hashlib.sha256(b"[8,9,10,11]").hexdigest()
    assert (
        seeded["valid_flag"] and seeded["qlen"] == seeded["raw_verify_accept_len"] == 3
    )
    assert cached["request_id"] == "cached" and cached["temperature"] == 0.8
    assert "seed" not in cached and "prompt_sha256" not in cached
    for row in (padded, idle):
        assert row["padded"] is True
        assert {"temperature", "seed", "prompt_sha256"}.isdisjoint(row)
    assert reused["request_id"] == "reused" and reused["slot_generation"] == 1
    assert reused["graph_replay"] is False and "prompt_sha256" not in reused


def test_dflash_new_initialize_verify_capture_has_npu_confidence_defaults(
    tmp_path, monkeypatch
):
    if not (_HAS_NPU or torch.cuda.is_available()):
        from tokenspeed_kernel._triton import triton

        if getattr(triton.runtime.driver, "_active", None) is None:
            monkeypatch.setattr(
                triton.runtime.driver,
                "_active",
                SimpleNamespace(
                    get_current_target=lambda: SimpleNamespace(backend="cuda")
                ),
            )

    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    class CpuBackedNpu(str):
        type = "npu"

    monkeypatch.delenv("TOKENSPEED_VERIFY_DUMP_DIR", raising=False)
    buffers = InputBuffers(2, 16, device="cpu", state_write_padding_pool_index=2)
    states = RuntimeStates(2, 16, 16, 8, device="cpu")
    drafter = DFlash.__new__(DFlash)
    BaseDrafter.__init__(drafter, 8, input_buffers=buffers, runtime_states=states)
    drafter.device = CpuBackedNpu("cpu")
    with VerifyObserver(tmp_path, max_bs=2, device="cpu", async_writer=False) as obs:
        drafter.register_verify_observer(obs)
        drafter.initialize_verify_capture()
        assert states.draft_confidence is not None
        assert drafter._observed_confidence is not None
        assert drafter._next_draft_confidence is None
        assert drafter._confidence_recorder is None


def test_dflash_new_prepare_request_state_owns_verify_slot_owners(
    tmp_path, monkeypatch
):
    if not (_HAS_NPU or torch.cuda.is_available()):
        from tokenspeed_kernel._triton import triton

        if getattr(triton.runtime.driver, "_active", None) is None:
            monkeypatch.setattr(
                triton.runtime.driver,
                "_active",
                SimpleNamespace(
                    get_current_target=lambda: SimpleNamespace(backend="cuda")
                ),
            )

    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    def new_drafter():
        buffers = InputBuffers(1, 8, device="cpu", state_write_padding_pool_index=1)
        states = RuntimeStates(1, 16, 16, 8, device="cpu")
        drafter = DFlash.__new__(DFlash)
        BaseDrafter.__init__(drafter, 8, input_buffers=buffers, runtime_states=states)
        drafter.device = torch.device("cpu")
        return drafter

    first = new_drafter()
    second = new_drafter()
    with VerifyObserver(tmp_path, max_bs=1, device="cpu", async_writer=False) as obs:
        for drafter in (first, second):
            drafter.register_verify_observer(obs)
            drafter.initialize_verify_capture()

        first.prepare_request_state([101], [0], 0)
        second.prepare_request_state([202], [0], 0)

    assert first._verify_slot_owners == {0: (101, 0)}
    assert second._verify_slot_owners == {0: (202, 0)}
    assert first._verify_slot_owners is not second._verify_slot_owners
