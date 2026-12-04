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

"""Verify the D-node cache admission and landing interface on CPU."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from tokenspeed_engine import scheduler as ts

from tokenspeed.runtime.execution.device import DeviceHandle
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.remote_cache import (
    RemoteCacheAdmission,
)


def test_remote_admission_owns_absolute_frontier_and_destination_rows():
    # A local prefix shortens the input suffix; landing expects the whole
    # prompt. Trailing Decode rows are outside the admission.
    batch = SimpleNamespace(
        request_ids=["remote", "decode"],
        prefill_lengths=[17, 99],
        input_lengths=[3, 1],
        block_tables={"state": [[0, 7], [0, 8]], "history": [[1, 2, -1], [3, 4, 5]]},
    )
    copied = RemoteCacheAdmission.from_prefill(batch, [4])
    batch.block_tables["state"][0][1] = 91
    batch.prefill_lengths[0] = 3
    batch.request_ids[0] = "reused"
    assert list(copied) == [4]
    assert copied[4].request_id == "remote"
    assert copied[4].position == 17
    assert copied[4].block_tables == {"state": (0, 7), "history": (1, 2, -1)}
    with pytest.raises(TypeError):
        copied[4].block_tables["state"] = (0, 91)
    with pytest.raises(ValueError, match="Invalid"):
        RemoteCacheAdmission.from_prefill(batch, [4, 4])


def test_remote_prefill_reaches_hybrid_state_owner_before_landing():
    config = ts.SchedulerConfig()
    config.role = ts.SchedulerConfig.Role.D
    config.decode_input_tokens = 1
    config.max_batch_size = config.max_resident_requests = 8
    config.prefix_granularity = 2
    config.num_device_pages = 33
    config.num_host_pages = 0
    config.num_snapshot_pages = 1
    config.max_scheduled_tokens = 64
    config.enable_l3_storage = False
    config.disable_l2_cache = True
    config.disable_prefix_cache = False
    history = ts.CacheGroupConfig(
        group_id="history",
        block_granularity=2,
        total_pages=33,
        attn_kind=ts.AttnKind.Full,
    )
    history.transfer_policy = ts.CacheTransferPolicy.FullSuffix
    state = ts.CacheGroupConfig(
        group_id="state",
        block_granularity=0,
        total_pages=33,
        attn_kind=ts.AttnKind.State,
    )
    state.transfer_policy = ts.CacheTransferPolicy.LatestSnapshot
    config.cache_groups = [history, state]
    scheduler = ts.Scheduler(config)
    spec = ts.RequestSpec()
    spec.request_id = "r"
    spec.tokens = [2, 3, 5, 7, 11]
    spec.max_new_tokens = 2
    scheduler.submit_requests([spec])
    scheduler.advance(ts.ExecutionEvent().add_event(ts.PD.BootstrappedEvent("r")))
    batch = scheduler.next_execution_plan().remote_prefill
    assert batch is not None and batch.num_extends() == 1
    slot = batch.request_pool_indices[0]
    old_slots = set()
    pending = {}
    landed = {}

    class SlotOnly(AttentionBackend):
        def prepare_remote_cache_slots(self, slots):
            old_slots.update(slots)

        def mark_remote_cache_ready(self, index):
            old_slots.remove(index)

    class InspectLanding(AttentionBackend):
        needs_remote_cache_admissions = True

        def prepare_remote_cache_admissions(self, admissions):
            record = admissions[slot]
            assert record.request_id == "r" and record.position == len(spec.tokens)
            assert record.block_tables == {
                key: tuple(rows[0]) for key, rows in batch.block_tables.items()
            }
            source, destination = record.block_tables["state"]
            assert source == 0 and destination > 0
            pending[slot] = record

        def mark_remote_cache_ready(self, index):
            landed[index] = pending.pop(index)

    backend = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
    backend.full_attn_backend = SlotOnly.__new__(SlotOnly)
    backend.linear_attn_backend = InspectLanding.__new__(InspectLanding)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.attn_backend = backend
    executor.execution_stream = SimpleNamespace(wait_stream=lambda _: None)
    executor.default_stream = object()
    executor.device_module = SimpleNamespace(stream=lambda _: nullcontext())
    executor.complete_pending_drafting = lambda: None
    executor.reset_remote_prefill_cache_lengths = lambda _: None
    handle = DeviceHandle.__new__(DeviceHandle)
    handle._executor = executor
    handle._prepare_remote_prefill_slots(batch)
    assert old_slots == {slot}
    assert pending[slot].position == 5
    assert not landed
    handle.run_remote_prefill_landing(None, slot)
    assert not old_slots and not pending
    assert landed[slot].request_id == "r"
    scheduler.advance(
        ts.ExecutionEvent().add_event(ts.PD.RemotePrefillDoneEvent("r", 13))
    )
    assert scheduler.next_execution_plan().forward[0].request_ids == ["r"]
