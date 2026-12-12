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

import json

import pytest

from tokenspeed.runtime.utils import torch_memory_saver_adapter as adapter


class GpuPool:
    def __init__(self, identity, segments):
        self.id = identity
        self.segments = segments

    def snapshot(self):
        return self.segments


class GpuSaverImpl:
    def __init__(self, pools):
        self._mem_pools = pools


class GpuSaver:
    def __init__(self, pools):
        self._impl = None if pools is None else GpuSaverImpl(pools)


class SingleGpuSaverImpl:
    # The ROCm-pinned saver shares this allocator across tags and policies.
    def __init__(self, pool):
        self._primary_mem_pool = pool


class SingleGpuSaver:
    def __init__(self, pool):
        self._impl = None if pool is None else SingleGpuSaverImpl(pool)
        self.paused = False

    def pause(self, tag):
        self.paused = True

    def resume(self, tag):
        self.paused = False


def test_observation_distinguishes_capacity_live_bytes_and_backup_policy():
    pools = {
        ("weights", False, False, "", 0): GpuPool(
            (1, 1), [{"total_size": 100, "allocated_size": 60, "active_size": 80}]
        ),
        ("weights", True, False, "mmap", 0): GpuPool(
            (1, 2), [{"total_size": 50, "allocated_size": 40, "active_size": 40}]
        ),
    }
    observed = adapter.memory_pool_observation(
        {"primary": GpuSaver(pools), "persistent_buffers": GpuSaver(None)}
    )
    assert observed[0]["initialized"]
    assert [
        (p["cpu_backup"], p["segment_bytes"], p["allocated_bytes"], p["active_bytes"])
        for p in observed[0]["pools"]
    ] == [(False, 100, 60, 80), (True, 50, 40, 40)]
    assert observed[1] == {
        "owner": "persistent_buffers",
        "initialized": False,
        "pools": [],
    }
    assert len(pools) == 2


@pytest.mark.parametrize("single_pool", [False, True])
def test_failed_snapshot_is_explicit_and_does_not_block_release_trace(
    monkeypatch, caplog, single_pool
):
    class MissingGpuPool:
        def snapshot(self):
            raise RuntimeError("snapshot unavailable")

    saver = (
        SingleGpuSaver(MissingGpuPool())
        if single_pool
        else GpuSaver({("weights", True, False, "mmap", 0): MissingGpuPool()})
    )
    monkeypatch.setenv("TOKENSPEED_MEMORY_SAVER_TRACE", "1")
    monkeypatch.setattr(adapter, "_primary_memory_saver", saver)
    monkeypatch.setattr(adapter, "_buffer_memory_savers", {})
    with caplog.at_level("INFO"):
        adapter._trace_memory_pools("before_pause", "weights")
    row = json.loads(caplog.records[-1].message.split(" ", 1)[1])
    assert row["error"] == "RuntimeError: snapshot unavailable"
    assert "owners" not in row
    assert row["stage"] == "before_pause"


def test_device_metadata_preserves_pause_and_resume_observations(monkeypatch, caplog):
    class Saver(GpuSaver):
        def __init__(self):
            super().__init__(
                {
                    (
                        "weights",
                        True,
                        False,
                        "mmap",
                        adapter.torch.device("cuda:0"),
                    ): GpuPool(
                        (1, 2),
                        [{"total_size": 50, "allocated_size": 40, "active_size": 40}],
                    )
                }
            )
            self.paused = False

        def pause(self, tag):
            self.paused = True

        def resume(self, tag):
            self.paused = False

    saver = Saver()
    monkeypatch.setenv("TOKENSPEED_MEMORY_SAVER_TRACE", "1")
    monkeypatch.setattr(adapter, "_primary_memory_saver", saver)
    monkeypatch.setattr(adapter, "_buffer_memory_savers", {})
    # No device allocator is present in this lifecycle stand-in.
    monkeypatch.setattr(adapter.torch.version, "cuda", None)
    monkeypatch.setattr(adapter.torch.version, "hip", None)
    memory = adapter._TorchMemorySaverAdapterReal()
    with caplog.at_level("INFO"):
        memory.pause("weights")
        assert saver.paused
        memory.resume("weights")
        assert not saver.paused
    rows = [json.loads(record.message.split(" ", 1)[1]) for record in caplog.records]
    assert len(rows) == 4
    assert [row["stage"] for row in rows] == [
        "before_pause",
        "after_pause",
        "before_resume",
        "after_resume",
    ]
    for row in rows:
        assert row["event"] == "memory_saver_pools"
        assert "error" not in row
        assert row["tag"] == "weights"
        assert row["pid"] > 0
        assert "torch_pinned_host_allocator" in row
        pool = row["owners"][0]["pools"][0]
        assert pool["device"] == "cuda:0"
        assert pool["cpu_backup"] is True
        assert pool["segment_bytes"] == 50


def test_single_pool_observes_owner_totals_without_inferring_tag_policy(
    monkeypatch, caplog
):
    primary = SingleGpuSaver(
        GpuPool(
            (1, 1),
            [
                {"total_size": 100, "allocated_size": 60, "active_size": 80},
                {"total_size": 50, "allocated_size": 40, "active_size": 40},
            ],
        )
    )
    persistent = SingleGpuSaver(
        GpuPool(
            (1, 2),
            [
                {"total_size": 200, "allocated_size": 150, "active_size": 175},
            ],
        )
    )
    monkeypatch.setenv("TOKENSPEED_MEMORY_SAVER_TRACE", "1")
    monkeypatch.setattr(adapter, "_primary_memory_saver", primary)
    monkeypatch.setattr(
        adapter, "_buffer_memory_savers", {"persistent_buffers": persistent}
    )
    # The stand-ins supply GPU allocator snapshots without creating a context.
    monkeypatch.setattr(adapter.torch.version, "cuda", None)
    monkeypatch.setattr(adapter.torch.version, "hip", None)
    memory = adapter._TorchMemorySaverAdapterReal()
    with caplog.at_level("INFO"):
        memory.pause("weights")
        assert primary.paused
        memory.resume("weights")
        assert not primary.paused
    rows = [json.loads(record.message.split(" ", 1)[1]) for record in caplog.records]
    assert [row["stage"] for row in rows] == [
        "before_pause",
        "after_pause",
        "before_resume",
        "after_resume",
    ]
    for row in rows:
        assert "error" not in row
        owners = {entry["owner"]: entry for entry in row["owners"]}
        for name, totals in [
            ("primary", (2, 150, 100, 120)),
            ("persistent_buffers", (1, 200, 150, 175)),
        ]:
            owner = owners[name]
            assert owner["initialized"]
            assert len(owner["pools"]) == 1
            pool = owner["pools"][0]
            assert (
                tuple(
                    pool[k]
                    for k in (
                        "segment_count",
                        "segment_bytes",
                        "allocated_bytes",
                        "active_bytes",
                    )
                )
                == totals
            )
            assert pool["scope"] == "owner"
            # A weights lifecycle event cannot identify the contents of a shared pool.
            for key in (
                "tag",
                "cpu_backup",
                "disk_backup",
                "cpu_backup_backend",
                "device",
            ):
                assert pool[key] is None


def test_observing_lazy_saver_does_not_initialize_it():
    saver = pytest.importorskip("torch_memory_saver").TorchMemorySaver()
    assert adapter.memory_pool_observation({"primary": saver}) == [
        {"owner": "primary", "initialized": False, "pools": []}
    ]
    assert saver._impl is None
