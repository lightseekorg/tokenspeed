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


def test_observation_distinguishes_capacity_live_bytes_and_backup_policy():
    pools = {
        ("weights", False, False, "", 0): GpuPool(
            (1, 1), [dict(total_size=100, allocated_size=60, active_size=80)]
        ),
        ("weights", True, False, "mmap", 0): GpuPool(
            (1, 2), [dict(total_size=50, allocated_size=40, active_size=40)]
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
    assert observed[1] == dict(owner="persistent_buffers", initialized=False, pools=[])
    assert len(pools) == 2


def test_failed_snapshot_is_explicit_and_does_not_block_release_trace(
    monkeypatch, caplog
):
    class MissingGpuPool:
        def snapshot(self):
            raise RuntimeError("snapshot unavailable")

    saver = GpuSaver({("weights", True, False, "mmap", 0): MissingGpuPool()})
    monkeypatch.setenv("TOKENSPEED_MEMORY_SAVER_TRACE", "1")
    monkeypatch.setattr(adapter, "_primary_memory_saver", saver)
    monkeypatch.setattr(adapter, "_buffer_memory_savers", {})
    with caplog.at_level("INFO"):
        adapter._trace_memory_pools("before_pause", "weights")
    row = json.loads(caplog.records[-1].message.split(" ", 1)[1])
    assert row["error"] == "RuntimeError: snapshot unavailable"
    assert "owners" not in row
    assert row["stage"] == "before_pause"


def test_non_json_pool_metadata_does_not_block_pause_or_resume(monkeypatch, caplog):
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
                        (1, 2), [dict(total_size=50, allocated_size=40, active_size=40)]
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
    assert all(row["event"] == "observation_error" for row in rows)
    assert all("TypeError" in row["error"] for row in rows)
