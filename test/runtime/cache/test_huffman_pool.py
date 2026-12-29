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

"""Exercise a shuffled prefix group across calibration and memory release."""

import gc
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _check_pool():
    from tokenspeed.runtime.cache.l2.huffman.config import OnlineCalibration
    from tokenspeed.runtime.cache.l2.huffman.pool import HuffmanPool
    from tokenspeed.runtime.cache.l2.layerwise_load import LayerwiseLoadTracker
    from tokenspeed.runtime.cache.transfer.layout import (
        CacheField,
        CacheGroupLayout,
        CacheTransferLayout,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(True, device="cuda")
    # Physical rows are in V1, K0, K1, V0 order. Each contains two pages.
    consumers = (("a.k", "a.v"), (), ("b.v", "b.k"))
    fields = tuple(
        CacheField(name, 0, i * 512, 2048, 512)
        for i, name in enumerate(("b.v", "a.k", "b.k", "a.v"))
    )
    source = torch.zeros((6, 4, 512), dtype=torch.uint8)
    source[0].fill_(79)
    source[1:, 0].fill_(9)
    source[1:, 1].fill_(13)
    source[1:, 2].fill_(5)
    source[1:, 3].fill_(40)
    source[4] = torch.arange(256, dtype=torch.uint8).repeat(4, 2)
    with saver.named_region("cache_transfer"):
        arena = source.cuda()
        pairs = torch.tensor([[1, 3], [2, 1], [3, 5], [4, 2], [5, 4]], device="cuda")
        ids = torch.arange(9, -1, -1, dtype=torch.int32, device="cuda")
    layout = CacheTransferLayout(
        1, (CacheGroupLayout("kv", 5, fields),), (arena.view(-1),), consumers
    )
    slots = torch.full((2, 3, 2, 128), -1, pin_memory=True, dtype=torch.int32)
    tails = torch.full((10, 516), 17, pin_memory=True, dtype=torch.uint8)

    def pool(calibration):
        return HuffmanPool(
            layout,
            group_index=0,
            tokens_per_page=8,
            channels=32,
            calibration=calibration,
            chunk_blocks=2,
            layers_per_chunk=2,
            host_slots=slots,
            host_tails=tails,
            memory_saver=saver,
        )

    online = pool(OnlineCalibration(groups_per_kind=1, target_pages=5))
    tracker = LayerwiseLoadTracker(3)
    load_stream = torch.cuda.Stream()

    def restore(codec, n):
        arena[1 : n + 1].fill_(198)
        load_stream.wait_stream(torch.cuda.current_stream())
        slot = tracker.begin_load()
        events = tracker.event_sets[slot].layer_done_events

        def ready(i):
            events[i].record()

        with torch.cuda.stream(load_stream):
            codec.load(pairs[:n], ids[: 2 * n], layer_ready=ready)
        tracker.set_consumers(slot)
        for layer, k, v in [(0, 1, 3), (2, 2, 0)]:
            tracker.wait_for_layer(layer)
            for field in (k, v):
                assert torch.equal(arena[: n + 1, field].cpu(), source[: n + 1, field])

    online.write_back(pairs[:1], ids[:2])
    restore(online, 1)
    online.write_back(pairs[1:], ids[2:])
    restore(online, 5)
    # Both batches were submitted before the table could be installed.
    sizes = slots.view(6, 2, -1)[:, :, 0]
    assert torch.all(sizes[:5] == 0)
    untouched = tails[4:8].clone()
    online.finish_calibration()
    assert online.calibrator.pages_seen == 5
    online.write_back(pairs[1:], ids[2:])
    restore(online, 5)
    assert torch.all(sizes[[2, 1]] == 0)  # early raw and incompressible
    assert torch.all(sizes[[0, 4, 3]] > 0)
    assert torch.all(slots[1, 2] == -1)
    assert torch.equal(tails[4:8], untouched)

    offline = pool(online.calibrator.tables)
    # Use the same codebook from the first write, including for prior raw slots.
    restore(offline, 5)
    offline.write_back(pairs, ids)
    restore(offline, 5)
    assert torch.all(sizes[2] > 0)
    stable = [
        online.fields,
        online.groups,
        online.enc,
        online.lut,
        online.counts,
        offline.fields,
        offline.groups,
        offline.enc,
        offline.lut,
    ]
    for _ in range(2):
        before = [(x.data_ptr(), x.cpu()) for x in stable]
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        try:
            ordinary = sum(
                seg["total_size"]
                for seg in torch.cuda.memory_snapshot()
                if tuple(seg["segment_pool_id"]) == (0, 0)
            )
            assert ordinary == 0
        finally:
            saver.resume(tag="weights")
        for x, (ptr, value) in zip(stable, before, strict=True):
            assert ptr == x.data_ptr() and torch.equal(value, x.cpu())
        restore(offline, 5)
        online.write_back(pairs, ids)
        restore(online, 5)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="memory saver subprocess requires CUDA preload hooks",
)
def test_huffman_pool_release_resume():
    import torch_memory_saver

    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)


if __name__ == "__main__":
    _check_pool()
