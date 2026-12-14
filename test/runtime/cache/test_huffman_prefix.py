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

"""Prefix transfers sharing a Host allocation with uncompressed state."""

import gc
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


def _mixed_store():
    import tokenspeed_scheduler as ts

    cfg = ts.SchedulerConfig()
    cfg.prefix_granularity = 32
    cfg.num_device_pages = 5
    cfg.num_host_pages = 5
    cfg.host_group_packing = [3, 1]
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    cfg.disable_l2_cache = False
    cfg.disable_prefix_cache = False
    cfg.num_snapshot_pages = 4
    cfg.snapshot_group_packing = [2, 1]
    cfg.max_retracted_requests = 1
    cfg.max_scheduled_tokens = 64
    cfg.max_batch_size = 1
    cfg.max_resident_requests = 1
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="kv",
            block_granularity=32,
            total_pages=9,
            cache_blocks_per_lcm_block=2,
            attn_kind=ts.AttnKind.Full,
        ),
        ts.CacheGroupConfig(
            group_id="aux",
            block_granularity=0,
            total_pages=5,
            attn_kind=ts.AttnKind.State,
        ),
    ]
    cfg.set_host_tails(group=0, parts=2, capacity=4)
    cfg.debug_force_retraction_interval = 1
    cfg.debug_force_retraction_max_per_request = 1
    scheduler = ts.Scheduler(cfg)
    request = ts.RequestSpec()
    request.request_id = "a"
    request.tokens = list(range(63))
    scheduler.submit_requests([request])
    for token in (123, 124):
        scheduler.next_execution_plan()
        event = ts.ForwardEvent.ExtendResult()
        event.request_id = "a"
        event.tokens = [token]
        _advance(scheduler, event)
    plan = scheduler.next_execution_plan()
    [store] = [op for op in plan.cache if isinstance(op, ts.Cache.WriteBackOp)]
    return scheduler, store


def _advance(scheduler, event):
    import tokenspeed_scheduler as ts

    batch = ts.ExecutionEvent()
    batch.add_event(event)
    scheduler.advance(batch)


def _exercise():
    import tokenspeed_scheduler as ts
    from tokenspeed_kernel.ops.kvcache.host_transfer import BlockTransferBatch

    from tokenspeed.runtime.cache.host_storage import HostCacheStorage
    from tokenspeed.runtime.cache.l2.huffman_pool import OnlineCalibration
    from tokenspeed.runtime.cache.l2.huffman_prefix import HuffmanPrefix
    from tokenspeed.runtime.cache.transfer.layout import (
        CacheField,
        CacheGroupLayout,
        CacheTransferLayout,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(True, device="cuda")
    scheduler, store = _mixed_store()
    groups, src, dst = store.group_ids[0], store.src_pages[0], store.dst_pages[0]

    def by_group(pages):
        return [
            np.asarray(pages, dtype=np.int64)[np.asarray(groups) == i] for i in range(2)
        ]

    first = BlockTransferBatch.from_group_pairs(by_group(src), by_group(dst))
    compressed, raw = first.device_groups[0]
    assert len(first.host_groups[1]) > 0
    source = torch.zeros((9, 4096), dtype=torch.uint8)
    source[int(compressed)].fill_(8)
    source[int(raw)] = torch.arange(256, dtype=torch.uint8).repeat(16)
    state = torch.arange(5, dtype=torch.uint8)[:, None].repeat(1, 8192)
    with saver.named_region("cache_transfer"):
        kv = source.cuda()
        aux = state.cuda()
    groups = (
        CacheGroupLayout(
            "kv",
            2,
            (
                CacheField("a.k", 0, 0, 4096, 2048),
                CacheField("a.v", 0, 2048, 4096, 2048),
            ),
        ),
        CacheGroupLayout("aux", 1, (CacheField("a.state", 1, 0, 8192, 8192),)),
    )
    layout = CacheTransferLayout(
        4, groups, (kv.view(-1), aux.view(-1)), (("a.k", "a.v", "a.state"), ())
    )
    specs = [
        CacheGroupSpec(
            "kv",
            "full_history",
            rows_per_page=32,
            entry_stride_tokens=1,
            replayable=False,
        ),
        CacheGroupSpec("aux", "state", replayable=False),
    ]
    storage = HostCacheStorage(
        layout,
        group_specs=specs,
        num_host_lcm_blocks=5,
        block_alignment=128,
        align_host_buffer=False,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
    )
    storage.host_buffer.fill_(79)
    prefix = HuffmanPrefix(
        layout,
        storage,
        host_tails=scheduler.host_tails,
        slot_bytes=1280,
        alignment=128,
        channels=64,
        tokens_per_page=16,
        calibration=OnlineCalibration(groups_per_kind=1, target_pages=2),
        chunk_blocks=1,
        layers_per_chunk=1,
        memory_saver=saver,
    )
    assert storage.group_packing == (2, 1)
    assert prefix.group_packing == (3, 1)
    assert prefix.capacity.parents == 4

    write, read = torch.cuda.Stream(), torch.cuda.Stream()
    main = torch.cuda.current_stream()

    def restore(rows):
        kv.fill_(93)
        aux.fill_(99)
        read.wait_stream(main)
        ready = [torch.cuda.Event() for _ in range(2)]
        finish = prefix.load(rows, read, layer_ready=lambda i: ready[i].record())
        main.wait_event(ready[-1])
        for i, (arena, expected) in enumerate(((kv, source), (aux, state))):
            for row in rows.device_groups[i]:
                assert torch.equal(arena[row].cpu(), expected[row])
        main.wait_event(finish)

    write.wait_stream(main)
    ticket = prefix.write_back(first, write)
    with pytest.raises(RuntimeError, match="not ready"):
        prefix.load(first, read, layer_ready=lambda _: None)
    main.wait_event(ticket.finish)
    kv.zero_()
    aux.zero_()
    ticket.finish.synchronize()
    assert prefix.poll_write(ticket)
    assert prefix.available_tails == 0
    with pytest.raises(RuntimeError, match="not ready"):
        prefix.load(first, read, layer_ready=lambda _: None)
    done = ts.Cache.WriteBackDoneEvent()
    [done.op_id] = store.op_ids
    _advance(scheduler, done)
    assert prefix.available_tails == 2
    with pytest.raises(RuntimeError, match="stale"):
        prefix.poll_write(ticket)
    restore(first)
    for _ in range(2):
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        try:
            assert (
                sum(
                    s["total_size"]
                    for s in torch.cuda.memory_snapshot()
                    if tuple(s["segment_pool_id"]) == (0, 0)
                )
                == 0
            )
        finally:
            saver.resume(tag="weights")
        restore(first)
    torch.cuda.synchronize()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="memory saver subprocess requires CUDA preload hooks",
)
def test_mixed_prefix_release_and_resume():
    import torch_memory_saver

    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True)


if __name__ == "__main__":
    _exercise()
