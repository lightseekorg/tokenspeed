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

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, suite="runtime-1gpu")

# Two 64-token codec pages per block exercise partial tail returns.
_BLOCK_TOKENS = 128


def _make_scheduler(executor):
    from tokenspeed_engine import scheduler as ts

    cfg = ts.SchedulerConfig()
    cfg.prefix_granularity = _BLOCK_TOKENS
    cfg.num_device_pages = 5
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack
    cfg.disable_l2_cache = False
    cfg.disable_prefix_cache = False
    cfg.num_snapshot_pages = executor.num_snapshot_pages
    cfg.max_retracted_requests = 1
    cfg.max_scheduled_tokens = 5 * _BLOCK_TOKENS
    cfg.max_batch_size = 1
    cfg.max_resident_requests = 1
    cfg.cache_groups = [
        ts.CacheGroupConfig(
            group_id="kv",
            block_granularity=_BLOCK_TOKENS,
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
    cfg.num_host_pages = executor.num_host_pages
    cfg.host_group_packing = list(executor.host_group_packing)
    cfg.snapshot_group_packing = list(executor.snapshot_group_packing)
    if executor.host_tails is not None:
        executor.host_tails.configure_scheduler(cfg)
    cfg.debug_force_retraction_interval = 1
    cfg.debug_force_retraction_max_per_request = 1
    scheduler = ts.Scheduler(cfg)
    if executor.host_tails is not None:
        executor.host_tails.bind(scheduler.host_tails)
    return scheduler


def _mixed_store(scheduler):
    from tokenspeed_engine import scheduler as ts

    request = ts.RequestSpec()
    request.request_id = "a"
    request.tokens = list(range(3 * _BLOCK_TOKENS - 1))
    scheduler.submit_requests([request])
    for token in (123, 124):
        scheduler.next_execution_plan()
        event = ts.ForwardEvent.ExtendResult()
        event.request_id = "a"
        event.tokens = [token]
        _advance(scheduler, event)
    return scheduler.next_execution_plan()


def _advance(scheduler, event):
    from tokenspeed_engine import scheduler as ts

    batch = ts.ExecutionEvent()
    batch.add_event(event)
    scheduler.advance(batch)


def _exercise(
    *,
    codec: str,
    channels: int,
    chunk_blocks: int | None,
    host_parents: int,
    release_host_cache_on_sleep: bool,
):
    from tempfile import TemporaryDirectory

    import numpy as np
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.registry import KernelRegistry

    from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor
    from tokenspeed.runtime.cache.l2.huffman.config import HuffmanSettings
    from tokenspeed.runtime.cache.l2.huffman.tables import calibrate
    from tokenspeed.runtime.cache.l2.sizing import RetractionPoolRequest
    from tokenspeed.runtime.cache.transfer.layout import (
        CacheField,
        CacheGroupLayout,
        CacheTransferLayout,
        combine_cache_transfer_layouts,
    )
    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
        CacheRuntimeContract,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(True, device="cuda")
    field_bytes = _BLOCK_TOKENS * channels
    block_bytes = 4 * field_bytes
    # KV4 packs five mixed pages in the space of four raw pages.
    parent_bytes = (4 if codec == "kv4" else 2) * block_bytes
    source = torch.zeros((9, block_bytes), dtype=torch.uint8)
    state = torch.arange(5, dtype=torch.uint8)[:, None].repeat(1, parent_bytes)
    with saver.named_region("cache_transfer"):
        arena = torch.cat((source.flatten(), state.flatten())).cuda()
    kv = arena[: source.numel()].view_as(source)
    aux = arena[source.numel() :].view_as(state)
    layout_parents = 4
    target = CacheTransferLayout(
        layout_parents,
        (
            CacheGroupLayout(
                "kv",
                2,
                (
                    CacheField("a.k", 0, 0, block_bytes, field_bytes),
                    CacheField("a.v", 0, field_bytes, block_bytes, field_bytes),
                ),
            ),
            CacheGroupLayout(
                "aux",
                1,
                (CacheField("a.state", 0, source.numel(), parent_bytes, parent_bytes),),
            ),
        ),
        (arena,),
        (("a.k", "a.v", "a.state"), ()),
    )
    draft = CacheTransferLayout(
        layout_parents,
        (
            CacheGroupLayout(
                "kv",
                2,
                (
                    CacheField("d.k", 0, 2 * field_bytes, block_bytes, field_bytes),
                    CacheField("d.v", 0, 3 * field_bytes, block_bytes, field_bytes),
                ),
            ),
        ),
        (arena,),
        (("d.k", "d.v"),),
    )
    specs = [
        CacheGroupSpec(
            "kv",
            "full_history",
            rows_per_page=_BLOCK_TOKENS,
            entry_stride_tokens=1,
            replayable=False,
        ),
        CacheGroupSpec("aux", "state", replayable=False),
    ]
    contract = CacheRuntimeContract(
        _BLOCK_TOKENS,
        layout_parents,
        layout_parents * _BLOCK_TOKENS,
        tuple(specs),
        {"kv": 9, "aux": 5},
        {"kv": 2, "aux": 1},
    )

    class Pool:
        def __init__(self, layout):
            self.layout = layout
            self.arena = self
            self.memory_saver_adapter = saver
            self.runtime_contract = contract
            self.device = arena.device
            self.tracker = None

        def cache_transfer_layout(self):
            return self.layout

        def register_layerwise_load_tracker(self, tracker):
            self.tracker = tracker

    pool, draft_pool = Pool(target), Pool(draft)
    compression = None
    if codec == "kv4":
        from tokenspeed_kernel.ops.kvcache.kv4 import KV4Codebook

        from tokenspeed.runtime.cache.l2.kv4 import KV4Config

        with saver.named_region("cache_transfer"):
            compression = KV4Config("kv", (0,), KV4Codebook.build(arena.device))
    elif codec.startswith("huffman"):
        # The first write must contain a compressed and a raw page to test
        # partial tail returns. Online calibration starts with raw writes.
        pages = np.empty((2, 2, 2, 64, channels), dtype=np.uint8)
        pages[:, :, 0].fill(8)
        pages[:, :, 1].fill(17)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "table.npz"
            calibrate(pages, groups_per_kind=1).save(path)
            settings = HuffmanSettings(
                packing=3, table_path=str(path), chunk_blocks=chunk_blocks
            )
            compression = settings.resolve(
                combine_cache_transfer_layouts(target, draft, group_ids=("kv", "aux")),
                specs,
                parent_bytes=parent_bytes,
            )
    executor = HostCacheExecutor(
        pool,
        draft_pool=draft_pool,
        l2_tier=True,
        host_ratio=host_parents / layout_parents,
        host_size_gb=0,
        host_register_chunk_bytes=1 << 20 if release_host_cache_on_sleep else 0,
        host_register_serialize=False,
        host_l2_allocator=None,
        release_host_cache_on_sleep=release_host_cache_on_sleep,
        release_snapshot_on_sleep=False,
        host_headroom_bytes=0,
        snapshot_pool=RetractionPoolRequest(
            host_gb=0,
            ratio=0.75,
            max_retracted_requests=1,
            tail_lcm_blocks_per_request=1,
        ),
        slot_state_exporters=(),
        io_backend="kernel",
        block_alignment=1,
        attn_tp_rank=0,
        kvp_rank=0,
        nprocs_per_node=1,
        world_cpu_group=None,
        cache_observation_capacity=32,
        compression=compression,
    )
    if channels == 64 and KernelRegistry.get().get_for_operator(
        "kvcache", "plan_huffman_write", platform=current_platform()
    ):
        # With a saved codebook, only the direct writer omits staged buffers.
        assert executor._prefix._pool.writer is None
    handle = DeviceHandle(
        pool,
        host_cache_executor=executor,
        fence_l2_transfers_before_forward=False,
    )
    assert handle.supports_cache_signals() == (codec in ("raw", "kv4"))
    assert executor.num_host_pages == host_parents + 1
    raw_pages = parent_bytes // block_bytes
    prefix_pages = {"raw": 2, "kv4": 5}.get(codec, 3)
    assert executor.host_group_packing == (prefix_pages, 1)
    assert executor.snapshot_storage.group_packing == (raw_pages, 1)
    assert executor.snapshot_group_packing == (
        (raw_pages, 1) if compression is not None else ()
    )
    kv4 = compression if codec == "kv4" else None
    scheduler = _make_scheduler(executor)
    _round_trip(scheduler, executor, pool, draft_pool, kv, aux, kv4=kv4, cycle=0)
    if release_host_cache_on_sleep:
        host = executor.host_storage.host_buffer
        address = host.data_ptr()
        for cycle in (1, 2):
            torch.cuda.synchronize()
            executor.sleep_buffers.release()
            try:
                assert not host.is_pinned()
            finally:
                executor.sleep_buffers.restore()
            assert host.is_pinned() and host.data_ptr() == address
            assert not host.any()
            aux.copy_(state)
            _round_trip(
                scheduler, executor, pool, draft_pool, kv, aux, kv4=kv4, cycle=cycle
            )
    executor.shutdown()


def _round_trip(scheduler, executor, pool, draft_pool, kv, aux, *, kv4, cycle: int):
    from tokenspeed_engine import scheduler as ts

    from tokenspeed.runtime.cache.transfer.ops import (
        CacheTransfer,
        PrefixLoadOp,
        PrefixLoadTelemetry,
    )
    from tokenspeed.runtime.engine.scheduler_utils import cache_ops_from_plan

    has_tails = executor.host_tails is not None
    host_parents = executor.num_host_pages - 1
    # KV4 fits all three K/V pages in one parent. Huffman also reserves tails.
    split_kv = has_tails and host_parents == 2
    saver = pool.memory_saver_adapter
    source = torch.empty_like(kv, device="cpu")
    state = aux.cpu()
    plan = _mixed_store(scheduler)
    [store] = [op for op in plan.cache if isinstance(op, ts.Cache.WriteBackOp)]
    [snapshot] = [op for op in plan.cache if isinstance(op, ts.Cache.SnapshotOp)]
    if split_kv:
        # One KV block must be restored from the raw snapshot alongside L2 KV.
        assert list(store.group_ids[0]) == [0, 0]
        assert sorted(snapshot.group_ids[0]) == [0, 1, 1]
        kv_hosts = store.dst_pages[0]
        state_parent = None
        expected_state = torch.full_like(state[0], 99)
    else:
        assert list(store.group_ids[0]) == [0, 0, 0, 1]
        assert list(snapshot.group_ids[0]) == [1]
        kv_hosts = store.dst_pages[0][:3]
        state_parent = store.dst_pages[0][3]
        expected_state = state[store.src_pages[0][3]]
    first, second = store.src_pages[0][:2]
    source.fill_(42)
    target_bytes = kv.shape[1] // 2
    source[first, :target_bytes].fill_(8)
    source[first, target_bytes:].fill_(17)
    source[first, :cycle].fill_(17)
    if len(kv_hosts) == 3:
        source[store.src_pages[0][2]].copy_(source[first])
    source[second] = (
        torch.arange(256, dtype=torch.uint8).roll(cycle).repeat(kv.shape[1] // 256)
    )
    if kv4 is not None:
        # Use exact codebook centers for the target and all byte patterns for the draft.
        source[:, :target_bytes].copy_(
            torch.arange(len(source), dtype=torch.uint8)[:, None] + 1
        )
    kv.copy_(source)
    expected = {
        (tier, group, host): (source, state)[group][dev]
        for tier, op in enumerate((store, snapshot))
        for group, dev, host in zip(
            op.group_ids[0], op.src_pages[0], op.dst_pages[0], strict=True
        )
    }
    main = torch.cuda.current_stream()

    def ops(plan):
        return cache_ops_from_plan(plan, request_admission=lambda _: 1).device

    executor.submit_write_backs(ops(plan), prerequisite_stream=main, fence_stream=main)
    # An admission can reuse the source bytes before either ACK arrives.
    other = ts.RequestSpec()
    other.request_id = "b"
    other.tokens = list(range(2000, 2000 + 3 * _BLOCK_TOKENS))
    scheduler.submit_requests([other])
    assert not scheduler.next_execution_plan().cache
    kv.fill_(93)
    aux.fill_(99)
    result = ts.ForwardEvent.ExtendResult()
    result.request_id = "b"
    result.tokens = [9876]
    _advance(scheduler, result)
    done = ts.ForwardEvent.Finish()
    done.request_id = "b"
    _advance(scheduler, done)
    main.synchronize()
    acks = executor.poll_results()
    assert len(acks) == 2
    if has_tails:
        tails = scheduler.host_tails
        assert tails.occupied == len(kv_hosts) * tails.parts
        with pytest.raises(RuntimeError, match="not ready"):
            tails.read_ids(kv_hosts)
    for event in acks:
        _advance(scheduler, event)
    if has_tails:
        assert tails.occupied == 2
    assert not executor.poll_results()

    def prefix_hit(op_id, dst_parent):
        first_kv = (dst_parent - 1) * 2 + 1
        transfers = tuple(
            CacheTransfer(0, h, i, "", 0) for i, h in enumerate(kv_hosts[:2], first_kv)
        )
        if state_parent is not None:
            transfers += (CacheTransfer(1, state_parent, dst_parent, "", 0),)
        return PrefixLoadOp(op_id, "hit", PrefixLoadTelemetry(2, 0, 1, 1), transfers)

    def load_prefix(op_id):
        aux[1].fill_(99)
        kv.fill_(99)
        executor.submit_load_backs([prefix_hit(op_id, 1)], prerequisite_stream=main)
        pool.tracker.wait_for_layer(0)
        assert torch.equal(aux[1].cpu(), expected_state)
        assert torch.equal(kv[1, :target_bytes].cpu(), source[first, :target_bytes])
        draft_pool.tracker.wait_for_layer(0)
        assert torch.equal(kv[1].cpu(), source[first])
        assert torch.equal(kv[2].cpu(), source[second])
        pool.tracker.wait_for_all_layers()
        executor.load_stream.synchronize()
        [ack] = executor.poll_results()
        assert isinstance(ack, ts.Cache.LoadBackDoneEvent) and ack.op_id == op_id

    load_prefix(100)
    tables = []
    if kv4 is not None:
        book = kv4.codebook
        tables = [
            (t, t.data_ptr(), t.cpu()) for t in (book.rounded, book.codes, book.levels)
        ]
    for i in range(2):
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
        for table, address, content in tables:
            assert table.data_ptr() == address
            assert torch.equal(table.cpu(), content)
        load_prefix(101 + i)

    # Reuse the tracker slots with two loads in flight. Each upload
    # must keep its own destinations until the load stream consumes them.
    kv.fill_(99)
    aux[1:3].fill_(99)
    executor.submit_load_backs([prefix_hit(103, 1)], prerequisite_stream=main)
    executor.submit_load_backs([prefix_hit(104, 2)], prerequisite_stream=main)
    executor.load_stream.synchronize()
    assert sorted(ack.op_id for ack in executor.poll_results()) == [103, 104]
    for i in (1, 2):
        assert torch.equal(aux[i].cpu(), expected_state)
        assert torch.equal(kv[2 * i - 1].cpu(), source[first])
        assert torch.equal(kv[2 * i].cpu(), source[second])

    restore_plan = scheduler.next_execution_plan()
    [restore] = restore_plan.cache
    assert set(restore.source_tiers[0]) == {0, 1}
    if split_kv:
        kv_tiers = {
            tier
            for tier, group in zip(
                restore.source_tiers[0], restore.group_ids[0], strict=True
            )
            if group == 0
        }
        assert kv_tiers == {0, 1}
    kv.fill_(93)
    aux.fill_(99)
    executor.submit_load_backs(ops(restore_plan), prerequisite_stream=main)
    assert not pool.tracker.consumer_indices and not draft_pool.tracker.consumer_indices
    executor.load_stream.synchronize()
    [ack] = executor.poll_results()
    assert isinstance(ack, ts.Cache.RestoreDoneEvent)
    for tier, group, host, dev in zip(
        restore.source_tiers[0],
        restore.group_ids[0],
        restore.src_pages[0],
        restore.dst_pages[0],
        strict=True,
    ):
        assert torch.equal((kv, aux)[group][dev].cpu(), expected[tier, group, host])
    _advance(scheduler, ack)
    assert scheduler.retracted_size() == 0
    done.request_id = "a"
    _advance(scheduler, done)
    assert scheduler.clear_cache()
    # The next plan retires the finished request before the next cycle reuses its ID.
    assert not scheduler.next_execution_plan().cache
    if has_tails:
        assert tails.occupied == 0
    events, _ = executor.poll_cache_observations()
    hits = [row for row in events if row["kind"] == "prefix_load"]
    assert len(hits) == 5
    expected_backend = "huffman" if has_tails else "triton"
    if kv4 is not None:
        expected_backend = "kv4"
    assert all(row["h2d_batch_timing"]["backend"] == expected_backend for row in hits)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="memory saver subprocess requires CUDA preload hooks",
)
@pytest.mark.parametrize(
    "storage,host_parents",
    [
        ("raw", 3),
        ("huffman", 3),
        ("huffman_chunked", 3),
        ("huffman_sleep", 3),
        ("huffman", 2),
        ("kv4", 2),
    ],
)
def test_mixed_prefix_release_and_resume(storage, host_parents):
    import torch_memory_saver

    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), storage, str(host_parents)],
            check=True,
        )


if __name__ == "__main__":
    # With one block of scratch the two-block copy must reuse it on both streams.
    _exercise(
        release_host_cache_on_sleep=sys.argv[1] == "huffman_sleep",
        codec=sys.argv[1],
        host_parents=int(sys.argv[2]),
        # Exercise direct writes across Host remapping with 32 streams per
        # page. The smaller cases keep the staged writer.
        channels=64 if sys.argv[1] == "huffman_sleep" else 16,
        chunk_blocks=1 if sys.argv[1] == "huffman_chunked" else None,
    )
