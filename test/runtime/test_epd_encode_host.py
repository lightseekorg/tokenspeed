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

"""An EPD encode rank's data plane: admitting requests (their cache lookups
and shared-memory pixels, opened on every rank before any consumes them),
embedding batches and copying each item's rows into its send slot,
reporting the finished copies, and collecting garbage every few batches.
The host's loop and sender are tested in
Rust (``ts-control``'s ``encode``, ``ts-pd``'s ``epd::sender``); the vision
tower here is a stand-in that returns the items' pixels.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from dataclasses import replace
from datetime import timedelta
from multiprocessing import shared_memory
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# CPU tests scheduled in runtime-1gpu because they import the full runtime.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=20, suite="runtime-1gpu", exclusive_group="process-groups")

from tokenspeed.runtime.cache.embedding_cache import EmbeddingStorage  # noqa: E402
from tokenspeed.runtime.engine.gc_hooks import (  # noqa: E402
    FULL_COLLECTION_INTERVAL,
    freeze_startup_heap,
)
from tokenspeed.runtime.engine.io_struct import MsgpackEncoder  # noqa: E402
from tokenspeed.runtime.epd.encode_host import (  # noqa: E402
    EncodeDataPlane,
    EncodeSettings,
    SendRing,
    assign_encoded_embeddings,
    embedding_cache_bytes,
    encode_send_ring_on_host,
)
from tokenspeed.runtime.epd.encode_worker import EncodeRequest  # noqa: E402
from tokenspeed.runtime.epd.recv_pool import use_http_rvq  # noqa: E402
from tokenspeed.runtime.multimodal.embedder import EncoderSpec  # noqa: E402
from tokenspeed.runtime.multimodal.inputs import (  # noqa: E402
    Modality,
    MultimodalDataItem,
)
from tokenspeed.runtime.multimodal.shm_transport import ShmTensorHandle  # noqa: E402
from tokenspeed.runtime.utils.env import envs  # noqa: E402

HIDDEN = 4


@pytest.mark.parametrize(
    "rank,tp_ranks,expected", [(0, (0,), 0), (3, (3, 7), 0), (7, (3, 7), 1)]
)
def test_native_encode_settings_report_the_group_local_metric_rank(
    rank, tp_ranks, expected
):
    settings = EncodeSettings(
        rank=rank,
        tp_ranks=tp_ranks,
        cpu_collective_timeout_seconds=None,
        collective_bind_host="127.0.0.1",
        handshake_address=None,
        engine_index=0,
        ready_response=None,
        bootstrap_port=None,
        bootstrap_url="http://127.0.0.1:1/route",
        http_rvq=False,
        library="unused-mooncake-library",
        local_ip="127.0.0.1",
        protocol="tcp",
        ib_device="",
        bootstrap_timeout_s=1.0,
        transfer_workers=1,
        ring_slots=2,
        ring_slot_bytes=1024,
        ring_base=0,
        ring_deepstack_base=0,
        max_batch_tokens=128,
        max_batch_items=2,
        cache_device_bytes=1024,
        cache_host_pages=0,
        metrics_enabled=True,
        metrics_prometheus_dir=None,
        metrics_relay_endpoint=None,
        metrics_model_name="test-encoder",
        metrics_app_key="",
    )
    assert settings.attn_tp_rank == expected
    with pytest.raises(ValueError):
        _ = replace(settings, rank=max(tp_ranks) + 1).attn_tp_rank


class _Tower:
    """A vision tower whose output rows are the items' pixels."""

    num_deepstack_embeddings = 0

    def __init__(self, fail: Exception | None = None) -> None:
        self.calls: list[list[int]] = []
        self._fail = fail

    def image_encoder(self, items):
        self.calls.append([item.hash for item in items])
        if self._fail is not None:
            raise self._fail
        return torch.cat([item.feature for item in items])

    def get_multimodal_encoder_specs(self):
        return {Modality.IMAGE: EncoderSpec(self.image_encoder)}


def _item(image: int, rows: int) -> MultimodalDataItem:
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=image,
        offsets=[(0, rows - 1)],
        feature=torch.full((rows, HIDDEN), float(image)),
    )


def _frames(*items: MultimodalDataItem, room: int = 1) -> list[bytes]:
    request = EncodeRequest(
        request_id=f"r{room}",
        bootstrap_host="h",
        bootstrap_port=1,
        bootstrap_room=room,
        items=list(items),
    )
    return [bytes(frame) for frame in MsgpackEncoder().encode(request)]


def _plane(
    tower,
    *,
    slots=4,
    slot_bytes=1024,
    cache_bytes=1 << 20,
    host_bytes=0,
    deepstack=False,
    metrics_options=None,
    tp_cpu_group=None,
):
    ring = SendRing(
        slots=slots,
        slot_bytes=slot_bytes,
        deepstack=deepstack,
        device="cpu",
        http_rvq=False,
    )
    plane = EncodeDataPlane(
        model=tower,
        cache=EmbeddingStorage(cache_bytes, host_bytes, torch.device("cpu")),
        ring=ring,
        device="cpu",
        tp_cpu_group=tp_cpu_group,
        metrics_options=metrics_options,
    )
    return plane, ring


def _slot(ring: SendRing, slot: int, rows: int) -> torch.Tensor:
    start = slot * ring.slot_bytes
    return (
        ring.buffer[start : start + rows * HIDDEN * 4]
        .view(torch.float32)
        .view(rows, HIDDEN)
    )


# --- the data plane ---


def test_a_batch_runs_the_tower_once_and_lands_in_its_slots():
    tower = _Tower()
    plane, ring = _plane(tower)
    plane.admit([(1, _frames(_item(7, 3), room=1)), (2, _frames(_item(8, 2), room=2))])
    plane.encode([(1, 2), (2, 0)])
    assert tower.calls == [[7, 8]]
    # Copies on the host finish at once.
    assert plane.encoded() == [
        (1, None, 3, HIDDEN, "torch.float32", 3 * HIDDEN * 4, 0, 0),
        (2, None, 2, HIDDEN, "torch.float32", 2 * HIDDEN * 4, 0, 0),
    ]
    assert plane.encoded() == []
    assert torch.equal(_slot(ring, 2, 3), torch.full((3, HIDDEN), 7.0))
    assert torch.equal(_slot(ring, 0, 2), torch.full((2, HIDDEN), 8.0))


def test_a_cached_image_skips_the_tower_but_still_lands():
    tower = _Tower()
    plane, ring = _plane(tower)
    plane.admit([(1, _frames(_item(7, 3), room=1))])
    plane.encode([(1, 0)])
    plane.encoded()
    plane.apply_cache([], [], (1, 7), [], [])
    plane.admit([(2, _frames(_item(7, 3), room=2))])
    plane.apply_cache([], [(2, 7)], None, [], [])
    plane.encode([(2, 1)])
    assert tower.calls == [[7]]
    assert plane.encoded()[0][:3] == (2, None, 3)
    assert torch.equal(_slot(ring, 1, 3), torch.full((3, HIDDEN), 7.0))


def test_a_cached_image_keeps_its_deepstack_rows():
    class DeepTower(_Tower):
        num_deepstack_embeddings = 1

        def image_encoder(self, items):
            rows = super().image_encoder(items)
            return torch.cat([rows, -rows], dim=1)

        @staticmethod
        def separate_deepstack_embeds(embedding):
            return embedding[:, :HIDDEN], embedding[:, HIDDEN:]

    plane, ring = _plane(
        DeepTower(), deepstack=True, cache_bytes=64, host_bytes=2 << 20
    )
    plane.admit([(1, _frames(_item(5, 2), room=1))])
    plane.encode([(1, 0)])
    assert plane.encoded()[0][6:] == (HIDDEN, 2 * HIDDEN * 4)
    plane.apply_cache([], [], (1, 5), [], [])
    plane.admit([(3, _frames(_item(6, 2)))])
    plane.encode([(3, 0)])
    plane.encoded()
    plane.apply_cache([], [], (3, 6), [(5, [0])], [])
    plane.admit([(2, _frames(_item(5, 2), room=2))])
    plane.apply_cache([(5, [0])], [(2, 5)], None, [(6, [0])], [])
    plane.encode([(2, 1)])
    # Both halves go out on a hit.
    assert plane.encoded()[0][6:] == (HIDDEN, 2 * HIDDEN * 4)
    deep = ring.deepstack_buffer[ring.slot_bytes : ring.slot_bytes + 2 * HIDDEN * 4]
    assert torch.equal(
        deep.view(torch.float32).view(2, HIDDEN), torch.full((2, HIDDEN), -5.0)
    )


def test_a_tower_failure_fails_only_its_batch():
    plane, _ = _plane(_Tower(fail=RuntimeError("bad grid")))
    plane.admit([(1, _frames(_item(7, 3), room=1))])
    plane.encode([(1, 0)])
    ((admission, failure, *_),) = plane.encoded()
    assert admission == 1
    assert "bad grid" in failure


def test_an_item_larger_than_its_slot_fails_alone():
    tower = _Tower()
    # 64 bytes a slot: four rows of four floats.
    plane, ring = _plane(tower, slot_bytes=64)
    plane.admit([(1, _frames(_item(7, 5), room=1)), (2, _frames(_item(8, 4), room=2))])
    plane.encode([(1, 0), (2, 1)])
    big, fits = plane.encoded()
    assert big[0] == 1 and "TOKENSPEED_EPD_ENCODE_RING_SLOT_MB" in big[1]
    assert fits[:2] == (2, None)
    assert torch.equal(_slot(ring, 1, 4), torch.full((4, HIDDEN), 8.0))


def test_a_request_with_two_items_is_taken_but_not_kept():
    plane, _ = _plane(_Tower())
    # The host refuses it and releases it; the cache is not consulted.
    item = _item(7, 1)
    handle = ShmTensorHandle.publish(item.feature)
    item.feature, item.feature_shm = None, handle
    try:
        plane.admit([(1, _frames(item, _item(8, 1), room=1))])
        assert not Path("/dev/shm", handle.shm_name).exists()
        assert handle.shm_name not in Path("/proc/self/maps").read_text()
        plane.release([1])
        with pytest.raises(KeyError):
            plane.encode([(1, 0)])
    finally:
        handle.release()


def test_a_full_collection_runs_every_interval_of_batches():
    # Serving's collector: CPython starts no full collection by itself, so
    # every one recorded here is the data plane's.
    thresholds = gc.get_threshold()
    freeze_startup_heap()
    full_collections: list[int] = []
    batch = 0

    def record(phase: str, info: dict) -> None:
        if phase == "stop" and info["generation"] == 2:
            full_collections.append(batch)

    gc.callbacks.append(record)
    try:
        plane, _ = _plane(_Tower(), cache_bytes=0)
        for batch in range(1, 2 * FULL_COLLECTION_INTERVAL + 1):
            plane.admit([(batch, _frames(_item(7, 1), room=batch))])
            plane.encode([(batch, 0)])
            plane.encoded()
    finally:
        gc.callbacks.remove(record)
        gc.unfreeze()
        gc.set_threshold(*thresholds)
        gc.collect()
    assert full_collections == [FULL_COLLECTION_INTERVAL, 2 * FULL_COLLECTION_INTERVAL]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_copy_is_reported_only_once_it_finished():
    tower = _Tower()
    ring = SendRing(
        slots=1, slot_bytes=1024, deepstack=False, device="cuda", http_rvq=False
    )
    plane = EncodeDataPlane(
        model=tower,
        cache=EmbeddingStorage(1 << 20, 0, torch.device("cuda")),
        ring=ring,
        device="cuda",
        tp_cpu_group=None,
    )
    item = _item(7, 3)
    item.feature = item.feature.cuda()
    plane._items[1] = (item, False)
    torch.cuda.synchronize()
    # Hold the stream behind a long kernel so the copy is still queued.
    torch.cuda._sleep(1 << 30)
    plane.encode([(1, 0)])
    assert plane.encoded() == []
    torch.cuda.synchronize()
    assert plane.encoded()[0][:3] == (1, None, 3)


# --- shared-memory pixels across the TP ranks ---


@pytest.mark.parametrize("name", ["", "/", ".", "..", "a/b", "/a/b"])
def test_admission_rejects_invalid_pixel_segment_names(name):
    plane, _ = _plane(_Tower())
    item = _item(7, 3)
    item.feature_shm = ShmTensorHandle(
        name, tuple(item.feature.shape), item.feature.dtype
    )
    item.feature = None
    with pytest.raises(ValueError, match="Invalid pixel SHM name"):
        plane.admit([(1, _frames(item))])


def test_queued_pixels_keep_only_the_mapping_until_hit_miss_or_release():
    class PinnedTower(_Tower):
        def image_encoder(self, items):
            assert all(item.feature.is_pinned() for item in items)
            return super().image_encoder(items)

    tower = PinnedTower()
    plane, ring = _plane(tower)
    plane._cache.stage(0, (torch.full((3, HIDDEN), 7.0), None))
    plane.apply_cache([], [], (0, 7), [], [])
    handles = {}

    def mapped():
        regions = Path("/proc/self/maps").read_text()
        return {key for key, handle in handles.items() if handle.shm_name in regions}

    try:
        requests = []
        for key in (7, 8, 9):
            item = _item(key, 3)
            handles[key] = ShmTensorHandle.publish(item.feature)
            item.feature, item.feature_shm = None, handles[key]
            requests.append((key, _frames(item, room=key)))
        plane.admit(requests)
        assert mapped() == {7, 8, 9}
        targets = [fd.resolve().name for fd in Path("/proc/self/fd").iterdir()]
        for handle in handles.values():
            assert not Path("/dev/shm", handle.shm_name).exists()
            assert all(handle.shm_name not in target for target in targets)

        plane.release([9])
        assert mapped() == {7, 8}
        plane.apply_cache([], [(7, 7)], None, [], [])
        assert mapped() == {8}
        plane.encode([(7, 0), (8, 1)])
        assert not mapped()
        assert tower.calls == [[8]]
        assert torch.equal(_slot(ring, 0, 3), torch.full((3, HIDDEN), 7.0))
        assert torch.equal(_slot(ring, 1, 3), torch.full((3, HIDDEN), 8.0))
    finally:
        for handle in handles.values():
            handle.release()


def _admit_on_rank(rank, rendezvous, metadata, cached):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        plane, ring = _plane(_Tower(), slots=1, tp_cpu_group=dist.group.WORLD)
        if cached:
            plane._cache.stage(10, (torch.zeros(3, HIDDEN), None))
            plane.apply_cache([], [], (10, 0), [], [])
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=0,
            offsets=[(0, 2)],
            feature_shm=ShmTensorHandle(*metadata),
        )
        # Without the rendezvous rank 0 would unlink the segment before rank 1
        # opened it.
        if rank == 1:
            time.sleep(0.5)
        # Both requests refer to one publication. Reuse its name while the
        # original pixels are still queued on both ranks.
        plane.admit([(1, _frames(item)), (2, _frames(item, room=2))])
        dist.barrier()
        if rank == 0:
            replacement = shared_memory.SharedMemory(
                name=metadata[0], create=True, size=3
            )
            replacement.buf[:] = b"new"
            replacement.close()
        dist.barrier()
        second, _ = plane._items[2]
        assert torch.equal(
            second.feature, torch.arange(12, dtype=torch.float32).reshape(3, HIDDEN)
        )
        del second
        plane.release([2])
        if cached:
            plane.apply_cache([], [(1, 0)], None, [], [])
        plane.encode([(1, 0)])
        expected = (
            torch.zeros(3, HIDDEN)
            if cached
            else torch.arange(12, dtype=torch.float32).reshape(3, HIDDEN)
        )
        assert torch.equal(_slot(ring, 0, 3), expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cached", [False, True], ids=["cache-miss", "cache-hit"])
def test_ranks_keep_original_pixels_when_the_producer_reuses_a_name(tmp_path, cached):
    handle = ShmTensorHandle.publish(
        torch.arange(12, dtype=torch.float32).reshape(3, 4)
    )
    try:
        mp.spawn(
            _admit_on_rank,
            args=(
                f"file://{tmp_path / 'rendezvous'}",
                (handle.shm_name, handle.shape, handle.dtype),
                cached,
            ),
            nprocs=2,
        )
        replacement = shared_memory.SharedMemory(name=handle.shm_name)
        try:
            assert bytes(replacement.buf) == b"new"
        finally:
            replacement.close()
    finally:
        handle.release()


def _pin_failure_on_rank(rank, rendezvous, metadata):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        tower = _Tower()
        plane, ring = _plane(tower, tp_cpu_group=dist.group.WORLD)
        plane._cache.stage(0, (torch.full((3, HIDDEN), 7.0), None))
        plane.apply_cache([], [], (0, 7), [], [])
        miss = _item(8, 3)
        miss.feature, miss.feature_shm = None, ShmTensorHandle(*metadata)
        plane.admit([(1, _frames(miss)), (2, _frames(_item(7, 3), room=2))])
        plane.apply_cache([], [(2, 7)], None, [], [])

        # Simulate one rank running out of pinned memory. The sender must
        # already be able to collect the hit when pinning starts.
        ready = []

        def out_of_memory(tensor):
            ready.extend(plane.encoded())
            raise RuntimeError("pinned memory exhausted")

        with pytest.MonkeyPatch.context() as patch:
            if rank == 1:
                patch.setattr(torch.Tensor, "pin_memory", out_of_memory)
            plane.encode([(1, 0), (2, 1)])
        if rank == 1:
            assert [result[0] for result in ready] == [2]
        hit, failed = ready + plane.encoded()
        assert hit[:2] == (2, None)
        assert torch.equal(_slot(ring, 1, 3), torch.full((3, HIDDEN), 7.0))
        assert failed[0] == 1 and "pin" in failed[1]
        assert tower.calls == []

        plane.admit([(3, _frames(_item(9, 3), room=3))])
        plane.encode([(3, 0)])
        assert plane.encoded()[0][:2] == (3, None)
        assert tower.calls == [[9]]
    finally:
        dist.destroy_process_group()


def test_a_pin_failure_on_one_rank_preserves_hits_and_skips_the_tower(tmp_path):
    handle = ShmTensorHandle.publish(torch.full((3, HIDDEN), 8.0))
    try:
        mp.spawn(
            _pin_failure_on_rank,
            args=(
                f"file://{tmp_path / 'rendezvous'}",
                (handle.shm_name, handle.shape, handle.dtype),
            ),
            nprocs=2,
        )
    finally:
        handle.release()


# --- the tower's output and the cache's size ---


def test_the_tower_output_splits_into_items_and_deepstack_columns():
    class Model:
        num_deepstack_embeddings = 3

        @staticmethod
        def separate_deepstack_embeds(embedding):
            return embedding[:, :4], embedding[:, 4:]

    items = [
        MultimodalDataItem(modality=Modality.IMAGE, offsets=[(0, 1)]),
        MultimodalDataItem(modality=Modality.IMAGE, offsets=[(0, 2)]),
    ]
    output = torch.arange(5 * 16, dtype=torch.float32).reshape(5, 16)
    assign_encoded_embeddings(items, output, Model())
    assert torch.equal(items[0].encoded, output[0:2, :4])
    assert torch.equal(items[0].encoded_deepstack, output[0:2, 4:])
    assert torch.equal(items[1].encoded, output[2:5, :4])
    assert items[1].encoded_deepstack.is_contiguous()
    with pytest.raises(ValueError, match="token-count"):
        assign_encoded_embeddings(items[:1], output, Model())


def test_the_cache_capacity_knobs(monkeypatch):
    field = envs.TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB
    monkeypatch.setenv(field.name, "8")
    assert embedding_cache_bytes(field) == 8 << 20
    monkeypatch.setenv(field.name, "-5")
    with pytest.raises(ValueError, match=field.name):
        embedding_cache_bytes(field)


@pytest.mark.parametrize("transport", [None, "rdma", "http"])
@pytest.mark.parametrize("mode", ["encode", "prefill", "null"])
def test_encode_send_ring_on_host_matches_the_encode_ranks_ring(
    monkeypatch, transport, mode
):
    # The launcher reads it to choose how ROCm pins Host memory, before any
    # encode rank builds its ring for the same transport. The meta device
    # stands in for the accelerator, which the ring leaves only for Host
    # memory.
    field = envs.TOKENSPEED_EPD_RVQ_TRANSPORT
    if transport is None:
        monkeypatch.delenv(field.name, raising=False)
    else:
        monkeypatch.setenv(field.name, transport)
    ring = SendRing(
        slots=2,
        slot_bytes=1024,
        deepstack=False,
        device="meta",
        http_rvq=use_http_rvq(),
    )
    assert encode_send_ring_on_host(mode) == (
        mode == "encode" and ring.buffer.device.type == "cpu"
    )


def test_mixed_batch_publishes_hits_even_if_the_tower_fails():
    tower = _Tower()
    plane, ring = _plane(tower)
    plane.admit([(1, _frames(_item(7, 3)))])
    plane.encode([(1, 0)])
    plane.encoded()
    plane.apply_cache([], [], (1, 7), [], [])
    tower._fail = RuntimeError("bad grid")
    plane.admit([(2, _frames(_item(9, 3))), (3, _frames(_item(7, 3)))])
    plane.apply_cache([], [(3, 7)], None, [], [])
    plane.encode([(2, 0), (3, 1)])
    hit, miss = plane.encoded()
    assert hit[:2] == (3, None)
    assert miss[0] == 2 and "bad grid" in miss[1]
    assert torch.equal(_slot(ring, 1, 3), torch.full((3, HIDDEN), 7.0))
    assert tower.calls == [[7], [9]]


def test_npu_encode_lands_rows_on_selected_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("needs an NPU")
    tower = _Tower()
    device = torch.device("npu", torch.npu.current_device())
    ring = SendRing(
        slots=1, slot_bytes=1024, deepstack=False, device=device, http_rvq=False
    )
    plane = EncodeDataPlane(
        model=tower,
        cache=EmbeddingStorage(1 << 20, 0, device),
        ring=ring,
        device=device,
        tp_cpu_group=None,
    )
    thread = threading.current_thread()
    original_name = thread.name
    try:
        plane.enter_forward_thread()
        item = _item(7, 3)
        item.feature = item.feature.to(device)
        # Admission reads CPU wire frames; seed an NPU tensor to test the device copy.
        plane._items[1] = (item, False)
        plane.encode([(1, 0)])
        torch.npu.synchronize()
        assert plane.encoded()[0][:3] == (1, None, 3)
        assert plane.encoded() == []
        assert torch.equal(_slot(ring, 0, 3).cpu(), torch.full((3, HIDDEN), 7.0))
    finally:
        thread.name = original_name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_metric_observer_sees_cached_admissions_and_disables_on_failure():
    calls = []

    def factory(**options):
        def observe(phase, items):
            calls.append((phase, len(items)))
            if phase == "encoded":
                raise RuntimeError("monitoring unavailable")

        return observe

    class Tower(_Tower):
        def get_multimodal_encoder_specs(self):
            return {
                Modality.IMAGE: EncoderSpec(
                    self.image_encoder, make_metrics_observer=factory
                )
            }

    plane, _ = _plane(Tower(), metrics_options={})
    plane.enter_forward_thread()
    for admission in (1, 2):
        plane.admit([(admission, _frames(_item(7, 2)))])
        if admission == 2:
            plane.apply_cache([], [], (1, 7), [], [])
            plane.apply_cache([], [(2, 7)], None, [], [])
        plane.encode([(admission, 0)])
        assert plane.encoded()[0][1] is None
    assert calls == [("start", 0), ("admit", 1), ("encoded", 0)]


def test_metric_observer_is_not_created_when_metrics_disabled():
    def factory(**options):
        raise AssertionError("disabled metrics must not construct observers")

    class Tower(_Tower):
        def get_multimodal_encoder_specs(self):
            return {
                Modality.IMAGE: EncoderSpec(
                    self.image_encoder, make_metrics_observer=factory
                )
            }

    plane, _ = _plane(Tower())
    plane.enter_forward_thread()
    plane.admit([(1, _frames(_item(7, 2)))])
    plane.encode([(1, 0)])
    assert plane.encoded()[0][1] is None
