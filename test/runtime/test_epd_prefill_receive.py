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

"""The data plane's side of the EPD prefill receive: the receive pools'
geometry, copying landed rows onto their items as they land, rebuilding the
row shards at admission, reporting copied-out slots, and the invariant that
every handshaked item a forward scatters was received. The host's receiver
(``ts-pd``'s ``epd::receiver``) is tested in Rust; the rebuild broadcasts
are recorded instead of run, as no process group exists here.
"""

from __future__ import annotations

import gc
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

# CPU tests scheduled in runtime-1gpu because they import the full runtime;
# the copy and rebuild stream tests need the GPU.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.epd import prefill_receive, recv_pool  # noqa: E402
from tokenspeed.runtime.epd.prefill_receive import (  # noqa: E402
    EmbeddingPublisher,
    ReceivePools,
    ShardGroup,
    assert_embeddings_received,
    build_epd_receive,
    shard_rows,
)
from tokenspeed.runtime.multimodal.inputs import (  # noqa: E402
    Modality,
    MultimodalDataItem,
)
from tokenspeed.runtime.utils.env import envs  # noqa: E402

HIDDEN = 8


def _item(rows: int) -> MultimodalDataItem:
    item = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(0, rows - 1)])
    item.encode_handshake = {
        "bootstrap_host": "h",
        "bootstrap_port": 1,
        "bootstrap_room": 2,
    }
    return item


def _publisher(pools, *, num_deepstack=0, shards=None, device="cpu"):
    return EmbeddingPublisher(
        pools,
        hidden=HIDDEN,
        num_deepstack=num_deepstack,
        dtype=torch.float32,
        device=device,
        shards=shards,
        budget_bytes=None,
    )


def _land(pools, slot, rows, *, num_deepstack=0, base=0.0):
    """Write ``rows`` distinct rows into ``slot`` as an encode node would, and
    return them (and the deepstack rows)."""
    main = torch.arange(rows * HIDDEN, dtype=torch.float32).view(rows, HIDDEN) + base
    pools.rows(slot, rows, HIDDEN, torch.float32, deepstack=False).copy_(main)
    deep = None
    if num_deepstack:
        width = HIDDEN * num_deepstack
        deep = -torch.arange(rows * width, dtype=torch.float32).view(rows, width) - base
        pools.rows(slot, rows, width, torch.float32, deepstack=True).copy_(deep)
    return main, deep


def _record_broadcasts(monkeypatch):
    calls = []

    def broadcast(tensor, src=None, group=None):
        calls.append((tensor, src, group))

    monkeypatch.setattr(prefill_receive.dist, "broadcast", broadcast)
    return calls


# --- the shard geometry ---


@pytest.mark.parametrize("span", [1, 2, 3, 7, 8, 128, 129])
@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_shards_tile_the_span_in_rank_order(span, size):
    cursor = 0
    for rank in range(size):
        start, count = shard_rows(span, rank, size)
        assert start == cursor
        assert count >= 0
        cursor += count
    assert cursor == span
    counts = [shard_rows(span, rank, size)[1] for rank in range(size)]
    assert max(counts) - min(counts) <= 1


# --- the pools ---


@pytest.mark.parametrize("num_deepstack", [0, 1, 3])
@pytest.mark.parametrize("slot_bytes", [1 << 20, 1000, 4096 + 7])
def test_a_slot_holds_an_item_and_its_deepstack_rows_within_its_bytes(
    num_deepstack, slot_bytes
):
    main, deep = recv_pool.split_slot(slot_bytes, num_deepstack)
    assert main + deep <= slot_bytes
    assert deep == main * num_deepstack
    # Slot starts stay aligned for any element type.
    assert main % 256 == 0
    pools = ReceivePools(
        slots=3,
        slot_bytes=slot_bytes,
        num_deepstack=num_deepstack,
        device="cpu",
        http_rvq=False,
    )
    assert pools.buffer.numel() <= 3 * slot_bytes
    assert (pools.slot_bytes, pools.deepstack_slot_bytes) == (main, deep)
    if num_deepstack:
        assert pools.deepstack_base == pools.base + 3 * main
    else:
        assert pools.deepstack_base == 0


def test_slots_address_disjoint_bytes_of_their_pools():
    pools = ReceivePools(
        slots=2, slot_bytes=8192, num_deepstack=1, device="cpu", http_rvq=False
    )
    width = HIDDEN
    rows = pools.slot_bytes // (width * 4)
    views = [
        pools.rows(slot, rows, width, torch.float32, deepstack=deepstack)
        for deepstack in (False, True)
        for slot in range(2)
    ]
    starts = [view.data_ptr() - pools.base for view in views]
    assert starts == [0, pools.slot_bytes, 2 * pools.slot_bytes, 3 * pools.slot_bytes]
    for view, value in zip(views, range(4)):
        view.fill_(value)
    for view, value in zip(views, range(4)):
        assert torch.all(view == value)


# --- publishing ---


def test_publish_copies_each_landed_item_out_of_its_slot():
    pools = ReceivePools(
        slots=2, slot_bytes=4096, num_deepstack=0, device="cpu", http_rvq=False
    )
    publisher = _publisher(pools)
    first, second = _item(5), _item(3)
    rows_a, _ = _land(pools, 1, 5)
    rows_b, _ = _land(pools, 0, 3, base=1000.0)

    publisher.publish([([first, second], [(0, 1, 0, 5, 5), (1, 0, 0, 3, 3)])])

    assert torch.equal(first.encoded, rows_a)
    assert torch.equal(second.encoded, rows_b)
    assert first.encoded_deepstack is None
    # A copy, not a view: the slot takes the next item's rows.
    pools.buffer.zero_()
    assert torch.equal(first.encoded, rows_a)
    # Copies on the host finish at once: both slots return, once.
    assert sorted(publisher.released()) == [0, 1]
    assert publisher.released() == []


def test_publish_takes_the_deepstack_rows_from_the_same_slot():
    pools = ReceivePools(
        slots=2, slot_bytes=8192, num_deepstack=3, device="cpu", http_rvq=False
    )
    publisher = _publisher(pools, num_deepstack=3)
    item = _item(4)
    _land(pools, 0, 4, num_deepstack=3, base=500.0)
    rows, deep = _land(pools, 1, 4, num_deepstack=3)

    publisher.publish([([item], [(0, 1, 0, 4, 4)])])

    assert torch.equal(item.encoded, rows)
    assert item.encoded_deepstack.shape == (4, HIDDEN * 3)
    assert torch.equal(item.encoded_deepstack, deep)


def test_a_shard_lands_at_its_rows_and_the_ranks_rebuild_the_rest(monkeypatch):
    pools = ReceivePools(
        slots=1, slot_bytes=8192, num_deepstack=1, device="cpu", http_rvq=False
    )
    shards = ShardGroup(nccl_group="nccl", group_ranks=(7, 9))
    publisher = _publisher(pools, num_deepstack=1, shards=shards)
    calls = _record_broadcasts(monkeypatch)
    item = _item(5)
    # Rank 1 of 2 receives rows [3, 5) of the image's 5, packed at the slot's
    # start.
    start, count = shard_rows(5, 1, 2)
    assert (start, count) == (3, 2)
    rows, deep = _land(pools, 0, count, num_deepstack=1)

    publisher.publish([([item], [(0, 0, start, count, 5)])])

    assert item.encoded.shape == (5, HIDDEN)
    assert torch.equal(item.encoded[3:5], rows)
    assert torch.equal(item.encoded_deepstack[3:5], deep)
    # Publishing copies this rank's shard only; the rest is filled once the
    # replica admits the request.
    assert calls == []
    publisher.rebuild([([item], [0])])
    # Each rank's shard comes from that rank, the rows' then the deepstack
    # rows', into the published tensors.
    placed = [
        (
            tensor.data_ptr() - owner.data_ptr(),
            tensor.shape[0],
            src,
            group,
        )
        for (tensor, src, group), owner in zip(
            calls,
            [item.encoded] * 2 + [item.encoded_deepstack] * 2,
        )
    ]
    # One deepstack level: its rows are as wide as the item's.
    row = HIDDEN * 4
    assert placed == [
        (0, 3, 7, "nccl"),
        (3 * row, 2, 9, "nccl"),
        (0, 3, 7, "nccl"),
        (3 * row, 2, 9, "nccl"),
    ]
    assert publisher.released() == [0]


def test_an_empty_shard_takes_no_slot_but_joins_the_rebuild(monkeypatch):
    pools = ReceivePools(
        slots=1, slot_bytes=4096, num_deepstack=0, device="cpu", http_rvq=False
    )
    shards = ShardGroup(nccl_group="nccl", group_ranks=(0, 1, 2, 3))
    publisher = _publisher(pools, shards=shards)
    calls = _record_broadcasts(monkeypatch)
    item = _item(2)
    # Rank 3 of 4 receives nothing of a 2-row image.
    assert shard_rows(2, 3, 4) == (2, 0)

    publisher.publish([([item], [(0, None, 2, 0, 2)])])

    assert item.encoded.shape == (2, HIDDEN)
    assert calls == []
    publisher.rebuild([([item], [0])])
    assert [(tensor.shape[0], src) for tensor, src, _ in calls] == [(1, 0), (1, 1)]
    assert publisher.released() == []


def test_publish_copies_items_as_they_land_and_frees_each_slot():
    """A request's items arrive across publishes: each copy takes its own
    slot, and the receiver leases it again while the request still waits for
    the next item."""
    pools = ReceivePools(
        slots=2, slot_bytes=4096, num_deepstack=0, device="cpu", http_rvq=False
    )
    publisher = _publisher(pools)
    first, second = _item(5), _item(3)
    rows_a, _ = _land(pools, 1, 5)
    rows_b, _ = _land(pools, 0, 3, base=1000.0)

    publisher.publish([([first, second], [(0, 1, 0, 5, 5)])])
    assert torch.equal(first.encoded, rows_a)
    assert second.encoded is None
    assert publisher.released() == [1]

    publisher.publish([([first, second], [(1, 0, 0, 3, 3)])])
    assert torch.equal(second.encoded, rows_b)
    assert publisher.released() == [0]


def test_rebuild_fills_admitted_items_in_request_and_item_order(monkeypatch):
    """The rebuild's broadcasts must match across the replica: the requests
    come in admission order and their items in index order, whatever order
    the items landed in."""
    pools = ReceivePools(
        slots=2, slot_bytes=8192, num_deepstack=0, device="cpu", http_rvq=False
    )
    shards = ShardGroup(nccl_group="nccl", group_ranks=(0, 1))
    publisher = _publisher(pools, shards=shards)
    calls = _record_broadcasts(monkeypatch)
    first, second = _item(4), _item(2)
    # Rank 0 of 2 receives the first half of each image, packed at the slot's
    # start. The second image landed first.
    _land(pools, 1, 2)
    _land(pools, 0, 1)
    publisher.publish([([first, second], [(1, 0, 0, 1, 2), (0, 1, 0, 2, 4)])])
    assert calls == []

    publisher.rebuild([([first, second], [0, 1])])

    # One broadcast per item and shard, sourced from that rank.
    assert [(tensor.shape[0], src) for tensor, src, _ in calls] == [
        (2, 0),
        (2, 1),
        (1, 0),
        (1, 1),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_slot_returns_only_once_its_copy_finished():
    pools = ReceivePools(
        slots=1, slot_bytes=1 << 20, num_deepstack=0, device="cuda", http_rvq=False
    )
    publisher = _publisher(pools, device="cuda")
    item = _item(8)
    rows, _ = _land(pools, 0, 8)
    # Hold the stream behind a long kernel so the copy is still queued.
    torch.cuda.synchronize()
    torch.cuda._sleep(1 << 30)
    publisher.publish([([item], [(0, 0, 0, 8, 8)])])
    assert publisher.released() == []
    torch.cuda.synchronize()
    assert publisher.released() == [0]
    assert torch.equal(item.encoded.cpu(), rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_epd_rebuild_waits_for_an_in_flight_forward(monkeypatch):
    from test.runtime.test_rust_host import _admit_epd_request, _data_plane

    from tokenspeed.runtime.execution.device import DeviceHandle

    class Executor:
        def __init__(self) -> None:
            self.device = "cuda"
            self.default_stream = torch.cuda.default_stream()
            self.execution_stream = torch.cuda.Stream()

        def complete_pending_drafting(self) -> None:
            pass  # No drafter.

    # Mark where NCCL would start on the current stream without a second rank.
    forward_done = torch.cuda.Event(enable_timing=True)
    broadcast_started = torch.cuda.Event(enable_timing=True)

    def broadcast(tensor, src, group):
        broadcast_started.record()

    monkeypatch.setattr(prefill_receive.dist, "broadcast", broadcast)
    executor = Executor()
    shards = ShardGroup(nccl_group=None, group_ranks=(0, 1))
    plane = _data_plane(
        DeviceHandle(executor, fence_l2_transfers_before_forward=False),
        epd_publisher=_publisher(None, shards=shards, device="cuda"),
    )
    _admit_epd_request(plane)
    # This rank owns no rows of a one-row image but joins the broadcast.
    plane.epd_publish([("r1", [(0, None, 1, 0, 1)])])

    # A forward can start after the local publish and still be running at rebuild.
    with torch.cuda.stream(executor.execution_stream):
        torch.cuda._sleep(1 << 28)
        forward_done.record()
    with torch.cuda.stream(executor.default_stream):
        plane.epd_rebuild([("r1", [0])])

    forward_done.synchronize()
    broadcast_started.synchronize()
    assert forward_done.elapsed_time(broadcast_started) >= 0


# --- building the receive ---


def _server_args(mode, *, first_stage=True):
    return SimpleNamespace(
        disaggregation_mode=mode,
        enable_external_encoder=False,
        epd_embedding_budget_mib=None,
        mapping=SimpleNamespace(is_first_pp_rank=first_stage),
    )


@pytest.mark.parametrize(
    "mode, active, first_stage",
    [
        ("decode", True, True),
        ("null", True, True),
        ("encode", True, True),
        ("prefill", False, True),
        # A later pipeline stage follows the first's decisions.
        ("prefill", True, False),
    ],
)
def test_only_a_multimodal_prefill_first_stage_receives(
    monkeypatch, mode, active, first_stage
):
    """The facts callable must not fire elsewhere: reading the vision tower's
    dtype raises on a text-only model, and every text-only PD node builds
    its rank through here."""
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOTS", "2")
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOT_MB", "1")

    def facts():  # pragma: no cover — reaching this is the failure
        raise AssertionError("encoder facts read on a node that does not receive")

    server_args = _server_args(mode, first_stage=first_stage)
    receive = build_epd_receive(
        server_args,
        model_config=SimpleNamespace(is_multimodal_active=active),
        encoder_model_facts=facts,
        mapping=server_args.mapping,
        attn_tp_rank=0,
        attn_tp_size=1,
        attn_tp_cpu_group=None,
        pg_manager=None,
    )

    assert receive is None
    assert recv_pool.recv_pool_bytes(server_args, active) == 0


@pytest.mark.parametrize("slots, slot_mb", [(2, 1), (0, 1), (2, 0)])
@pytest.mark.parametrize("num_deepstack", [0, 3])
@pytest.mark.parametrize("qcp, head_tp", [(1, 1), (4, 1), (4, 4)])
def test_the_receive_builds_the_pool_the_budget_left_out(
    monkeypatch, slots, slot_mb, num_deepstack, qcp, head_tp
):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import ProcessGroupManager

    mapping = Mapping(
        rank=qcp - 1,
        world_size=qcp,
        attn_tp_size=qcp,
        attn_qcp_size=qcp,
        attn_head_tp_size=head_tp,
    )
    # There is no distributed device here. Keep real mapping, pool, builder
    # and publisher; replace only their process groups and collectives.
    pg_manager = Mock(spec=ProcessGroupManager)
    group = object()
    pg_manager.get_device_process_group.side_effect = lambda ranks: (
        group if tuple(ranks) == tuple(range(qcp)) else None
    )
    monkeypatch.setenv("TOKENSPEED_EPD_EMBEDDING_SHARD", "1")
    monkeypatch.setattr(
        prefill_receive.dist, "all_reduce", lambda *args, **kwargs: None
    )

    def broadcast(tensor, src, group):
        assert group is not None
        if tensor.numel() > 1 and src != mapping.rank:
            start, count = shard_rows(7, src, qcp)
            expected = torch.arange(7 * tensor.shape[1]).reshape(7, tensor.shape[1])
            tensor.copy_(expected[start : start + count])

    monkeypatch.setattr(prefill_receive.dist, "broadcast", broadcast)
    monkeypatch.setattr(torch.cpu, "current_stream", lambda: Mock(), raising=False)
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOTS", str(slots))
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOT_MB", str(slot_mb))
    monkeypatch.setenv("TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT", "30")
    server_args = _server_args("prefill")
    server_args.mapping = mapping
    facts = SimpleNamespace(
        device="cpu", hidden=16, num_deepstack=num_deepstack, dtype=torch.bfloat16
    )

    receive = build_epd_receive(
        server_args,
        model_config=SimpleNamespace(is_multimodal_active=True),
        encoder_model_facts=lambda: facts,
        mapping=server_args.mapping,
        attn_tp_rank=mapping.attn.tp_rank,
        attn_tp_size=mapping.attn.tp_size,
        attn_tp_cpu_group=None,
        pg_manager=pg_manager,
    )

    settings = receive.settings
    budget = recv_pool.recv_pool_bytes(server_args, True)
    pool = settings.slots * (settings.slot_bytes + settings.deepstack_slot_bytes)
    assert pool <= budget
    assert (pool > 0) == (slots > 0 and slot_mb > 0)
    if pool:
        assert settings.pool_base != 0
        assert (settings.deepstack_base != 0) == (num_deepstack > 0)
    assert settings.hidden == 16
    assert settings.num_deepstack == num_deepstack
    assert (settings.dtype, settings.element_size) == ("torch.bfloat16", 2)
    assert (settings.tp_size, settings.tp_rank, settings.shard) == (
        qcp,
        qcp - 1,
        qcp > 1,
    )
    if pool and qcp > 1:
        # QCP's head-TP width can be 1, but embedding reconstruction must
        # still gather all attention-TP ranks before the query-row split.
        item = _item(7)
        start, count = shard_rows(7, mapping.attn.tp_rank, qcp)
        pools = receive.publisher._pools
        expected = torch.arange(7 * 16).reshape(7, 16).to(torch.bfloat16)
        pools.rows(0, count, 16, torch.bfloat16, deepstack=False).copy_(
            expected[start : start + count]
        )
        if num_deepstack:
            expected_deep = (
                torch.arange(7 * 16 * num_deepstack).reshape(7, -1).to(torch.bfloat16)
            )
            pools.rows(
                0, count, 16 * num_deepstack, torch.bfloat16, deepstack=True
            ).copy_(expected_deep[start : start + count])
        receive.publisher.publish([([item], [(0, 0, start, count, 7)])])
        receive.publisher.rebuild([([item], [0])])
        assert receive.publisher.released() == [0]
        assert receive.publisher.released() == []
        pools.buffer.zero_()
        assert torch.equal(item.encoded, expected)
        if num_deepstack:
            assert torch.equal(item.encoded_deepstack, expected_deep)
    assert settings.timeout_s == 30.0


# --- the forward's check ---


def _context(*mm_items, prefix: int = 0, seq: int = 8):
    return SimpleNamespace(
        has_extend_inputs=lambda: True,
        mm_inputs=[SimpleNamespace(mm_items=list(mm_items))],
        extend_prefix_lens=[prefix],
        extend_seq_lens=[seq],
    )


def _publisher_stub():
    return _publisher(None)


def test_assert_embeddings_received_raises_on_unreceived_handshaked_item():
    with pytest.raises(RuntimeError, match="un-received"):
        assert_embeddings_received(_publisher_stub(), _context(_item(4)))


def test_assert_embeddings_received_accepts_filled_items_and_other_ranks():
    filled = _item(4)
    filled.encoded = torch.zeros(4, HIDDEN)
    plain = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(0, 3)])
    assert_embeddings_received(_publisher_stub(), _context(filled, plain))
    # A rank that does not receive: a no-op even with an un-received item.
    assert_embeddings_received(None, _context(_item(4)))


def test_assert_embeddings_received_requires_the_admission_rebuild(monkeypatch):
    """A sharded item copied out of its slot but not rebuilt holds only this
    rank's rows: the forward must fail loud instead of scattering them."""
    calls = _record_broadcasts(monkeypatch)
    shards = ShardGroup(nccl_group="nccl", group_ranks=(0, 1))
    publisher = _publisher(None, shards=shards)
    item = _item(4)
    item.encoded = torch.zeros(4, HIDDEN)
    with pytest.raises(RuntimeError, match="epd_rebuild"):
        assert_embeddings_received(publisher, _context(item))
    publisher.rebuild([([item], [0])])
    assert calls, "the rebuild broadcast ran"
    assert_embeddings_received(publisher, _context(item))


def test_the_rebuilt_marker_follows_the_encoded_tensor(monkeypatch):
    """The rebuilt marker is keyed by the encoded tensor's address, not the
    item's: an alias that still holds the tensor is marked, a replaced tensor
    is not, and the marker dies with the tensor."""
    shards = ShardGroup(nccl_group="nccl", group_ranks=(0, 1))
    publisher = _publisher(None, shards=shards)
    calls = _record_broadcasts(monkeypatch)
    item = _item(4)
    item.encoded = torch.zeros(4, HIDDEN)
    alias = _item(4)
    alias.encoded = item.encoded
    publisher.rebuild([([item], [0])])
    assert publisher.rebuilt(item)
    assert publisher.rebuilt(alias), "the marker follows the encoded tensor"
    calls.clear()  # the recorder held the tensors alive
    del item, alias
    gc.collect()
    # The marker dies with the tensor it describes.
    assert publisher._rebuilt == {}, "the rebuilt marker outlived its tensor"
    # A fresh copy out of a slot is not marked, even at a reused address.
    fresh = _item(4)
    fresh.encoded = torch.zeros(4, HIDDEN)
    assert not publisher.rebuilt(fresh)
    with pytest.raises(RuntimeError, match="epd_rebuild"):
        assert_embeddings_received(publisher, _context(fresh))


def test_assert_embeddings_received_ignores_items_an_earlier_chunk_prefilled():
    """A chunked prompt: the image's tokens [0, 3] were all prefilled by the
    first chunk, which dropped the encoding; the second chunk [8, 16)
    scatters nothing of it. An item still overlapping the chunk must hold its
    embedding."""
    assert_embeddings_received(_publisher_stub(), _context(_item(4), prefix=8, seq=8))
    straddling = _item(4)
    straddling.offsets = [(0, 3), (10, 12)]
    with pytest.raises(RuntimeError, match="un-received"):
        assert_embeddings_received(
            _publisher_stub(), _context(straddling, prefix=8, seq=8)
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize(
    "mode, external, active, expected",
    [
        ("null", True, True, 2 << 20),
        ("null", False, True, 0),
        ("null", True, False, 0),
        ("prefill", False, True, 2 << 20),
        ("decode", False, True, 0),
    ],
)
def test_external_encoder_receive_budget(monkeypatch, mode, external, active, expected):
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.utils.server_args import ServerArgs

    # The budget calculation needs no model loading or GPU initialization.
    args = ServerArgs.__new__(ServerArgs)
    args.disaggregation_mode = mode
    args.enable_external_encoder = external
    args.mapping = Mapping(rank=0, world_size=1)
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOTS", "2")
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOT_MB", "1")
    assert recv_pool.recv_pool_bytes(args, active) == expected


@pytest.mark.parametrize("slots", [2, 0])
@pytest.mark.parametrize(
    "mode, external",
    [
        ("prefill", False),
        ("null", True),
        ("null", False),
        ("decode", False),
        ("encode", False),
    ],
)
@pytest.mark.parametrize("transport", [None, "rdma", "http"])
def test_receive_pools_on_host_matches_the_receive_pools(
    monkeypatch, transport, mode, external, slots
):
    # The launcher reads it to choose how ROCm pins Host memory, before any
    # rank builds its receive. A multimodal model's first stage builds the
    # pools; the meta device stands in for the accelerator, which the pools
    # leave only for Host memory.
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.device import EncoderModelFacts
    from tokenspeed.runtime.utils.server_args import ServerArgs

    field = envs.TOKENSPEED_EPD_RVQ_TRANSPORT
    if transport is None:
        monkeypatch.delenv(field.name, raising=False)
    else:
        monkeypatch.setenv(field.name, transport)
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOTS", str(slots))
    monkeypatch.setenv("TOKENSPEED_EPD_RECV_POOL_SLOT_MB", "1")
    # An aggregated receive over RDMA names its transfer library.
    monkeypatch.setenv("TOKENSPEED_MOONCAKE_LIBRARY", "libtransfer_engine.so")
    # Only the receive's arguments; no model loads here.
    args = ServerArgs.__new__(ServerArgs)
    args.disaggregation_mode = mode
    args.enable_external_encoder = external
    args.mapping = Mapping(rank=0, world_size=1)
    facts = EncoderModelFacts(
        device="meta", hidden=16, num_deepstack=0, dtype=torch.int32
    )

    receive = build_epd_receive(
        args,
        model_config=SimpleNamespace(is_multimodal_active=True),
        encoder_model_facts=lambda: facts,
        mapping=args.mapping,
        attn_tp_rank=0,
        attn_tp_size=1,
        attn_tp_cpu_group=None,
        pg_manager=None,
    )

    pools = receive.publisher._pools if receive is not None else None
    assert recv_pool.receive_pools_on_host(mode, external) == (
        pools is not None and pools.buffer.device.type == "cpu"
    )


def test_npu_receive_publishes_rows_before_releasing_slot():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("needs an NPU")
    device = torch.device("npu", torch.npu.current_device())
    pools = ReceivePools(
        slots=1, slot_bytes=1 << 20, num_deepstack=0, device=device, http_rvq=False
    )
    publisher = _publisher(pools, device=device)
    item = _item(8)
    rows, _ = _land(pools, 0, 8)
    publisher.publish([([item], [(0, 0, 0, 8, 8)])])
    torch.npu.synchronize()
    assert publisher.released() == [0]
    assert publisher.released() == []
    assert torch.equal(item.encoded.cpu(), rows.cpu())


def test_embedding_budget_charges_all_images_and_deepstack_until_retired():
    # float32, width 8 and two deepstack levels consume 96 bytes per row.
    p = EmbeddingPublisher(
        None,
        hidden=8,
        num_deepstack=2,
        dtype=torch.float32,
        device="cpu",
        shards=None,
        budget_bytes=384,
    )
    assert p.reserve(1, [1, 2])
    assert not p.reserve(2, [2])
    assert p.reserve(3, [1])
    assert not p.reserve(4, [1])
    p.retire(2)
    assert not p.reserve(4, [1])
    p.retire(1)
    assert p.reserve(4, [1, 2])
    p.retire(1)
    assert not p.reserve(5, [1])


def test_published_embedding_alias_keeps_credit_after_request_retirement():
    publisher = EmbeddingPublisher(
        None,
        hidden=8,
        num_deepstack=0,
        dtype=torch.float32,
        device="cpu",
        shards=None,
        budget_bytes=64,
    )
    item = _item(2)
    assert publisher.reserve(1, [2])
    publisher.publish([([item], [(0, None, 0, 0, 2)])], admissions=[1])
    # detach owns the same allocation through an independent tensor object.
    alias = item.encoded.detach()
    item.encoded = None
    publisher.retire(1)
    assert not publisher.reserve(2, [2])
    del alias
    assert publisher.reserve(2, [2])


def test_projection_inherits_only_a_rebuilt_sources_proof():
    from tokenspeed.runtime.multimodal.inputs import (
        MultimodalForwardContext,
        MultimodalInputs,
    )

    publisher = _publisher(None, shards=ShardGroup(nccl_group=None, group_ranks=[]))
    item = _item(4)
    context = MultimodalForwardContext(
        [MultimodalInputs(mm_items=[item])],
        [0],
        [2],
        4,
        on_embedding_replaced=publisher.propagate_rebuild,
    )
    publisher.publish([([item], [(0, None, 0, 0, 4)])])
    projected = torch.ones((4, HIDDEN))
    with pytest.raises(RuntimeError, match="rebuilt source"):
        context.replace_received_encoding(item, projected)
    publisher.rebuild([([item], [0])])
    context.replace_received_encoding(item, projected)
    context.extend_prefix_lens = [2]
    assert_embeddings_received(publisher, context)
    item.encoded = torch.zeros_like(projected)
    with pytest.raises(RuntimeError, match="only this rank"):
        assert_embeddings_received(publisher, context)
