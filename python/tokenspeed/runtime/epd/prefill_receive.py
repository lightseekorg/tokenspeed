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

"""EPD, a multimodal prefill node's first stage: the device side of receiving
each item's embedding from an encode node.

The host's embedding receiver (``ts-pd``'s ``epd::receiver``) contacts the
encode ranks, leases each item a slot of the receive pools, tells the encode
rank where to write, and agrees with the replica when a request's embeddings
all landed. Items are handed over as they land, so a request may carry more
items than a pool has slots: Python owns the pools' memory and three
data-plane steps:

* publish, on the forward thread: copy each landed item's rows out of its
  slot onto the item (``item.encoded`` and ``item.encoded_deepstack``), which
  the prefill ``VisionEmbedder`` takes in place of running the vision tower.
  Items arrive across calls as they land, before any forward of the request.
* rebuild, on the forward thread once the replica admits a request, before
  any forward of it: with row sharding each attention-TP rank received only
  its share of an image's rows (``shard_rows``); the ranks rebuild the rest
  with broadcasts, issued in item order on every rank, like the model's
  collectives.
* release, on the control thread: the slots whose copies finished, which the
  receiver leases again.
"""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import StorageWeakRef

from tokenspeed.runtime.epd.recv_pool import (
    RVQ_HTTP_MAX_SHARD_BYTES,
    is_epd_receive_node,
    recv_pool_geometry,
    split_slot,
    use_http_rvq,
)
from tokenspeed.runtime.multimodal.inputs import MultimodalDataItem
from tokenspeed.runtime.pd.host_peer import (
    PeerSettings,
    enable_mooncake_ipv6_for_host,
    mooncake_library,
    mooncake_protocol,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.network import get_local_ip_by_remote

logger = logging.getLogger(__name__)

# One landed item, as the host hands it over: the item's index among the
# request's multimodal items, the slot holding its rows (None for an empty
# shard), the first of the image's rows this rank received, how many, and the
# image's rows. Row sharding is a rank-wide setting, not a per-item one, so
# the rebuild decides from this publisher's shard group rather than the item.
LandedItem = tuple[int, int | None, int, int, int]


def shard_rows(span: int, shard_rank: int, shard_size: int) -> tuple[int, int]:
    """A balanced contiguous row shard of ``span`` rows over ``shard_size``
    ranks: this rank's ``(row_start, row_count)``. The first
    ``span % shard_size`` ranks get one extra row; the shards tile
    ``[0, span)`` in rank order. The host's receiver asks the encode rank for
    the same shard (``ts-pd``'s ``epd::shard_rows``). ``row_count`` may be 0
    when ``span < shard_size``."""
    base, rem = divmod(span, shard_size)
    start = shard_rank * base + min(shard_rank, rem)
    count = base + (1 if shard_rank < rem else 0)
    return start, count


@dataclass(frozen=True)
class EpdReceiveSettings:
    """What the host starts its embedding receiver from (``ts-host``'s
    ``receiver_config``).

    Attributes:
        slots: Receive slots; 0 when the pool is disabled, which fails every
            item.
        slot_bytes: Bytes of one slot of the rows' pool.
        pool_base: The rows' pool's address.
        deepstack_slot_bytes: Bytes of one slot of the deepstack rows' pool;
            0 for a model without deepstack.
        deepstack_base: The deepstack rows' pool's address; 0 without one.
        tp_size: The attention-TP size.
        tp_rank: This rank's attention-TP rank.
        hidden: Elements per embedding row.
        num_deepstack: Deepstack levels per row, 0 for a model without
            deepstack.
        dtype: The rows' dtype as the encode node checks it
            (``str(torch.dtype)``).
        element_size: Bytes per element.
        shard: Each rank receives only its share of an image's rows.
        timeout_s: How long a request may wait for its embeddings
            (``TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT``).
    """

    slots: int
    slot_bytes: int
    pool_base: int
    deepstack_slot_bytes: int
    deepstack_base: int
    tp_size: int
    tp_rank: int
    hidden: int
    num_deepstack: int
    dtype: str
    element_size: int
    shard: bool
    timeout_s: float
    # Aggregated receivers own transport; PD receivers share the KV peer.
    transport: PeerSettings | None = None
    http_host: str | None = None


class ReceivePools:
    """The receive pools, one device buffer: an item's rows land in a slot of
    the rows' pool and, for a model with deepstack, its deepstack rows in the
    same slot of the deepstack pool, which follows it.

    The buffer lives as long as the process, and the host registers it with
    its transfer engine once: a buffer registered per request would recycle
    addresses under new keys while the encode node still holds the old ones.
    """

    def __init__(
        self,
        *,
        slots: int,
        slot_bytes: int,
        num_deepstack: int,
        device: Any,
        http_rvq: bool,
    ) -> None:
        self.slots = slots
        self.slot_bytes, self.deepstack_slot_bytes = split_slot(
            slot_bytes, num_deepstack
        )
        self.http_rvq = http_rvq
        self.buffer = torch.empty(
            slots * (self.slot_bytes + self.deepstack_slot_bytes),
            dtype=torch.uint8,
            device="cpu" if http_rvq else device,
            pin_memory=http_rvq and torch.device(device).type in ("cuda", "npu"),
        )

    def write_http(self, slot: int, body: bytes, required: int) -> None:
        """Copy a validated body into the host slot used for asynchronous H2D."""
        if not self.http_rvq or len(body) != required or required > self.slot_bytes:
            raise ValueError("Invalid RVQ HTTP receive body")
        start = slot * self.slot_bytes
        tensor = torch.frombuffer(bytearray(body), dtype=torch.uint8)
        self.buffer[start : start + required].copy_(tensor)

    @property
    def base(self) -> int:
        return self.buffer.data_ptr()

    @property
    def deepstack_base(self) -> int:
        return (
            self.base + self.slots * self.slot_bytes if self.deepstack_slot_bytes else 0
        )

    def rows(
        self, slot: int, count: int, width: int, dtype: torch.dtype, *, deepstack: bool
    ) -> torch.Tensor:
        """The ``count`` rows of ``width`` elements at the start of ``slot``
        of the rows' or the deepstack pool."""
        if deepstack:
            start = self.slots * self.slot_bytes + slot * self.deepstack_slot_bytes
        else:
            start = slot * self.slot_bytes
        nbytes = count * width * dtype.itemsize
        return self.buffer[start : start + nbytes].view(dtype).view(count, width)


class ShardGroup:
    """The attention-TP ranks that rebuild an image from their row shards."""

    def __init__(self, *, nccl_group: Any, group_ranks: Sequence[int]) -> None:
        self.nccl_group = nccl_group
        # Global ranks, which ``dist.broadcast`` names its source by.
        self.group_ranks = tuple(group_ranks)

    def rebuild(self, embedding: torch.Tensor) -> None:
        """Fill every rank's shard of ``embedding``'s rows from that rank."""
        size = len(self.group_ranks)
        for rank, src in enumerate(self.group_ranks):
            start, count = shard_rows(embedding.shape[0], rank, size)
            if count:
                dist.broadcast(
                    embedding[start : start + count], src=src, group=self.nccl_group
                )


@dataclass
class EmbeddingReservation:
    size: int
    # A detached tensor can retain the allocation after the published tensor dies.
    storages: list[StorageWeakRef]


class EmbeddingPublisher:
    """The data plane's side of the receive: publishing landed rows onto
    their items, and reporting the slots whose rows were copied out."""

    _signal_emitter: Any = None

    def __init__(
        self,
        pools: ReceivePools | None,
        *,
        hidden: int,
        num_deepstack: int,
        dtype: torch.dtype,
        device: Any,
        shards: ShardGroup | None,
        budget_bytes: int | None,
    ) -> None:
        self._pools = pools
        self._hidden = hidden
        self._num_deepstack = num_deepstack
        self._dtype = dtype
        self._device = torch.device(device)
        self._shards = shards
        self._budget_bytes = budget_bytes
        self._reserved: dict[int, EmbeddingReservation] = {}
        self._retired: list[tuple[EmbeddingReservation, list[Any]]] = []
        self._charged_bytes = 0
        # (the event after a publish's copies, their slots), in publish
        # order: appended by the forward thread, read by the control thread.
        self._copies: list[tuple[Any | None, list[int]]] = []
        # Items whose other ranks' shards were rebuilt: their encoded
        # tensor's address, with a weak reference so an address reused after
        # the item died does not inherit the marker. The forward's invariant
        # checks that the admission-time rebuild ran.
        self._rebuilt: dict[int, Any] = {}
        self._signal_emitter: Any = None
        self._lock = threading.Lock()

    def reserve(self, admission: int, rows: Sequence[int]) -> bool:
        """Charge the full request, including empty local shards and deepstack."""
        if self._budget_bytes is None:
            raise RuntimeError("EPD admission requires a configured embedding budget")
        if any(count <= 0 for count in rows):
            return False
        size = (
            sum(rows) * self._hidden * self._dtype.itemsize * (1 + self._num_deepstack)
        )
        with self._lock:
            remaining = []
            for charge, fences in self._retired:
                if all(fence.query() for fence in fences) and all(
                    storage.expired() for storage in charge.storages
                ):
                    self._charged_bytes -= charge.size
                else:
                    remaining.append((charge, fences))
            self._retired = remaining
            if (
                admission in self._reserved
                or self._charged_bytes + size > self._budget_bytes
            ):
                return False
            self._reserved[admission] = EmbeddingReservation(size, [])
            self._charged_bytes += size
            return True

    def rollback(self, admission: int) -> None:
        """Return credit for a replica veto before the first write is advertised."""
        with self._lock:
            charge = self._reserved.pop(admission)
            assert not charge.storages
            self._charged_bytes -= charge.size

    def retire(
        self, admission: int, read_fence: Callable[[], Any] | None = None
    ) -> None:
        """Fence both copy-out and model reads before credit can be reused."""
        with self._lock:
            charge = self._reserved.pop(admission, None)
            if charge is None:
                return
            fences = []
            if charge.storages and self._device.type in ("cuda", "npu"):
                copied = torch.get_device_module(self._device.type).Event()
                copied.record()
                if read_fence is None:
                    raise RuntimeError(
                        "device embedding retirement requires an execution fence"
                    )
                fences = [copied, read_fence()]
            self._retired.append((charge, fences))

    def publish(
        self,
        landed: Sequence[tuple[Sequence[MultimodalDataItem], Sequence[LandedItem]]],
        admissions: Sequence[int] | None = None,
        rvq_bytes: Sequence[Sequence[bytes | None]] | None = None,
    ) -> None:
        """Copy each landed item's rows out of its slot onto it: ``landed``
        holds one request's multimodal items and the items that landed since
        the previous call; it is empty on a rank that landed nothing in a
        round where another rank did. Each item's slot returns to the
        receiver once this copy finished. A sharded item holds only this
        rank's rows until ``rebuild`` fills the rest."""
        slots = []
        for batch, (items, landed_items) in enumerate(landed):
            charge = None
            if self._budget_bytes is not None:
                if admissions is None:
                    raise RuntimeError(
                        "EPD publication requires an embedding reservation"
                    )
                with self._lock:
                    charge = self._reserved[admissions[batch]]
            for position, (index, slot, row_start, row_count, rows) in enumerate(
                landed_items
            ):
                item = items[index]
                if slot is not None and self._pools.http_rvq:
                    if (
                        rvq_bytes is None
                        or (body := rvq_bytes[batch][position]) is None
                    ):
                        raise RuntimeError("a landed RVQ HTTP slot is missing its body")
                    self._pools.write_http(
                        slot, body, row_count * self._hidden * self._dtype.itemsize
                    )
                item.encoded = self._take(
                    slot, row_start, row_count, rows, self._hidden, deepstack=False
                )
                item.encoded_deepstack = (
                    self._take(
                        slot,
                        row_start,
                        row_count,
                        rows,
                        self._hidden * self._num_deepstack,
                        deepstack=True,
                    )
                    if self._num_deepstack
                    else None
                )
                if charge is not None:
                    charge.storages.append(
                        StorageWeakRef(item.encoded.untyped_storage())
                    )
                    if item.encoded_deepstack is not None:
                        charge.storages.append(
                            StorageWeakRef(item.encoded_deepstack.untyped_storage())
                        )
                if slot is not None:
                    slots.append(slot)
        if slots:
            if self._signal_emitter is not None:
                if self._device.type in ("cuda", "npu"):
                    cur = torch.get_device_module(self._device.type).current_stream()
                    self._signal_emitter.emit_epd_release(slots, stream=cur)
                else:
                    self._signal_emitter.emit_epd_release(slots, immediate=True)
            else:
                event = None
                if self._device.type in ("cuda", "npu"):
                    event = torch.get_device_module(self._device.type).Event()
                    event.record()
                with self._lock:
                    self._copies.append((event, slots))

    def rebuild(
        self,
        requests: Sequence[tuple[Sequence[MultimodalDataItem], Sequence[int]]],
    ) -> None:
        """Fill each admitted request's sharded items' other rows from the
        ranks that received them: ``requests`` holds one request's
        multimodal items and its received items' indices. The requests come
        in admission order, their items in index order, and every rank of
        the replica makes the same calls in the same order, so the rebuild's
        broadcasts match."""
        if self._shards is None:
            return
        for items, indices in requests:
            for index in indices:
                item = items[index]
                self._shards.rebuild(item.encoded)
                if item.encoded_deepstack is not None:
                    self._shards.rebuild(item.encoded_deepstack)
                self._mark_rebuilt(item.encoded)

    def _mark_rebuilt(self, tensor: torch.Tensor) -> None:
        key = id(tensor)
        self._rebuilt[key] = weakref.ref(
            tensor, lambda _ref, key=key: self._rebuilt.pop(key, None)
        )

    def propagate_rebuild(
        self, item: MultimodalDataItem, derived: torch.Tensor
    ) -> None:
        """A local model projection inherits only a complete source's proof."""
        if self._shards is not None and item.encode_handshake is not None:
            if not self.rebuilt(item):
                raise RuntimeError("EPD projection requires a rebuilt source tensor")
            self._mark_rebuilt(derived)

    def rebuilt(self, item: MultimodalDataItem) -> bool:
        """Whether ``item``'s other ranks' shards were rebuilt; always true
        when this rank receives no shard. The marker follows the encoded
        tensor's lifetime, so an item that reuses a freed address is not
        mistaken for a rebuilt one. It keys that tensor's identity: model
        projections use ``propagate_rebuild`` before replacing that tensor."""
        if self._shards is None:
            return True
        tensor = item.encoded
        if tensor is None:
            return False
        ref = self._rebuilt.get(id(tensor))
        return ref is not None and ref() is tensor

    def _take(
        self,
        slot: int | None,
        row_start: int,
        row_count: int,
        rows: int,
        width: int,
        *,
        deepstack: bool,
    ) -> torch.Tensor:
        """A copy of an item's ``rows`` rows with the landed ones in place;
        a shard's other rows are left for the rebuild."""
        embedding = torch.empty((rows, width), dtype=self._dtype, device=self._device)
        if slot is not None:
            embedding[row_start : row_start + row_count].copy_(
                self._pools.rows(
                    slot, row_count, width, self._dtype, deepstack=deepstack
                ),
                non_blocking=self._pools.http_rvq,
            )
        return embedding

    def set_signal_emitter(self, emitter) -> None:
        self._signal_emitter = emitter

    def released(self) -> list[int]:
        """The slots whose rows ``publish`` finished copying out, once each."""
        done = []
        with self._lock:
            pending = []
            for event, slots in self._copies:
                if event is None or event.query():
                    done.extend(slots)
                else:
                    pending.append((event, slots))
            self._copies = pending
        return done


@dataclass(frozen=True)
class EpdReceive:
    """An EPD prefill node's first stage's receive: the host's receiver
    settings and the data plane's publisher."""

    settings: EpdReceiveSettings
    publisher: EmbeddingPublisher


def _agreed_shard_flag(attn_tp_size: int, attn_tp_cpu_group: Any) -> bool:
    """``TOKENSPEED_EPD_EMBEDDING_SHARD``, checked equal on every attention-TP
    rank: torn across ranks (set on one node of a multi-node prefill), the
    ranks would disagree on which rows they ask for and on the rebuild
    collectives."""
    if attn_tp_size <= 1:
        return False
    flag = bool(envs.TOKENSPEED_EPD_EMBEDDING_SHARD.get())
    agreed = torch.tensor([int(flag), -int(flag)], dtype=torch.int32)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=attn_tp_cpu_group)
    if agreed[0].item() != -agreed[1].item():
        raise RuntimeError(
            "TOKENSPEED_EPD_EMBEDDING_SHARD differs across attn-TP ranks; "
            "set it identically on every node of the prefill engine"
        )
    return flag


def build_epd_receive(
    server_args,
    *,
    model_config,
    encoder_model_facts: Callable[[], Any],
    mapping,
    attn_tp_rank: int,
    attn_tp_size: int,
    attn_tp_cpu_group: Any,
    pg_manager,
) -> EpdReceive | None:
    """The receive of a multimodal prefill node's first stage, None elsewhere
    (a later pipeline stage receives nothing and follows the first's
    decisions). Allocates the receive pools, which the cache budget left out
    (``recv_pool_bytes``)."""
    if not is_epd_receive_node(server_args, model_config.is_multimodal_active):
        return None
    # Resolved only past the gate: reading the vision tower's dtype raises on
    # a text-only model, and every text-only PD node calls this.
    facts = encoder_model_facts()
    http_rvq = use_http_rvq()
    if http_rvq and (facts.dtype != torch.int32 or facts.num_deepstack):
        raise ValueError("HTTP EPD requires int32 RVQ without deepstack")
    shards = None
    if _agreed_shard_flag(attn_tp_size, attn_tp_cpu_group):
        shards = ShardGroup(
            nccl_group=pg_manager.get_device_process_group(mapping.attn.tp_group),
            group_ranks=mapping.attn.tp_group,
        )
        # Device collectives initialize on first use: warm the communicator now, so
        # the first request does not pay for it and a broken group fails the
        # boot instead of a request.
        warmup = torch.zeros(1, device=facts.device)
        dist.broadcast(warmup, src=shards.group_ranks[0], group=shards.nccl_group)
        torch.get_device_module(
            torch.device(facts.device).type
        ).current_stream().synchronize()
        logger.info(f"EPD embedding row sharding over {attn_tp_size} attn-TP ranks")
    slots, slot_mb = recv_pool_geometry()
    slot_bytes = slot_mb << 20
    if http_rvq:
        slot_bytes = min(slot_bytes, RVQ_HTTP_MAX_SHARD_BYTES)
    pools = None
    if slots:
        pools = ReceivePools(
            slots=slots,
            slot_bytes=slot_bytes,
            num_deepstack=facts.num_deepstack,
            device=facts.device,
            http_rvq=http_rvq,
        )
        logger.info(
            f"EPD receive pool: {slots} slots x {slot_bytes} B "
            f"({pools.slot_bytes} B rows, {pools.deepstack_slot_bytes} B deepstack)"
        )
    transport = None
    if server_args.disaggregation_mode == "null" and not http_rvq:
        local_ip = get_local_ip_by_remote()
        enable_mooncake_ipv6_for_host(local_ip)
        transport = PeerSettings(
            library=mooncake_library(),
            protocol=mooncake_protocol(),
            local_ip=local_ip,
            ib_device=server_args.disaggregation_ib_device or "",
            engine_rank=mapping.rank,
            regions=(),
        )
    settings = EpdReceiveSettings(
        transport=transport,
        http_host=get_local_ip_by_remote() if http_rvq else None,
        slots=slots,
        slot_bytes=pools.slot_bytes if pools is not None else 0,
        pool_base=pools.base if pools is not None and not http_rvq else 0,
        deepstack_slot_bytes=pools.deepstack_slot_bytes if pools is not None else 0,
        deepstack_base=pools.deepstack_base if pools is not None else 0,
        tp_size=attn_tp_size,
        tp_rank=attn_tp_rank,
        hidden=facts.hidden,
        num_deepstack=facts.num_deepstack,
        dtype=str(facts.dtype),
        element_size=facts.dtype.itemsize,
        shard=shards is not None,
        timeout_s=float(envs.TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT.get()),
    )
    publisher = EmbeddingPublisher(
        pools,
        hidden=facts.hidden,
        num_deepstack=facts.num_deepstack,
        dtype=facts.dtype,
        device=facts.device,
        shards=shards,
        budget_bytes=(
            (server_args.epd_embedding_budget_mib << 20)
            if server_args.epd_embedding_budget_mib is not None
            else None
        ),
    )
    return EpdReceive(settings=settings, publisher=publisher)


def assert_embeddings_received(
    publisher: EmbeddingPublisher | None, multimodal_context
) -> None:
    """EPD invariant: every handshaked item a forward scatters holds the rows
    published for it (this rank's shard, possibly an empty one), i.e. was
    handed over before the request was scheduled, and, when this rank
    receives shards, that the admission-time ``EmbeddingPublisher.rebuild``
    filled the other ranks' rows. An item that fails either leaked past the
    receive: fail loud instead of running the tower or scattering shard-only
    rows. An item whose tokens an earlier chunk prefilled no
    longer holds its encoding (the embedder drops it once nothing reads it)
    and is not scattered again, so only items overlapping this chunk count. A
    no-op off an EPD prefill node's first stage.
    """
    if (
        publisher is None
        or multimodal_context is None
        or not multimodal_context.has_extend_inputs()
    ):
        return
    for row, mm in enumerate(multimodal_context.mm_inputs):
        if mm is None or row >= len(multimodal_context.extend_seq_lens):
            continue
        chunk_start = multimodal_context.extend_prefix_lens[row]
        chunk_end = chunk_start + multimodal_context.extend_seq_lens[row]
        # The handshaked items this chunk scatters, in item order.
        chunk_items = [
            (index, item)
            for index, item in enumerate(mm.mm_items)
            if item.encode_handshake is not None
            and any(
                start < chunk_end and chunk_start <= end
                for start, end in item.offsets or ()
            )
        ]
        missing = [index for index, item in chunk_items if item.encoded is None]
        if missing:
            raise RuntimeError(
                f"EPD: handshaked items {missing} reached the prefill forward "
                "un-received; their embeddings must land before the request "
                "is scheduled"
            )
        unrebuilt = [
            index
            for index, item in chunk_items
            if item.encoded is not None and not publisher.rebuilt(item)
        ]
        if unrebuilt:
            raise RuntimeError(
                f"EPD: handshaked items {unrebuilt} reached the prefill forward "
                "with only this rank's shard; epd_rebuild must run at admission "
                "before the request's first forward"
            )
