# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Peer-resident expert weights with composite views and two asynchronous copy slots.

The composite mapping follows TensorRT-LLM DWDP. Peer mappings are grouped by
owner so the number of access regions does not grow as layers × peers.
Owned storage is shared through fabric handles, or through POSIX file
descriptors passed over a node-local Unix socket when no IMEX channel exists.
"""

from __future__ import annotations

import os
import socket
import struct
import uuid
from collections.abc import Generator, Iterable
from contextlib import ExitStack, closing
from dataclasses import dataclass

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication._cuda.peer_copy import (
    BATCH_COPIES,
    CopyEngineWorker,
    SequenceFlags,
    build_copy_schedule,
)
from tokenspeed_kernel.ops.communication.peer_weights import (
    ExpertPartition,
    ExpertWeightShard,
)
from tokenspeed_kernel.thirdparty.cuda.dwdp import vmm
from tokenspeed_kernel.thirdparty.cuda.dwdp.layout import WeightLayout


@dataclass
class _Field:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    expert_bytes: int
    layout: WeightLayout | None
    handle: int | None
    address: int | None
    replica: torch.Tensor | None
    view_address: int | None = None


@dataclass
class _Layer:
    index: int
    slot: int
    layout: str
    fields: tuple[_Field, ...]


# Linux caps one SCM_RIGHTS message at 253 descriptors.
_FDS_PER_MESSAGE = 250
_FD_EXCHANGE_TIMEOUT_S = 300.0


def _check_peer_uid(connection: socket.socket, uid: int) -> None:
    _, peer_uid, _ = struct.unpack(
        "iII",
        connection.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII")
        ),
    )
    if peer_uid != uid:
        raise PermissionError(
            f"Peer descriptor exchange UID {peer_uid} differs from {uid}"
        )


def _send_fds(server: socket.socket, fds: list[int], peers: int, *, uid: int) -> None:
    for _ in range(peers):
        connection, _ = server.accept()
        with connection:
            connection.settimeout(_FD_EXCHANGE_TIMEOUT_S)
            _check_peer_uid(connection, uid)
            for begin in range(0, len(fds), _FDS_PER_MESSAGE):
                chunk = fds[begin : begin + _FDS_PER_MESSAGE]
                socket.send_fds(connection, [len(chunk).to_bytes(4, "little")], chunk)


def _receive_fds(address: str, count: int, *, uid: int) -> list[int]:
    received: list[int] = []
    with ExitStack() as cleanup:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(_FD_EXCHANGE_TIMEOUT_S)
            client.connect(address)
            _check_peer_uid(client, uid)
            while len(received) < count:
                _, fds, flags, _ = socket.recv_fds(client, 4, _FDS_PER_MESSAGE)
                for fd in fds:
                    cleanup.callback(os.close, fd)
                received.extend(fds)
                if flags & socket.MSG_CTRUNC:
                    raise RuntimeError("Peer descriptor message was truncated")
                if not fds:
                    raise ConnectionError("Peer closed the descriptor exchange early")
        if len(received) != count:
            raise RuntimeError("Peer sent an unexpected number of descriptors")
        cleanup.pop_all()
        return received


@dataclass
class _Slot:
    # Sequence numbers of the latest fetch into the slot and the latest reader
    # release; the GPU flags at _ready_flag/_released_flag reach them in order.
    fetched: int
    released: int
    # Copy-engine worker job that writes the slot's ready flag for ``fetched``.
    job: int
    layer: int | None
    last_reader_stream: int | None


def _ready_flag(slot: int) -> int:
    return slot


def _released_flag(slot: int) -> int:
    return 2 + slot


class CudaPeerWeightStore:
    def __init__(
        self,
        *,
        partition: ExpertPartition,
        group: dist.ProcessGroup,
        device: torch.device,
        model_identity: str,
        pool_page_bytes: int,
        copy_implementation: str,
        handle_type: str,
        copy_stream: torch.cuda.Stream | None = None,
    ) -> None:
        if handle_type not in vmm.HANDLE_TYPES:
            raise ValueError(f"Unsupported peer weight handle type: {handle_type}")
        if copy_implementation != "simple":
            raise ValueError(
                f"Unsupported peer copy implementation: {copy_implementation}"
            )
        if dist.get_backend(group) != "gloo":
            raise ValueError("Weight setup requires a CPU gloo group")
        if device.type != "cuda" or device.index is None:
            raise ValueError("Peer weights require an explicit CUDA device index")
        if device.index != torch.cuda.current_device():
            raise ValueError("Peer weights must be constructed on the current device")
        if group.rank() != partition.rank or group.size() != partition.size:
            raise ValueError("Weight ownership and process-group ranks disagree")
        self.partition = partition
        self.group = group
        self.device = device
        self.model_identity = model_identity
        self.pool_page_bytes = pool_page_bytes
        self.handle_type = handle_type
        self.granularity = vmm.granularity(device.index, handle_type=handle_type)
        if pool_page_bytes <= 0 or pool_page_bytes % self.granularity:
            raise ValueError("Staging page size must be a multiple of VMM granularity")
        self._stream = (
            torch.cuda.Stream(device=device) if copy_stream is None else copy_stream
        )
        self._published = torch.cuda.Event()
        self._published.record(torch.cuda.current_stream(device))
        self._slots = [_Slot(0, 0, 0, None, None) for _ in range(2)]
        self._flags = SequenceFlags(4, device)
        self._copy_engine = CopyEngineWorker(device, self._stream, BATCH_COPIES)
        self._layers: dict[int, _Layer] = {}
        self._views: dict[int, dict[str, torch.Tensor]] = {}
        self._owned_views: dict[int, dict[str, torch.Tensor]] = {}
        self._peer_arenas: dict[int, tuple[int, int]] = {}
        self._peer_addresses: dict[tuple[int, int, str], int] = {}
        self._slot_pages: list[int] = [0, 0]
        self._staging_pools: list[list[int]] = [[], []]
        self._cpu_backup: dict[tuple[int, str], torch.Tensor] = {}
        self._mappings: list[tuple[int, int]] = []
        self._reservations: list[tuple[int, int]] = []
        self._handles: list[int] = []
        self._physical_bytes = 0
        self._replicated_bytes = 0
        self._staging_bytes = 0
        self._reader: int | None = None
        self._reader_stream: int | None = None
        self._finalized = False
        self._released = False
        self._closed = False
        self._view_owner = object()

    @property
    def physical_bytes(self) -> int:
        return self._physical_bytes

    @property
    def staging_bytes(self) -> int:
        return self._staging_bytes

    def _allocate(self, size: int, *, shared: bool) -> int:
        handle = vmm.allocate(
            size,
            self.device.index,
            handle_type=self.handle_type if shared else None,
        )
        self._handles.append(handle)
        self._physical_bytes += size
        return handle

    def _reserve(self, size: int) -> int:
        address = vmm.reserve(size, self.granularity)
        self._reservations.append((address, size))
        return address

    def _map(self, address: int, size: int, handle: int) -> None:
        vmm.map_handle(address, size, handle)
        self._mappings.append((address, size))

    def _layout(self, expert_bytes: int, rank: int) -> WeightLayout:
        return WeightLayout.create(
            expert_bytes=expert_bytes,
            experts=self.partition.num_experts,
            first=rank * self.partition.count,
            count=self.partition.count,
            granularity=self.granularity,
            pool_page_bytes=self.pool_page_bytes,
        )

    def publish_layer(
        self, layer: int, shards: tuple[ExpertWeightShard, ...], *, layout: str
    ) -> dict[str, torch.Tensor]:
        if self._closed or self._finalized or layer in self._layers:
            raise RuntimeError(
                f"Cannot publish layer {layer} in the current store state"
            )
        if not shards or len({s.name for s in shards}) != len(shards):
            raise ValueError("A layer must contain uniquely named expert tensors")
        for shard in shards:
            value = shard.tensor
            if (
                value.ndim == 0
                or value.shape[0] != self.partition.count
                or value.device != self.device
                or not value.is_contiguous()
            ):
                raise ValueError(f"Invalid owned expert tensor {shard.name}")
        torch.cuda.current_stream(self.device).wait_event(self._published)
        fields = []
        result = {}
        for shard in shards:
            value = shard.tensor.detach()
            expert_bytes = value[0].numel() * value.element_size()
            if shard.replicate:
                fields.append(
                    _Field(
                        shard.name,
                        tuple(value.shape),
                        value.dtype,
                        expert_bytes,
                        None,
                        None,
                        None,
                        value.cpu(),
                    )
                )
                result[shard.name] = value
                continue
            geometry = self._layout(expert_bytes, self.partition.rank)
            handle = self._allocate(geometry.source_bytes, shared=True)
            address = self._reserve(geometry.source_bytes)
            self._map(address, geometry.source_bytes, handle)
            vmm.set_access(address, geometry.source_bytes, self.device.index)
            owned = vmm.tensor_view(
                address + geometry.source_offset,
                tuple(value.shape),
                value.dtype,
                self.device,
                self._view_owner,
            )
            owned.copy_(value)
            self._published.record(torch.cuda.current_stream(self.device))
            result[shard.name] = owned
            self._owned_views.setdefault(layer, {})[shard.name] = owned
            fields.append(
                _Field(
                    shard.name,
                    tuple(value.shape),
                    value.dtype,
                    expert_bytes,
                    geometry,
                    handle,
                    address,
                    None,
                )
            )
        self._layers[layer] = _Layer(
            layer, len(self._layers) % 2, layout, tuple(fields)
        )
        self._published.record(torch.cuda.current_stream(self.device))
        return result

    def _descriptors(self) -> tuple:
        return (
            self.model_identity,
            self.handle_type,
            self.partition.num_experts,
            self.partition.size,
            self.pool_page_bytes,
            self.granularity,
            tuple(
                (
                    layer.index,
                    layer.layout,
                    tuple(
                        (f.name, f.shape, str(f.dtype), f.layout is None)
                        for f in layer.fields
                    ),
                )
                for layer in self._layers.values()
            ),
        )

    def _exchange_descriptors(
        self,
        keys: list[tuple[int, str]],
        exported: dict[tuple[int, str], int],
        addresses: list[str],
        server: socket.socket,
    ) -> Generator[dict[tuple[int, str], int], None, None]:
        """Yield each owner's descriptors, valid until the iterator advances."""
        # Startup visits owners in rank order. Import one owner's handles before
        # advancing, so received FDs never accumulate across owners.
        for owner, address in enumerate(addresses):
            if owner == self.partition.rank:
                _send_fds(
                    server,
                    [exported[key] for key in keys],
                    len(addresses) - 1,
                    uid=os.geteuid(),
                )
                yield {}
            else:
                with ExitStack() as cleanup:
                    fds = _receive_fds(address, len(keys), uid=os.geteuid())
                    for fd in fds:
                        cleanup.callback(os.close, fd)
                    yield dict(zip(keys, fds, strict=True))

    def _map_peer_sources(
        self,
        handles: Iterable[dict[tuple[int, str], bytes | int]],
        *,
        reserve_arenas: bool,
    ) -> dict[tuple[int, int, str], int]:
        addresses = {}
        for peer, peer_handles in enumerate(handles):
            streamed = [
                (layer.index, f, self._layout(f.expert_bytes, peer))
                for layer in self._layers.values()
                for f in layer.fields
                if f.layout is not None
            ]
            if peer == self.partition.rank:
                for index, field, _ in streamed:
                    addresses[peer, index, field.name] = field.address
                continue
            size = sum(geometry.source_bytes for _, _, geometry in streamed)
            if not size:
                continue
            if reserve_arenas:
                arena = self._reserve(size)
                self._peer_arenas[peer] = (arena, size)
            else:
                arena, reserved_size = self._peer_arenas[peer]
                if reserved_size != size:
                    raise RuntimeError("Peer arena size changed across resume")
            offset = 0
            for index, field, geometry in streamed:
                shared = peer_handles[index, field.name]
                handle = vmm.import_handle(shared, handle_type=self.handle_type)
                self._handles.append(handle)
                self._map(arena + offset, geometry.source_bytes, handle)
                addresses[peer, index, field.name] = arena + offset
                offset += geometry.source_bytes
            # One access region per peer avoids exhausting fabric routing entries.
            vmm.set_access(arena, size, self.device.index)
        return addresses

    def _barrier(self) -> None:
        # ProcessGroupGloo inherits bound_device_id when the default NCCL group
        # was initialized with device_id=..., making dist.barrier() allocate a
        # 1-byte CUDA tensor that pins an ordinary caching-allocator segment
        # across sleep. Synchronize with a pure-CPU Gloo all-reduce instead.
        dist.all_reduce(
            torch.zeros(1, dtype=torch.int8, device="cpu"), group=self.group
        )

    def _copy_edge_intervals(self, stream: torch.cuda.Stream) -> None:
        for layer in self._layers.values():
            for field in layer.fields:
                if field.layout is None:
                    continue
                # Only boundary bytes share the owner's physical pages.
                for _, dst, src, size in self._copies(
                    layer,
                    field,
                    field.layout.edge_intervals(),
                    field.address - field.layout.page_begin,
                    self._peer_addresses,
                ):
                    vmm.copy(dst, src, size, stream)

    def _exchange_and_import_peers(
        self, *, include_replicas: bool
    ) -> list[dict] | None:
        keys = [
            (layer.index, f.name)
            for layer in self._layers.values()
            for f in layer.fields
            if f.handle is not None
        ]
        handles = {
            (layer.index, f.name): f.handle
            for layer in self._layers.values()
            for f in layer.fields
            if f.handle is not None
        }
        with ExitStack() as cleanup:
            exported = {}
            for key, handle in handles.items():
                shared = vmm.export(handle, handle_type=self.handle_type)
                if self.handle_type == "posix_fd":
                    cleanup.callback(os.close, shared)
                exported[key] = shared
            server = None
            address = None
            if self.handle_type == "posix_fd":
                # Descriptors are process-local: peers on this node receive them
                # over an abstract Unix socket bound before the address is shared.
                server = cleanup.enter_context(
                    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                )
                address = f"\0tokenspeed-dwdp-{uuid.uuid4().hex}"
                server.bind(address)
                server.listen(self.partition.size)
                server.settimeout(_FD_EXCHANGE_TIMEOUT_S)
            payload = {
                "descriptor": self._descriptors(),
                "handles": exported if self.handle_type == "fabric" else None,
                "address": address,
                "replicas": (
                    {
                        (layer.index, f.name): f.replica
                        for layer in self._layers.values()
                        for f in layer.fields
                        if f.replica is not None
                    }
                    if include_replicas
                    else None
                ),
            }
            payloads = [None] * self.partition.size
            dist.all_gather_object(payloads, payload, group=self.group)
            if any(p["descriptor"] != payload["descriptor"] for p in payloads):
                raise ValueError(
                    "Peer checkpoint, tensor layout, or ownership metadata differs"
                )
            if self.handle_type == "fabric":
                peer_handles = [p["handles"] for p in payloads]
            else:
                peer_handles = cleanup.enter_context(
                    closing(
                        self._exchange_descriptors(
                            keys, exported, [p["address"] for p in payloads], server
                        )
                    )
                )
            # Imported CUDA handles hold their own allocation references.
            self._peer_addresses = self._map_peer_sources(
                peer_handles, reserve_arenas=include_replicas
            )
            return payloads if include_replicas else None

    def _copies(
        self,
        layer: _Layer,
        field: _Field,
        intervals: tuple[tuple[int, int], ...],
        destination: int,
        peer_addresses: dict[tuple[int, int, str], int],
    ) -> list[tuple[int, int, int, int]]:
        """(peer, destination, source, bytes) copies of ``intervals`` from every peer."""
        copies = []
        for step in range(1, self.partition.size):
            peer = (self.partition.rank + step) % self.partition.size
            geometry = self._layout(field.expert_bytes, peer)
            source = peer_addresses[peer, layer.index, field.name]
            for begin, end in intervals:
                begin = max(begin, geometry.local_begin)
                end = min(end, geometry.local_end)
                if begin < end:
                    copies.append(
                        (
                            peer,
                            destination + begin,
                            source + begin - geometry.page_begin,
                            end - begin,
                        )
                    )
        return copies

    def finalize(self) -> None:
        if self._closed or self._finalized or not self._layers:
            raise RuntimeError("A nonempty unpublished store is required for finalize")
        self._published.synchronize()
        payloads = self._exchange_and_import_peers(include_replicas=True)
        assert payloads is not None
        stream = torch.cuda.current_stream(self.device)
        self._copy_edge_intervals(stream)
        stream.synchronize()
        self._barrier()
        error = None
        try:
            slot_pages = [0, 0]
            for layer in self._layers.values():
                slot_pages[layer.slot] = max(
                    slot_pages[layer.slot],
                    sum(
                        f.layout.staging_pages
                        for f in layer.fields
                        if f.layout is not None
                    ),
                )
            self._slot_pages = slot_pages
            self._staging_pools = [
                [self._allocate(self.pool_page_bytes, shared=False) for _ in range(n)]
                for n in slot_pages
            ]
            self._staging_bytes = sum(slot_pages) * self.pool_page_bytes
            for layer in self._layers.values():
                views = {}
                plan = []
                page_index = 0
                for field in layer.fields:
                    shape = (self.partition.num_experts, *field.shape[1:])
                    if field.layout is None:
                        value = torch.cat(
                            [p["replicas"][layer.index, field.name] for p in payloads]
                        ).to(self.device)
                        views[field.name] = value
                        nbytes = value.numel() * value.element_size()
                        self._physical_bytes += nbytes
                        self._replicated_bytes += nbytes
                        field.replica = None
                        continue
                    geometry = field.layout
                    address = self._reserve(geometry.virtual_bytes)
                    field.view_address = address
                    for begin, length in (
                        (0, geometry.pre_bytes),
                        (
                            geometry.pre_bytes + geometry.source_bytes,
                            geometry.post_bytes,
                        ),
                    ):
                        for offset in range(
                            begin, begin + length, self.pool_page_bytes
                        ):
                            self._map(
                                address + offset,
                                self.pool_page_bytes,
                                self._staging_pools[layer.slot][page_index],
                            )
                            page_index += 1
                    self._map(
                        address + geometry.pre_bytes,
                        geometry.source_bytes,
                        field.handle,
                    )
                    vmm.set_access(address, geometry.virtual_bytes, self.device.index)
                    pointer = address + geometry.view_offset
                    views[field.name] = vmm.tensor_view(
                        pointer, shape, field.dtype, self.device, self._view_owner
                    )
                    plan.extend(
                        self._copies(
                            layer,
                            field,
                            geometry.remote_intervals(),
                            pointer,
                            self._peer_addresses,
                        )
                    )
                self._views[layer.index] = views
                by_peer: dict[int, list[tuple[int, int, int]]] = {}
                for peer, dst, src, size in plan:
                    by_peer.setdefault(peer, []).append((dst, src, size))
                self._copy_engine.set_layer(
                    layer.index,
                    build_copy_schedule(
                        by_peer, ranks=self.partition.size, rank=self.partition.rank
                    ),
                )
            stream.synchronize()
        except Exception as exc:
            error = exc
        errors = [None] * self.partition.size
        dist.all_gather_object(
            errors,
            None if error is None else f"{type(error).__name__}: {error}",
            group=self.group,
        )
        if any(errors):
            failure = RuntimeError(f"Peer weight view finalization failed: {errors}")
            # No rank publishes success; all can close partially built views locally.
            try:
                self.close()
            except Exception as cleanup_error:
                failure.add_note(f"Peer weight cleanup failed: {cleanup_error}")
            raise failure from error
        self._finalized = True

    def _require_ready(self) -> None:
        if not self._finalized or self._released or self._closed:
            raise RuntimeError("Peer weights are not available")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Peer-weight fetches must be outside CUDA graph capture")

    def weights(self, layer: int) -> dict[str, torch.Tensor]:
        if not self._finalized or self._released or self._closed:
            raise RuntimeError("Peer weights are not available")
        return self._views[layer]

    def prefetch(self, layer: int) -> None:
        self._require_ready()
        index = self._layers[layer].slot
        slot = self._slots[index]
        if slot.layer == layer:
            return
        if (
            self._reader is not None
            and self._layers[self._reader].slot == self._layers[layer].slot
        ):
            raise RuntimeError(
                "Cannot overwrite a weight slot before releasing its reader"
            )
        slot.fetched += 1
        slot.job = self._copy_engine.fetch(
            layer,
            self._flags,
            wait_index=_released_flag(index),
            wait_value=slot.released,
            ready_index=_ready_flag(index),
            ready_value=slot.fetched,
        )
        slot.layer = layer

    def sibling(
        self, *, partition: ExpertPartition, model_identity: str
    ) -> CudaPeerWeightStore:
        """Create independent staging slots on this store's copy stream."""
        return CudaPeerWeightStore(
            partition=partition,
            group=self.group,
            device=self.device,
            model_identity=model_identity,
            pool_page_bytes=self.pool_page_bytes,
            copy_implementation="simple",
            handle_type=self.handle_type,
            copy_stream=self._stream,
        )

    def wait_prefetch_submitted(self, layer: int) -> None:
        """Wait for CPU submission, without waiting for copy completion on GPU."""
        self._require_ready()
        slot = self._slots[self._layers[layer].slot]
        if slot.layer != layer:
            raise RuntimeError(
                "Submit the layer's prefetch before ordering later copies"
            )
        self._copy_engine.wait_submitted(slot.job)

    def acquire(self, layer: int) -> None:
        self._require_ready()
        if self._reader is not None:
            raise RuntimeError("The previous weight reader must be released first")
        self.prefetch(layer)
        stream = torch.cuda.current_stream(self.device)
        index = self._layers[layer].slot
        slot = self._slots[index]
        if slot.last_reader_stream != stream.cuda_stream:
            self._flags.wait(_released_flag(index), slot.released, stream)
        # Enqueue the ready wait only after the worker enqueued its write.
        self._copy_engine.wait_submitted(slot.job)
        self._flags.wait(_ready_flag(index), slot.fetched, stream)
        self._reader = layer
        self._reader_stream = stream.cuda_stream

    def release(self, layer: int) -> None:
        self._require_ready()
        stream = torch.cuda.current_stream(self.device)
        if self._reader != layer or self._reader_stream != stream.cuda_stream:
            raise RuntimeError(
                "Release must follow the matching reader on its compute stream"
            )
        index = self._layers[layer].slot
        slot = self._slots[index]
        slot.released += 1
        self._flags.write(_released_flag(index), slot.released, stream)
        slot.last_reader_stream = stream.cuda_stream
        self._reader = None
        self._reader_stream = None

    @property
    def released(self) -> bool:
        return self._released

    def owned_weights(self, layer: int) -> dict[str, torch.Tensor]:
        if not self._finalized or self._released or self._closed:
            raise RuntimeError("Peer weights are not available")
        result = dict(self._owned_views[layer])
        first = self.partition.first
        end = first + self.partition.count
        for field in self._layers[layer].fields:
            if field.layout is None:
                result[field.name] = self._views[layer][field.name][first:end]
        return result

    def vmm_managed_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            self._views[layer.index][field.name]
            for layer in self._layers.values()
            for field in layer.fields
            if field.layout is not None and layer.index in self._views
        )

    def prepare_weight_update(self) -> None:
        if not self._finalized or self._released or self._closed:
            raise RuntimeError("Peer weights are not available")
        if self._reader is not None:
            raise RuntimeError(
                "Release the final weight reader before updating weights"
            )
        self._copy_engine.drain()
        torch.cuda.synchronize(self.device)
        self._barrier()
        for slot in self._slots:
            slot.layer = None

    def refresh_weights(self) -> None:
        if not self._finalized or self._released or self._closed:
            raise RuntimeError("Peer weights are not available")
        if self._reader is not None:
            raise RuntimeError(
                "Release the final weight reader before refreshing weights"
            )
        torch.cuda.synchronize(self.device)
        self._barrier()
        stream = torch.cuda.current_stream(self.device)
        self._copy_edge_intervals(stream)
        first = self.partition.first
        end = first + self.partition.count
        local_replicas = {
            (layer.index, field.name): self._views[layer.index][field.name][first:end]
            .detach()
            .cpu()
            for layer in self._layers.values()
            for field in layer.fields
            if field.layout is None
        }
        if local_replicas:
            gathered: list[dict[tuple[int, str], torch.Tensor] | None] = [
                None
            ] * self.partition.size
            dist.all_gather_object(gathered, local_replicas, group=self.group)
            for key in local_replicas:
                layer_idx, field_name = key
                self._views[layer_idx][field_name].copy_(
                    torch.cat([item[key] for item in gathered]).to(self.device)
                )
        stream.synchronize()
        self._barrier()
        for slot in self._slots:
            slot.layer = None

    def release_storage(self, *, backup: bool) -> None:
        if not self._finalized or self._closed:
            raise RuntimeError("Peer weights must be finalized before release")
        if self._reader is not None:
            raise RuntimeError(
                "Release the final weight reader before releasing storage"
            )
        if self._released:
            return
        self._copy_engine.drain()
        torch.cuda.synchronize(self.device)
        self._barrier()
        if backup:
            self._cpu_backup = {
                (layer.index, field.name): vmm.tensor_view(
                    field.address,
                    (field.layout.source_bytes,),
                    torch.uint8,
                    self.device,
                    self._view_owner,
                ).cpu()
                for layer in self._layers.values()
                for field in layer.fields
                if field.layout is not None
            }
        else:
            self._cpu_backup.clear()
        for address, size in reversed(self._mappings):
            vmm.unmap(address, size)
        self._mappings.clear()
        for handle in reversed(self._handles):
            vmm.release_handle(handle)
        self._handles.clear()
        self._staging_pools = [[], []]
        self._peer_addresses.clear()
        for layer in self._layers.values():
            for field in layer.fields:
                field.handle = None
        self._physical_bytes = self._replicated_bytes
        self._staging_bytes = 0
        for slot in self._slots:
            slot.layer = None
        self._released = True
        self._barrier()

    def resume_storage(self, *, backup: bool) -> None:
        if not self._finalized or self._closed:
            raise RuntimeError("Peer weights must be finalized before resume")
        if not self._released:
            return
        stream = torch.cuda.current_stream(self.device)
        for layer in self._layers.values():
            for field in layer.fields:
                if field.layout is None:
                    continue
                handle = self._allocate(field.layout.source_bytes, shared=True)
                field.handle = handle
                self._map(field.address, field.layout.source_bytes, handle)
                vmm.set_access(
                    field.address, field.layout.source_bytes, self.device.index
                )
                if backup:
                    saved = self._cpu_backup.get((layer.index, field.name))
                    if saved is None:
                        raise RuntimeError(
                            f"Missing CPU backup for peer layer {layer.index} {field.name}"
                        )
                    vmm.tensor_view(
                        field.address,
                        (field.layout.source_bytes,),
                        torch.uint8,
                        self.device,
                        self._view_owner,
                    ).copy_(saved)
        if backup:
            stream.synchronize()
        self._cpu_backup.clear()
        self._exchange_and_import_peers(include_replicas=False)
        self._staging_pools = [
            [self._allocate(self.pool_page_bytes, shared=False) for _ in range(n)]
            for n in self._slot_pages
        ]
        self._staging_bytes = sum(self._slot_pages) * self.pool_page_bytes
        for layer in self._layers.values():
            page_index = 0
            for field in layer.fields:
                if field.layout is None:
                    continue
                geometry = field.layout
                address = field.view_address
                for begin, length in (
                    (0, geometry.pre_bytes),
                    (geometry.pre_bytes + geometry.source_bytes, geometry.post_bytes),
                ):
                    for offset in range(begin, begin + length, self.pool_page_bytes):
                        self._map(
                            address + offset,
                            self.pool_page_bytes,
                            self._staging_pools[layer.slot][page_index],
                        )
                        page_index += 1
                self._map(
                    address + geometry.pre_bytes, geometry.source_bytes, field.handle
                )
                vmm.set_access(address, geometry.virtual_bytes, self.device.index)
        if backup:
            self._copy_edge_intervals(stream)
        self._flags.values.zero_()
        stream.synchronize()
        for slot in self._slots:
            slot.fetched = 0
            slot.released = 0
            slot.job = 0
            slot.layer = None
            slot.last_reader_stream = None
        self._released = False
        self._barrier()

    def close(self) -> None:
        if self._closed:
            return
        if self._reader is not None:
            raise RuntimeError(
                "Release the final weight reader before closing the store"
            )
        self._published.synchronize()
        self._copy_engine.close()
        # Readers release on their own streams through device flags.
        torch.cuda.synchronize(self.device)
        if self._finalized:
            self._barrier()
        self._views.clear()
        self._owned_views.clear()
        self._cpu_backup.clear()
        for address, size in reversed(self._mappings):
            vmm.unmap(address, size)
        self._mappings.clear()
        for address, size in reversed(self._reservations):
            vmm.free_address(address, size)
        self._reservations.clear()
        for handle in reversed(self._handles):
            vmm.release_handle(handle)
        self._handles.clear()
        self._closed = True
