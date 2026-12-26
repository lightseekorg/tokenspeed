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

"""Host-transfer machinery under the compact Host cache executor.

``HostCacheExecutor`` (``cache/l2/executor.py``) moves whole CacheBlocks
between the Device arena and two compact pinned Host buffers -- the L2 prefix
tier and the retraction snapshot pool -- with ``transfer_cache_blocks``. The
machinery that is indifferent to which buffer a copy targets lives here: the
transfer streams, the static field geometry derived from a transfer layout
and one Host buffer, the staging lane that owns one workspace's pinned
metadata tables and its retirement event, the D2H/H2D launch discipline, and
the completion queue the control plane polls. Tier-specific behaviour -- L3
backups and layerwise load fences for L2, the slot-state image for the pool
-- stays in the executor.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import psutil
import torch
from tokenspeed_kernel.ops.kvcache.host_transfer import (
    BlockTransferBatch,
    HostTransferGeometry,
    HostTransferWorkspace,
    StagingBuffer,
    build_host_transfer_geometry,
    transfer_cache_blocks,
)

from tokenspeed.runtime.utils import get_device_module
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

device_module = get_device_module()


def load_stream_priority() -> int | None:
    """The highest stream priority the device offers, or None when unknown.

    H2D loads run at it so a restore is not starved by the forwards.
    """
    priority_range = getattr(device_module.Stream, "priority_range", None)
    if priority_range is None:
        return None
    try:
        _, load_priority = priority_range()
    except (RuntimeError, TypeError):
        return None
    return load_priority


def new_cache_stream(priority: int | None):
    """A dedicated transfer stream, at ``priority`` when the device supports it."""
    if priority is None:
        return device_module.Stream()
    try:
        return device_module.Stream(priority=priority)
    except (RuntimeError, TypeError):
        return device_module.Stream()


_PROC_SELF_CGROUP = Path("/proc/self/cgroup")
_PROC_SELF_MOUNTINFO = Path("/proc/self/mountinfo")
# A cgroup v1 without a limit reports a value near 2**63 instead of "max".
_CGROUP_V1_UNLIMITED = 1 << 62
# Per cgroup version: the limit files (the tightest applies), the usage file,
# and the memory.stat keys of reclaimable file-backed pages. v1's total_
# counters include descendants, like its usage_in_bytes.
_CGROUP_MEMORY_FILES = {
    "v2": (
        ("memory.max", "memory.high"),
        "memory.current",
        ("active_file", "inactive_file"),
    ),
    "v1": (
        ("memory.limit_in_bytes",),
        "memory.usage_in_bytes",
        ("total_active_file", "total_inactive_file"),
    ),
}


def _read_cgroup_int(path: Path) -> int | None:
    """An integer cgroup file, or None if it is missing or says "max"."""
    try:
        value = path.read_text().strip()
    except OSError:
        return None
    return None if value == "max" else int(value)


def _cgroup_page_cache(directory: Path, keys: tuple[str, ...]) -> int:
    """File-backed pages charged to the cgroup, which the kernel can reclaim."""
    try:
        lines = (directory / "memory.stat").read_text().splitlines()
    except OSError:
        return 0
    stat = dict(line.split() for line in lines)
    return sum(int(stat.get(key, 0)) for key in keys)


def _mountinfo_path(field: str) -> str:
    """A mountinfo path field, with its octal escapes (``\\040``) decoded."""
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field)


def _memory_cgroup_dirs() -> list[tuple[str, Path, Path]]:
    """This process's memory cgroup directories, one per mounted version.

    Each entry is ``(version, directory, mount)``. ``/proc/self/cgroup``
    names the process's cgroup relative to the hierarchy root, and each
    mountinfo entry says which subtree of that hierarchy is mounted where:
    in a container the mount usually is the container's own cgroup, and
    under a cgroup namespace the process's path is relative to it.
    """
    try:
        cgroup_lines = _PROC_SELF_CGROUP.read_text().splitlines()
        mount_lines = _PROC_SELF_MOUNTINFO.read_text().splitlines()
    except OSError:
        return []
    paths = {}
    for line in cgroup_lines:
        _, controllers, path = line.split(":", 2)
        if not controllers:
            paths["v2"] = PurePosixPath(path)
        elif "memory" in controllers.split(","):
            paths["v1"] = PurePosixPath(path)

    dirs = []
    for line in mount_lines:
        fields, _, fs_fields = line.partition(" - ")
        fs_type, _, super_options = (fs_fields.split() + ["", "", ""])[:3]
        if fs_type == "cgroup2":
            version = "v2"
        elif fs_type == "cgroup" and "memory" in super_options.split(","):
            version = "v1"
        else:
            continue
        if version not in paths:
            continue
        mount_root = PurePosixPath(_mountinfo_path(fields.split()[3]))
        mount = Path(_mountinfo_path(fields.split()[4]))
        path = paths[version]
        if path.is_relative_to(mount_root):
            relative = path.relative_to(mount_root)
        elif mount_root != PurePosixPath("/"):
            # Under a cgroup namespace the path is relative to the mount.
            relative = path.relative_to("/")
        else:
            continue
        directory = mount / relative
        if ".." not in relative.parts and directory.is_dir():
            dirs.append((version, directory, mount))
    return dirs


def cgroup_memory_headroom() -> tuple[int, str] | None:
    """Memory this process's cgroups still allow, and the cgroup that binds.

    Takes the tightest limit over this process's memory cgroup and its
    ancestors up to the mount (a container, a Slurm job and its step can
    each set one), on every cgroup version mounted. Usage counts reclaimable
    page cache as free, as ``MemAvailable`` does: right after an earlier run
    the cache alone can fill most of the limit.

    Returns:
        ``(headroom_bytes, source)``, or None when no memory cgroup limit
        applies (bare metal, or no limit set).
    """
    tightest: tuple[int, str] | None = None
    for version, directory, mount in _memory_cgroup_dirs():
        limit_names, usage_name, cache_keys = _CGROUP_MEMORY_FILES[version]
        while True:
            limits = [_read_cgroup_int(directory / name) for name in limit_names]
            limits = [value for value in limits if value is not None]
            usage = _read_cgroup_int(directory / usage_name)
            if limits and min(limits) < _CGROUP_V1_UNLIMITED and usage is not None:
                usage = max(0, usage - _cgroup_page_cache(directory, cache_keys))
                headroom = max(0, min(limits) - usage)
                if tightest is None or headroom < tightest[0]:
                    tightest = (headroom, f"cgroup {version} {directory}")
            if directory == mount or directory.parent == directory:
                break
            directory = directory.parent
    return tightest


def host_memory_share(*, nprocs_per_node: int, headroom_bytes: int) -> tuple[int, str]:
    """This rank's share of the Host memory its node has available now.

    Every rank of a node pins its Host buffers at the same point of startup,
    so one rank may take only an equal share of what the node has available,
    and each keeps its own headroom. What is available is the smaller of the
    host's free memory and what this process's memory cgroup still allows:
    inside a container or a Slurm step, psutil reports the whole host.

    Args:
        nprocs_per_node: The ranks running on this node.
        headroom_bytes: Host memory each rank leaves available.

    Returns:
        ``(share_bytes, source)``, where ``source`` names where the available
        memory was read from, for the sizing log.
    """
    available, source = psutil.virtual_memory().available, "host (psutil)"
    cgroup = cgroup_memory_headroom()
    if cgroup is not None and cgroup[0] < available:
        available, source = cgroup
    return available // nprocs_per_node - headroom_bytes, source


def _pinned_rounding_limit_bytes() -> int | None:
    if device_module.__name__ in {"torch_npu.npu", "torch.npu"}:
        getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
        if getter is None:
            return None
        config = getter().replace(" ", "")
        if "pin_memory_expandable_segments:False" not in config.split(","):
            return None
        limits_mb = re.findall(
            r"(?:^|,)pinned_max_(?:round_threshold|cached_size)_mb:(\d+)(?=,|$)",
            config,
        )
        return min((int(mb) * 1024**2 for mb in limits_mb), default=None)
    if device_module.__name__ != "torch.cuda" or (
        torch.version.cuda is None and torch.version.hip is None
    ):
        return None
    # Read effective settings, including changes made after Torch initialization.
    try:
        settings = device_module.memory._snapshot().get("allocator_settings", {})
    except RuntimeError:
        # Non-native device allocators may not provide memory snapshots.
        return None
    limits = [
        int(settings.get(name, -1))
        for name in ("max_round_threshold", "max_cached_size")
    ]
    return min((limit for limit in limits if limit >= 0), default=None)


def pinned_host_bytes(nbytes: int) -> int:
    """Conservatively estimate the configured pinned-buffer reservation."""
    if nbytes <= 0:
        return 0
    limit = _pinned_rounding_limit_bytes()
    if limit is not None and nbytes > limit:
        return nbytes
    return 1 << (nbytes - 1).bit_length()


def largest_pinned_fit(
    room_bytes: int, *, block_bytes: int, padding_bytes: int = 0
) -> int:
    """Largest whole-block buffer fitting the configured pinned allocator."""
    if block_bytes <= 0:
        raise ValueError("block_bytes must be positive")
    if padding_bytes < 0:
        raise ValueError("padding_bytes must be non-negative")
    if room_bytes <= padding_bytes:
        return 0
    aligned_bytes = (room_bytes - padding_bytes) // block_bytes * block_bytes
    if pinned_host_bytes(aligned_bytes + padding_bytes) <= room_bytes:
        return aligned_bytes
    # Block alignment can cross back below a non-power-of-two rounding limit.
    rounded_room = 1 << (room_bytes.bit_length() - 1)
    return max(0, (rounded_room - padding_bytes) // block_bytes) * block_bytes


def check_host_memory(
    requested_bytes: int, *, share_bytes: int, share_source: str, purpose: str
) -> None:
    """Refuse a pinned allocation larger than this rank's share of the node.

    Args:
        requested_bytes: The Host memory the pinned buffers about to be
            allocated take, each counted by ``pinned_host_bytes``.
        share_bytes: This rank's share (``host_memory_share``).
        share_source: Where the available memory was read from.
        purpose: Names the allocation in the error.

    Raises:
        ValueError: The allocation does not fit.
    """
    if requested_bytes > share_bytes:
        raise ValueError(
            f"Not enough Host memory for {purpose}: requesting "
            f"{requested_bytes / 1e9:.2f} GB pinned under the allocator settings, "
            f"available {share_bytes / 1e9:.2f} GB (this "
            "rank's share of the Host memory available on its node, from "
            f"{share_source})"
        )


def build_transfer_geometry(
    layout, host_storage, *, io_backend: str
) -> HostTransferGeometry:
    """The static field geometry one executor's transfers share.

    One row per field in consumer (layer) order, each naming the field's
    Device buffer and block stride on one side and its packed Host offset on
    the other; the layer slices partition the rows by consumer. The ``kernel``
    backend reads the rows from the Device, so they are published there once,
    synchronously, at init -- both the D2H and the H2D stream consume the same
    immutable table.

    Args:
        layout: The executor's ``CacheTransferLayout`` (target and draft
            fields combined, groups in scheduler order).
        host_storage: The ``HostCacheStorage`` the geometry packs into.
        io_backend: ``"direct"`` (DMA ranges) or ``"kernel"`` (mapped-Host
            Triton copies, Device-bound rows).

    Returns:
        The validated geometry.

    Raises:
        ValueError: A field appears twice, has two consumers or none, or a
            consumer names an unknown field.
    """
    device = layout.buffers[0].device
    fields_by_id = {}
    for group_index, group in enumerate(layout.groups):
        for field_index, field in enumerate(group.fields):
            if field.field_id in fields_by_id:
                raise ValueError(
                    f"cache transfer field {field.field_id!r} appears twice"
                )
            fields_by_id[field.field_id] = (group_index, field_index, group, field)

    rows = []
    layer_slices = []
    consumed_fields = set()
    for consumer in layout.consumers:
        layer_offset = len(rows)
        for field_id in consumer:
            if field_id in consumed_fields:
                raise ValueError(f"cache transfer field {field_id!r} has two consumers")
            try:
                group_index, field_index, group, field = fields_by_id[field_id]
            except KeyError as exc:
                raise ValueError(
                    f"cache consumer references unknown field {field_id!r}"
                ) from exc
            consumed_fields.add(field_id)
            rows.append(
                (
                    group_index,
                    field.device_buffer_index,
                    field.device_block_zero_offset_bytes,
                    field.block_stride_bytes,
                    host_storage.host_cache_block_bytes[group_index],
                    host_storage.host_field_offsets[group_index][field_index],
                    host_storage.group_packing[group_index],
                    field.payload_bytes,
                )
            )
        layer_slices.append((layer_offset, len(rows) - layer_offset))
    missing_fields = set(fields_by_id) - consumed_fields
    if missing_fields:
        raise ValueError(
            f"cache transfer fields have no consumer {sorted(missing_fields)}"
        )

    geometry = build_host_transfer_geometry(
        rows=tuple(rows),
        layer_slices=tuple(layer_slices),
        group_packing=tuple(
            group.cache_blocks_per_lcm_block for group in layout.groups
        ),
        host_group_packing=host_storage.group_packing,
        host_lcm_block_bytes=host_storage.host_lcm_block_bytes,
        num_host_lcm_blocks=host_storage.num_host_lcm_blocks,
        num_device_lcm_blocks=layout.num_lcm_blocks,
        num_device_buffers=len(layout.buffers),
    )
    if io_backend == "kernel":
        geometry = geometry.bind(device, non_blocking=False)
    return geometry


DEFAULT_LANE_SLOTS = 3


class HostTransferLane:
    """Staging for one kind of transfer submission.

    A lane owns a multi-buffered ring of transfer workspaces and per-slot
    events guarding each workspace's pinned metadata staging so consecutive
    submissions rotate across slots without stalling the forward CPU thread
    on ``metadata_done.synchronize()``. Two submissions that must never wait
    on each other's staging (L2's stream-ordered and pinned write-backs; the
    snapshot executor's stores and restores) still take separate lanes.
    Device metadata uses the cache transfer pool, including later growth on
    the transfer stream.
    """

    __slots__ = (
        "_active_slot",
        "_memory_saver_adapter",
        "_metadata_done",
        "_next_slot",
        "_slot_stage_seq",
        "_stage_seq",
        "_workspaces",
    )

    def __init__(
        self,
        memory_saver_adapter: TorchMemorySaverAdapter,
        *,
        staging_buffer: StagingBuffer | None = None,
        num_slots: int = DEFAULT_LANE_SLOTS,
    ) -> None:
        if num_slots < 1:
            raise ValueError(
                f"HostTransferLane num_slots must be >= 1, got {num_slots}"
            )
        workspaces = [HostTransferWorkspace() for _ in range(num_slots)]
        if staging_buffer is not None:
            for workspace in workspaces:
                workspace.bind_staging_buffer(staging_buffer)
        self._workspaces = workspaces
        self._metadata_done: list[Any | None] = [None] * num_slots
        self._slot_stage_seq: list[int] = [0] * num_slots
        self._stage_seq = 0
        self._active_slot = 0
        self._next_slot = 0
        self._memory_saver_adapter = memory_saver_adapter

    @property
    def workspace(self) -> HostTransferWorkspace:
        """The workspace of the most recently staged (or initial) slot."""
        return self._workspaces[self._active_slot]

    @workspace.setter
    def workspace(self, value: HostTransferWorkspace) -> None:
        self._workspaces[self._active_slot] = value

    @property
    def workspaces(self) -> tuple[HostTransferWorkspace, ...]:
        """All buffered workspaces owned by this lane."""
        return tuple(self._workspaces)

    @property
    def metadata_done(self):
        """The metadata-retirement event of the active slot, or None."""
        return self._metadata_done[self._active_slot]

    @metadata_done.setter
    def metadata_done(self, value) -> None:
        self._metadata_done[self._active_slot] = value

    def _acquire_slot(self) -> int:
        """Select a ready metadata slot, synchronizing only if every slot is busy."""
        num_slots = len(self._workspaces)
        start = self._next_slot
        for offset in range(num_slots):
            idx = (start + offset) % num_slots
            done = self._metadata_done[idx]
            if done is None or done.query():
                self._stage_seq += 1
                self._slot_stage_seq[idx] = self._stage_seq
                self._active_slot = idx
                self._next_slot = (idx + 1) % num_slots
                return idx
        # Every slot's metadata H2D is still in flight; retire the least-recently-staged slot.
        oldest = min(range(num_slots), key=self._slot_stage_seq.__getitem__)
        self._metadata_done[oldest].synchronize()
        self._stage_seq += 1
        self._slot_stage_seq[oldest] = self._stage_seq
        self._active_slot = oldest
        self._next_slot = (oldest + 1) % num_slots
        return oldest

    def _stage(
        self,
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        *,
        device_buffers,
        host_buffer,
        geometry: HostTransferGeometry,
        stream,
        backend: str,
    ) -> int:
        """Load this submission's block pairs into a free slot's tables.

        Returns the number of block rows staged. CPU writes are not ordered by
        stream FIFO, so a slot's previous metadata upload is retired before its
        pinned source is refilled, not at submit; multi-buffering rotates to a
        free slot to avoid CPU synchronization stalls on consecutive batches.
        Address-table allocation and the metadata H2D are enqueued on ``stream``
        itself: the payload kernel reads those tables from that stream, and a
        copy issued on the caller's stream would sit behind the wait recorded
        before this call with nothing ordering it first.
        """
        slot = self._acquire_slot()
        workspace = self._workspaces[slot]
        num_blocks, _ = workspace.load_block_transfers(transfers, geometry=geometry)
        with (
            device_module.stream(stream),
            self._memory_saver_adapter.named_region("cache_transfer"),
        ):
            mode = workspace.prepare_backend(
                device_buffers, host_buffer, backend=backend
            )
            if mode.uses_device_tables:
                if self._metadata_done[slot] is None:
                    self._metadata_done[slot] = device_module.Event()
                try:
                    workspace.commit_block_transfers(
                        num_blocks, device_buffers[0].device, non_blocking=True
                    )
                finally:
                    # Also protect a partially submitted upload if staging
                    # fails. This event excludes the payload transfer; Device
                    # table reuse remains ordered by the stream's FIFO.
                    self._metadata_done[slot].record(stream)
        return num_blocks

    def _start(
        self,
        direction: str,
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        *,
        device_buffers,
        host_buffer,
        geometry: HostTransferGeometry,
        stream,
        prerequisite_stream,
        backend: str,
        finish_event_factory: Callable[[Callable[[], Any]], Any] | None = None,
    ):
        """Launch one whole-geometry batch on ``stream`` and return its event.

        No layer-ready flags in either direction: a D2H's sources are read by
        nobody until the ACK, and an H2D's destinations are read by nothing in
        flight (the snapshot restore's request is not schedulable until the
        ACK). L2's layerwise loads keep their own path.

        Args:
            direction: ``"d2h"`` or ``"h2d"``.
            transfers: A :class:`BlockTransferBatch` or sequence of
                ``(group_index, device_block_id, host_block_id)`` rows with
                1-based local block ids. Empty when every row of the op
                belongs to other KVP ranks: the op then completes as an empty
                copy -- nothing is staged and the transport is never asked for
                a zero-row transfer (the kernel backend's table upload refuses
                one) -- and the event alone acknowledges it once ``stream``
                reaches it.
            device_buffers: The layout's Device buffers.
            host_buffer: The compact pinned Host buffer.
            geometry: The executor's static geometry.
            stream: The transfer stream the copy runs on.
            prerequisite_stream: The stream whose completed work the copy must
                observe -- for a D2H the one the forwards wrote the source
                pages on, for an H2D the one that zeroed the destination
                pages -- or None when the caller already ordered ``stream``
                behind it.
            backend: The ``transfer_cache_blocks`` transport.
            finish_event_factory: Optional allocator called with
                ``device_module.Event`` to acquire a completion event (e.g.
                from ``CompletionQueue.acquire_event``) after staging.

        Returns:
            The event recorded on ``stream`` after the copy.
        """
        if prerequisite_stream is not None:
            # Behind the forwards that wrote the source pages (D2H) or the
            # zeroing of the destinations (H2D): that is what lets the copy
            # read, or land on, their final bytes.
            stream.wait_stream(prerequisite_stream)
        if transfers:
            num_blocks = self._stage(
                transfers,
                device_buffers=device_buffers,
                host_buffer=host_buffer,
                geometry=geometry,
                stream=stream,
                backend=backend,
            )
            transfer_cache_blocks(
                direction,
                device_buffers,
                host_buffer,
                geometry,
                self.workspace,
                stream,
                num_blocks=num_blocks,
                geometry_offset=0,
                num_geometry_rows=geometry.num_field_rows,
                backend=backend,
                grid_cap=None,
                layer_ready_flags=None,
            )
        finish = (
            device_module.Event()
            if finish_event_factory is None
            else finish_event_factory(device_module.Event)
        )
        finish.record(stream)
        return finish

    def start_d2h(
        self,
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        **launch,
    ):
        """Launch one Device-to-Host batch; arguments as for :meth:`_start`."""
        return self._start("d2h", transfers, **launch)

    def start_h2d(
        self,
        transfers: BlockTransferBatch | Sequence[tuple[int, int, int]],
        **launch,
    ):
        """Launch one Host-to-Device batch; arguments as for :meth:`_start`."""
        return self._start("h2d", transfers, **launch)


class CompletionQueue:
    """In-flight copies whose completion events have not been polled yet.

    Submission runs on the forward thread and polling on the control plane
    (event queries only), so this queue is the cross-thread handoff; the
    lock covers every mutation.
    """

    _MAX_POOLED_EVENTS = 64

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: list[tuple[Any, Any]] = []
        self._recyclable: set[int] = set()
        self._free_events: list[Any] = []

    def acquire_event(self, event_factory: Callable[[], Any] | None = None):
        """Borrow a retired completion event or allocate one when the pool is empty.

        Callers must keep the returned event exclusive to this queue (never
        alias it into forward-thread stream fences) and pass ``recycle=True``
        to :meth:`push` so :meth:`pop_ready` returns it once completed.
        """
        with self._lock:
            if self._free_events:
                return self._free_events.pop()
        factory = device_module.Event if event_factory is None else event_factory
        return factory()

    def push(self, finish_event, payload, *, recycle: bool = False) -> None:
        """Queue ``payload`` to be released once ``finish_event`` has completed."""
        with self._lock:
            self._pending.append((finish_event, payload))
            if recycle:
                self._recyclable.add(id(finish_event))

    def pop_ready(self, *, on_ready: Callable[[Any], Any] | None = None) -> list:
        """Release ready payloads, oldest first; never wait for a device event.

        An optional, CPU-only observer freezes metadata immediately after each
        successful query, before later queries or the caller processes any ACKs.
        If a fence query or observer raises, ``_pending`` is left untouched in
        its original FIFO order and only the failing event's recyclability is
        cleared so no ACK is dropped or reordered and no faulted event is
        recycled.
        """
        ready: list[Any] = []
        ready_entries: list[tuple[Any, Any]] = []
        with self._lock:
            still: list[tuple[Any, Any]] = []
            for finish_event, payload in self._pending:
                try:
                    is_ready = bool(finish_event.query())
                except BaseException:
                    self._recyclable.discard(id(finish_event))
                    raise
                if is_ready:
                    try:
                        observed = payload if on_ready is None else on_ready(payload)
                    except BaseException:
                        self._recyclable.discard(id(finish_event))
                        raise
                    ready.append(observed)
                    ready_entries.append((finish_event, payload))
                else:
                    still.append((finish_event, payload))
            self._pending = still
            for finish_event, _payload in ready_entries:
                event_id = id(finish_event)
                if event_id in self._recyclable:
                    self._recyclable.remove(event_id)
                    if len(self._free_events) < self._MAX_POOLED_EVENTS:
                        self._free_events.append(finish_event)
        return ready

    def drop_all(self) -> list:
        """Forget every pending entry (shutdown); returns the dropped payloads."""
        with self._lock:
            dropped = [payload for _event, payload in self._pending]
            self._pending = []
            self._recyclable.clear()
            self._free_events.clear()
        return dropped
