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

"""Helpers for initializing and caching torch distributed process groups."""

import os
from collections.abc import MutableMapping
from datetime import timedelta

import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.mapping import Group, Mapping
from tokenspeed.runtime.execution.weight_update_group import _no_default_group_split
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)

# NCCL/RCCL staging-buffer bytes per channel and protocol for a one-rank world.
SINGLE_RANK_NCCL_BUFFSIZE = 1 << 16


def default_single_rank_nccl_buffsize(environ: MutableMapping[str, str]) -> int | None:
    """Default ``NCCL_BUFFSIZE`` for a one-rank world, unless already set.

    A one-rank communicator never moves data between peers, but still
    allocates its per-channel staging buffers at the default NCCL_BUFFSIZE:
    about 2 GiB of device memory per RCCL communicator on gfx950, and startup
    creates several. NCCL reads the size once per process, before the first
    communicator, so the default also applies to any multi-rank communicator
    the process joins later (the weight-update group); an operator's setting
    wins.

    Returns:
        The buffer size set, or None when ``environ`` already had one.
    """
    if "NCCL_BUFFSIZE" in environ:
        return None
    environ["NCCL_BUFFSIZE"] = str(SINGLE_RANK_NCCL_BUFFSIZE)
    return SINGLE_RANK_NCCL_BUFFSIZE


def _make_all_groups(group: Group) -> list[Group]:
    """Enumerate all groups with the same size and stride pattern as ``group``."""
    size = len(group)
    stride = group[1] - group[0] if len(group) > 1 else 1
    block = size * stride
    world_size = dist.get_world_size()

    groups = []
    for base in range(0, world_size, block):
        for offset in range(stride):
            g = tuple(base + offset + i * stride for i in range(size))
            groups.append(g)
    return groups


class ProcessGroupManager:
    def __init__(self):
        # (backend, name) -> ranks -> process group; name None holds the
        # groups shared by every collective over those ranks.
        self._process_groups: dict[
            tuple[str, str | None], dict[Group, dist.ProcessGroup]
        ] = {}
        self._pg_timeout: timedelta | None = None
        self._device_backend = "nccl"
        # Set by init_emulated_rank_zero: one group per backend holding only
        # this process, standing in for every logical group.
        self._emulated_rank_groups: dict[str, dist.ProcessGroup] | None = None
        self._dedicated_groups: dict[tuple[str, Group], dist.ProcessGroup] = {}
        # NCCL_BUFFSIZE this process set for a one-rank world; None when the
        # operator's setting or NCCL's own default stands.
        self.single_rank_nccl_buffsize: int | None = None

    def init_distributed(
        self,
        mapping: Mapping,
        distributed_init_method: str = "env://",
        backend: str = "nccl",
        timeout: int | None = None,
        device_id: "torch.device | None" = None,
    ) -> None:
        self._init_world(
            world_size=mapping.world_size,
            rank=mapping.rank,
            distributed_init_method=distributed_init_method,
            backend=backend,
            timeout=timeout,
            device_id=device_id,
        )

    def init_emulated_rank_zero(
        self,
        distributed_init_method: str,
        backend: str,
        timeout: int | None,
        device_id: "torch.device | None",
    ) -> None:
        """Start a one-process world for ``--emulate-rank-zero``.

        Every group later passed to ``init_process_group`` is backed by a group
        holding only this process, so torch.distributed calls on any logical
        group complete locally.
        """
        if dist.is_initialized():
            raise RuntimeError(
                "rank emulation needs its own one-process world, but "
                "torch.distributed is already initialized"
            )
        self._init_world(
            world_size=1,
            rank=0,
            distributed_init_method=distributed_init_method,
            backend=backend,
            timeout=timeout,
            device_id=device_id,
        )
        self._emulated_rank_groups = {}

    def _init_world(
        self,
        *,
        world_size: int,
        rank: int,
        distributed_init_method: str,
        backend: str,
        timeout: int | None,
        device_id: "torch.device | None",
    ) -> None:
        if not dist.is_initialized():
            if distributed_init_method is None:
                raise ValueError(
                    "distributed_init_method must be provided when initializing distributed environment"
                )

            if timeout is not None:
                if not isinstance(timeout, int):
                    raise TypeError("timeout must be a number")
                if timeout <= 0:
                    raise ValueError("timeout must be positive")
                timeout = timedelta(seconds=timeout)

            self._pg_timeout = timeout
            self._device_backend = backend
            if world_size == 1 and backend == "nccl":
                self.single_rank_nccl_buffsize = default_single_rank_nccl_buffsize(
                    os.environ
                )
                if self.single_rank_nccl_buffsize is not None:
                    logger.info(
                        f"One-rank world: NCCL_BUFFSIZE={self.single_rank_nccl_buffsize} "
                        "for this process. A multi-rank group joined later, such as "
                        "the weight-update group, uses it too; set NCCL_BUFFSIZE to "
                        "override."
                    )

            dist.init_process_group(
                backend=backend,
                init_method=distributed_init_method,
                world_size=world_size,
                rank=rank,
                timeout=timeout,
                device_id=device_id,
            )

    def register_process_group(
        self,
        backend: str,
        group: Group,
        process_group: dist.ProcessGroup,
        *,
        name: str | None = None,
    ) -> None:
        self._process_groups.setdefault((backend, name), {})[group] = process_group

    def get_process_group(self, backend: str, group: Group, *, name: str | None = None):
        groups = self._process_groups.get((backend, name), {})
        if group not in groups:
            kind = "shared" if name is None else f"named {name!r}"
            raise KeyError(
                f"no {kind} {backend} process group over ranks {group}; "
                "init_process_group creates it at startup"
            )
        return groups[group]

    def get_device_process_group(self, group: Group):
        """Return the accelerator collective group for the requested ranks."""
        return self.get_process_group(self._device_backend, group)

    def _new_device_group(self, ranks: Group, **kwargs) -> dist.ProcessGroup:
        """``dist.new_group`` over ``ranks`` on the device backend.

        With the world bound to a device, torch splits every new group's
        communicator off the world's. gfx1250's RCCL sets up its DDA fabric
        collectives only in a communicator initialized on its own, so a split
        one runs the generic kernels: ~180 us per small all-reduce across two
        trays against ~12 us. There each group initializes its own, eagerly on
        the world's device.
        """
        device_id = dist.distributed_c10d._get_default_group().bound_device_id
        if device_id is None or not current_platform().is_cdna5:
            return dist.new_group(ranks, backend=self._device_backend, **kwargs)
        with _no_default_group_split():
            return dist.new_group(
                ranks, backend=self._device_backend, device_id=device_id, **kwargs
            )

    def get_node_local_device_group(self, mapping: Mapping) -> dist.ProcessGroup:
        """Reuse or create the device group that spans this node's ranks."""
        first_rank = mapping.rank - mapping.local_rank
        ranks = tuple(range(first_rank, first_rank + mapping.nprocs_per_node))
        backend = self._device_backend
        if not self.has_process_group(backend, ranks):
            # Node groups are disjoint, so their creation needs no rendezvous
            # with nonmembers or matching group-creation order across nodes.
            group = self._new_device_group(
                ranks, timeout=self._pg_timeout, use_local_synchronization=True
            )
            self.register_process_group(backend, ranks, group)
        return self.get_device_process_group(ranks)

    def has_process_group(
        self, backend: str, group: Group, *, name: str | None = None
    ) -> bool:
        return group in self._process_groups.get((backend, name), {})

    def init_process_group(
        self,
        group: Group,
        backend: str | list[str] | None = None,
        *,
        name: str | None = None,
    ) -> None:
        """Create the process groups over ``group``'s ranks, once per backend.

        Every rank of the world calls this, in the same order: each backend's
        groups are created for every rank set shaped like ``group``, and this
        rank keeps ``group``'s.

        Name None creates the groups every collective over these ranks shares.
        A named group is a copy over the same ranks with communicators of its
        own, so its collectives never queue behind the shared group's: a
        feature that overlaps its transfers with the shared collectives runs
        them on one (``CommBackend.for_named_groups``). Each copy costs its own
        communicator resources.
        """
        if backend is None:
            backends = [self._device_backend, "gloo"]
        elif isinstance(backend, str):
            backends = [backend]
        else:
            backends = backend

        for backend in backends:
            if self.has_process_group(backend, group, name=name):
                continue
            if self._emulated_rank_groups is not None:
                if backend not in self._emulated_rank_groups:
                    self._emulated_rank_groups[backend] = dist.new_group(
                        [0], backend=backend, timeout=self._pg_timeout
                    )
                self.register_process_group(
                    backend, group, self._emulated_rank_groups[backend], name=name
                )
                continue
            for g in _make_all_groups(group):
                if backend == self._device_backend:
                    pg = self._new_device_group(g, timeout=self._pg_timeout)
                else:
                    pg = dist.new_group(g, backend=backend, timeout=self._pg_timeout)
                if g == group:
                    self.register_process_group(backend, g, pg, name=name)

    def get_dedicated_device_group(self, group: Group, namespace: str):
        """Create an isolated device collective in deterministic global order.

        Native communication windows must not share an HCCL communicator with
        ordinary framework collectives. Every rank calls this with the same
        namespace and group pattern before graph capture.
        """
        if self._emulated_rank_groups is not None:
            raise RuntimeError("Dedicated device groups do not support rank emulation")
        key = (namespace, tuple(group))
        if key not in self._dedicated_groups:
            for ranks in _make_all_groups(group):
                process_group = self._new_device_group(ranks, timeout=self._pg_timeout)
                if ranks == group:
                    self._dedicated_groups[key] = process_group
        return self._dedicated_groups[key]

    def shutdown(self) -> None:
        """Destroy the distributed world and drop the manager's cached groups.

        Call after worker threads finish, while the device runtime can still
        tear down its communicators.
        """
        if dist.is_initialized():
            dist.destroy_process_group()
        self._process_groups.clear()
        self._dedicated_groups.clear()
        self._emulated_rank_groups = None


process_group_manager = ProcessGroupManager()
