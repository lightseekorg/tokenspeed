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

"""Observe device-driver free memory across named regions of execution."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol


class DeviceMemoryModule(Protocol):
    """The slice of a torch device module the observer reads memory through."""

    def synchronize(self, device: int) -> None: ...

    def empty_cache(self) -> None: ...

    def mem_get_info(self, device: int) -> tuple[int, int]: ...

    def memory_snapshot(self) -> list[dict[str, Any]]: ...


class MemoryDeltaObserver(Protocol):
    """Record how many bytes each named region takes from driver-free memory."""

    samples: dict[str, list[int]]

    def measure(self, series: str) -> AbstractContextManager[None]: ...


@dataclass
class DriverMemoryDeltaObserver:
    """Measure regions against synchronized driver-reported free memory.

    Beside each region's driver delta (``samples``), record how much the
    caching allocator's default pool, the one outside every graph pool, grew
    over it (``default_pool_samples``): blocks a region leaves live there
    reach the driver reading too.
    """

    device_module: DeviceMemoryModule
    gpu_id: int
    samples: dict[str, list[int]] = field(default_factory=dict)
    default_pool_samples: dict[str, list[int]] = field(default_factory=dict)

    def _default_pool_bytes(self) -> int:
        """Bytes the allocator's default pool reserves on this device."""
        return sum(
            segment["total_size"]
            for segment in self.device_module.memory_snapshot()
            if segment["device"] == self.gpu_id and segment["segment_pool_id"] == (0, 0)
        )

    @contextmanager
    def measure(self, series: str) -> Iterator[None]:
        self.device_module.synchronize(self.gpu_id)
        # Both first, so the endpoints sit on the same ground as the capture's own.
        gc.collect()
        self.device_module.empty_cache()
        free_before = int(self.device_module.mem_get_info(self.gpu_id)[0])
        default_pool_before = self._default_pool_bytes()

        yield

        self.device_module.synchronize(self.gpu_id)
        # Symmetric with the entry: what the region kept, not what it touched.
        gc.collect()
        self.device_module.empty_cache()
        free_after = int(self.device_module.mem_get_info(self.gpu_id)[0])
        self.samples.setdefault(series, []).append(free_before - free_after)
        self.default_pool_samples.setdefault(series, []).append(
            self._default_pool_bytes() - default_pool_before
        )


@dataclass(frozen=True)
class _NullMemoryDeltaObserver:
    """Measure nothing, for the paths that only ever capture."""

    samples: dict[str, list[int]] = field(default_factory=dict)

    @contextmanager
    def measure(self, series: str) -> Iterator[None]:
        del series

        yield


NULL_MEMORY_DELTA_OBSERVER: MemoryDeltaObserver = _NullMemoryDeltaObserver()
