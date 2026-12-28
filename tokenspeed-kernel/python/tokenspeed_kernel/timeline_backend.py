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

"""Platform-agnostic utilization timeline backend protocol and registry.

Allows accelerator backends (NVIDIA CUDA CUPTI, Ascend NPU MSTX/ACLGraph,
TPU XProf, or custom plugins) to register into ``RuntimeUtilizationProfile``
without hardcoding vendor-specific branches inside TokenSpeed core.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

VALID_ATTRIBUTION_GRANULARITIES = frozenset({"op_and_layer", "layer_only", "step_only"})


@runtime_checkable
class TimelineBackend(Protocol):
    """Unified lifecycle interface for hardware utilization timeline collectors."""

    def on_capture_begin(self) -> None: ...

    def on_capture_complete(self) -> None: ...

    def start(self) -> None: ...

    def abort(self) -> None: ...

    def stop_and_export(
        self,
        *,
        trace_path: str | Path,
        summary_path: str | Path | None = None,
        async_export: bool = False,
    ) -> dict[str, Any] | None: ...

    def wait_export(self) -> dict[str, Any] | None: ...

    def replay_scope(
        self,
        *,
        step_id: str,
        iter_id: int,
        capture: Any,
        geometry: dict[str, Any] | None = None,
        seq_lens: Any = None,
    ) -> AbstractContextManager[None]: ...


@runtime_checkable
class EagerProfileObserver(Protocol):
    """Observer protocol required by ProfileSession during eager execution."""

    def record_func(
        self, label: str, *, display_name: str
    ) -> AbstractContextManager[Any]: ...

    def snapshot_integer_values(
        self, source: Any, target: dict[str, Any], name: str
    ) -> None: ...

    def snapshot_integer_selection(
        self,
        producer: Callable[[], Any],
        target: dict[str, Any],
        inputs: dict[str, Any],
        name: str,
    ) -> None: ...

    def discard(self) -> None: ...


@runtime_checkable
class EagerTimelineBackend(TimelineBackend, Protocol):
    """Extended protocol for factory-backed backends observing eager execution."""

    def make_eager_observer(
        self, *, max_metadata_bytes: int | None = None
    ) -> EagerProfileObserver: ...

    def register_pending_eager(
        self, session: Any, observer: EagerProfileObserver
    ) -> None: ...


@dataclass(frozen=True)
class TimelineBackendSpec:
    """Registration descriptor for a timeline backend."""

    name: str
    supported_devices: tuple[str, ...]
    attribution_granularity: str = "op_and_layer"
    supports_graph: bool = True
    requires_eager: bool = False
    factory: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("Timeline backend name must be a nonempty string")
        if not self.supported_devices:
            raise ValueError("Timeline backend must declare supported_devices")
        if self.attribution_granularity not in VALID_ATTRIBUTION_GRANULARITIES:
            raise ValueError(
                f"Unsupported attribution_granularity: {self.attribution_granularity!r}"
            )


_BACKENDS: dict[str, TimelineBackendSpec] = {}


def register_timeline_backend(
    name: str,
    *,
    supported_devices: tuple[str, ...],
    attribution_granularity: str = "op_and_layer",
    supports_graph: bool = True,
    requires_eager: bool = False,
    factory: Callable[..., Any] | None = None,
    replace: bool = False,
) -> TimelineBackendSpec:
    """Register a utilization timeline backend by name.

    External plugins (e.g., Ascend NPU MSTX/ACLGraph or TPU XProf adapters) call
    this at plugin load time to expose their backend to ``TOKENSPEED_TIMELINE_CONFIG``.
    """
    if name in _BACKENDS and not replace:
        raise ValueError(f"Timeline backend {name!r} is already registered")
    spec = TimelineBackendSpec(
        name=name,
        supported_devices=tuple(supported_devices),
        attribution_granularity=attribution_granularity,
        supports_graph=supports_graph,
        requires_eager=requires_eager,
        factory=factory,
    )
    _BACKENDS[name] = spec
    return spec


def unregister_timeline_backend(name: str) -> None:
    """Remove a previously registered timeline backend (primarily for tests)."""
    _BACKENDS.pop(name, None)


def get_timeline_backend(name: str) -> TimelineBackendSpec | None:
    """Return the registered TimelineBackendSpec for ``name``, or None."""
    return _BACKENDS.get(name)


def list_timeline_backends() -> tuple[str, ...]:
    """Return all currently registered timeline backend names."""
    return tuple(sorted(_BACKENDS))


def _create_cupti_backend(**kwargs: Any):
    from tokenspeed_kernel.profile_cupti import CuptiTimelineSession

    return CuptiTimelineSession(**kwargs)


def _create_npu_aclprof_backend(**kwargs: Any):
    from tokenspeed_kernel.profile_npu_aclprof import NpuAclprofTimelineSession

    return NpuAclprofTimelineSession(**kwargs)


register_timeline_backend(
    "torch",
    supported_devices=("cuda",),
    attribution_granularity="op_and_layer",
    supports_graph=False,
    requires_eager=True,
    factory=None,
)
register_timeline_backend(
    "cupti",
    supported_devices=("cuda",),
    attribution_granularity="op_and_layer",
    supports_graph=True,
    requires_eager=False,
    factory=_create_cupti_backend,
)
register_timeline_backend(
    "npu_aclprof",
    supported_devices=("npu",),
    attribution_granularity="op_and_layer",
    supports_graph=True,
    requires_eager=False,
    factory=_create_npu_aclprof_backend,
)
