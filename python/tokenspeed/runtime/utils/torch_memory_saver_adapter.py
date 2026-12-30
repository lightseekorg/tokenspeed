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

"""Map runtime allocation owners to shared pools and memory-saver lifecycle tags."""

import logging
import os
import re
import socket
import time
from abc import ABC
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from threading import RLock
from typing import Any, ClassVar

import torch

from tokenspeed.runtime.utils.pinned_host_observation import (
    emit_host_observation,
    pinned_host_observation,
)

logger = logging.getLogger(__name__)


def memory_pool_observation(savers):
    """Read allocator capacities by owner/policy; these bytes are not host RSS.

    Saver pools are created lazily. Inspecting them must not create a CUDA
    context or allocate a missing pool. Graph-private pools are not represented
    in the saver registry and are excluded explicitly from this observation.
    """
    owners = []
    for owner, saver in savers.items():
        impl = saver._impl
        pools = []
        if impl is not None:
            try:
                registered = tuple(impl._mem_pools.items())
            except AttributeError:
                # ROCm pins 0.0.9.post1: its single pool mixes tags and policies.
                # Inspect the existing pool without initializing the saver.
                registered = ((None, impl._primary_mem_pool),)
            for key, pool in registered:
                tag, backup, disk_backup, backend, device = (
                    (None, None, None, None, None) if key is None else key
                )
                segments = pool.snapshot()
                pools.append(
                    dict(
                        scope="owner" if key is None else "tag_policy",
                        tag=tag,
                        cpu_backup=backup,
                        disk_backup=disk_backup,
                        cpu_backup_backend=backend,
                        device=(
                            str(device) if isinstance(device, torch.device) else device
                        ),
                        pool_id=list(pool.id),
                        segment_count=len(segments),
                        segment_bytes=sum(s["total_size"] for s in segments),
                        allocated_bytes=sum(s["allocated_size"] for s in segments),
                        active_bytes=sum(s["active_size"] for s in segments),
                    )
                )
        owners.append(dict(owner=owner, initialized=impl is not None, pools=pools))
    return owners


def _trace_memory_pools(stage, tag):
    if os.environ.get("TOKENSPEED_MEMORY_SAVER_TRACE") != "1":
        return
    row = dict(
        event="memory_saver_pools",
        stage=stage,
        tag=tag,
        pid=os.getpid(),
        host=socket.gethostname(),
        wall_time_ns=time.time_ns(),
        torch_pinned_host_allocator=pinned_host_observation(),
    )
    try:
        row["owners"] = memory_pool_observation(
            dict(primary=_primary_memory_saver, **_buffer_memory_savers)
        )
    except Exception as error:
        # Diagnostic failure must not prevent releasing memory. Emit an explicit
        # error, never a zero-byte capacity that could hide missing observation.
        row["error"] = f"{type(error).__name__}: {error}"
    emit_host_observation(logger, "TOKENSPEED_MEMORY_SAVER", row)


_allocator_lock = RLock()
_allocator_env = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
)


def _warn_if_expandable_kv_requested():
    if any(
        re.search(
            r"(?:^|,)\s*expandable_segments\s*:\s*true\s*(?:,|$)",
            os.environ.get(name, ""),
            re.IGNORECASE,
        )
        for name in _allocator_env
    ):
        logger.warning(
            "The KV cache arena cannot temporarily disable expandable_segments "
            "on this PyTorch build. RDMA registration (e.g. Mooncake) may fail."
        )


@contextmanager
def _non_expandable_allocation(*, empty_cache: bool = False):
    if torch.version.cuda is None and torch.version.hip is None:
        yield
        return
    if not hasattr(torch.cuda.memory, "_set_allocator_settings") or not hasattr(
        torch.cuda.memory, "get_allocator_backend"
    ):
        if empty_cache:
            _warn_if_expandable_kv_requested()
        yield
        return
    if torch.cuda.memory.get_allocator_backend() != "native":
        yield
        return
    # PyTorch's setting is process-wide. Serialize saver scopes at startup and
    # during drained maintenance, when other GPU allocators are idle.
    with _allocator_lock:
        try:
            settings = torch.cuda.memory._snapshot().get("allocator_settings", {})
        except (AttributeError, NotImplementedError):
            # Older builds may not expose live settings. The environment can
            # be stale after a runtime override, so it cannot guide restoration.
            settings = {}
        config = settings.get("PYTORCH_CUDA_ALLOC_CONF")
        if config is None:
            config = settings.get("PYTORCH_HIP_ALLOC_CONF")
        expandable = settings.get("expandable_segments")
        if config is None or expandable is None:
            if empty_cache:
                _warn_if_expandable_kv_requested()
            yield
            return
        if empty_cache and not expandable:
            yield
            return
        previous = {name: os.environ.get(name) for name in _allocator_env}
        try:
            if expandable:
                prefix = f"{config}," if config else ""
                torch.cuda.memory._set_allocator_settings(
                    f"{prefix}expandable_segments:False"
                )
                if empty_cache:
                    torch.cuda.empty_cache()
            for name, value in previous.items():
                if value is not None:
                    os.environ[name] = re.sub(
                        r"(expandable_segments\s*:\s*)True\b", r"\g<1>False", value
                    )
            yield
        finally:
            for name, value in previous.items():
                if value is not None:
                    os.environ[name] = value
            if expandable:
                # The last config string may omit the still-active setting.
                torch.cuda.memory._set_allocator_settings("expandable_segments:True")
                torch.cuda.memory._set_allocator_settings(config)


_NAMED_REGION_POOLS = {
    "cache_layout": "persistent_buffers",
    "cache_transfer": "persistent_buffers",
    "executor_inputs": "persistent_buffers",
    "runtime_states": "persistent_buffers",
    "attention_state": "persistent_buffers",
    "workspace": "persistent_buffers",
    "kernel_state": "persistent_buffers",
}
# Without a saver, retained kernel state keeps out of transient segments.
_UNMANAGED_KERNEL_STATE_POOLS: dict[int, torch.cuda.MemPool] = {}

# PTA uses a CPU Torch build. Keep its allocator independent of CUDA libraries.
if not (
    hasattr(torch, "npu") and torch.version.cuda is None and torch.version.hip is None
):
    try:
        import torch_memory_saver

        _primary_memory_saver = torch_memory_saver.TorchMemorySaver()
        # Separate CUDA/ROCm MemPools prevent allocator block reuse from mixing
        # discardable weights/KV with persistent runtime buffers that must
        # survive sleep. `kv_persistent_buffers` mirrors `persistent_buffers`
        # on the `kv_cache` lifecycle so weights-only sleep keeps those buffers
        # mapped while isolating them from discardable KV segments on single-pool
        # backends (ROCm).
        _buffer_memory_savers = {
            "persistent_buffers": torch_memory_saver.TorchMemorySaver(),
            "kv_persistent_buffers": torch_memory_saver.TorchMemorySaver(),
        }
    except ImportError:
        pass


_active_buffer_pool: ContextVar[object | None] = ContextVar(
    "tokenspeed_active_buffer_pool", default=None
)


_communication_initializers: ContextVar[list[Callable[[], None]] | None] = ContextVar(
    "tokenspeed_communication_initializers", default=None
)


def initialize_communication(operation: Callable[[], None]) -> None:
    """Allocate persistent communication storage after a managed region ends.

    Deferring avoids nested CUDA MemPools: destroying an inner pool while a
    managed outer pool is active aborts some supported Torch builds.
    """
    pending = _communication_initializers.get()
    if pending is None:
        operation()
    else:
        pending.append(operation)


@contextmanager
def _defer_communication_initializers():
    pending: list[Callable[[], None]] = []
    token = _communication_initializers.set(pending)
    try:
        yield
    finally:
        _communication_initializers.reset(token)
    # A failed load never initializes communication. Callbacks run only after
    # the managed allocator scope has exited.
    for operation in pending:
        operation()


class TorchMemorySaverAdapter(ABC):
    # Startup reads the selected class without constructing an allocator.
    requires_replica_memory_transitions: ClassVar[bool] = False

    @staticmethod
    def adapter_class(enable: bool, *, device: str) -> type["TorchMemorySaverAdapter"]:
        """Select the backend class without allocating or initializing a device."""
        if not enable:
            return _TorchMemorySaverAdapterNoop
        if device.split(":", 1)[0] == "npu":
            from tokenspeed.runtime.utils.ascend_memory_saver_adapter import (
                AscendMemorySaverAdapter,
            )

            return AscendMemorySaverAdapter
        return _TorchMemorySaverAdapterReal

    @staticmethod
    def create(enable: bool, *, device: str) -> "TorchMemorySaverAdapter":
        adapter = TorchMemorySaverAdapter.adapter_class(enable, device=device)
        if (
            adapter is _TorchMemorySaverAdapterReal
            and torch.version.cuda is None
            and torch.version.hip is None
        ):
            raise RuntimeError(
                "CUDA memory saver requires a CUDA or ROCm PyTorch build"
            )
        return adapter()

    def configure_subprocess(self):
        raise NotImplementedError

    def region(self, tag: str | None = None, enable_cpu_backup: bool = False):
        raise NotImplementedError

    @contextmanager
    def kv_cache_region(
        self, *, device: str, has_device_regions: bool, enable_cpu_backup: bool
    ):
        """Allocate RDMA-registerable CUDA/ROCm regions under either saver policy."""
        if not has_device_regions:
            yield
            return
        guard: AbstractContextManager[Any] = nullcontext()
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            guard = _non_expandable_allocation(empty_cache=True)
        with guard, self.region(tag="kv_cache", enable_cpu_backup=enable_cpu_backup):
            yield

    def named_region(self, name: str):
        """Allocate an owner's persistent buffers in its named region.

        Logical names may alias the same CPU-backed pool. These buffers keep
        their addresses and contents across the existing ``weights`` lifecycle.

        Args:
            name: The allocation owner's registered region name.

        Raises:
            KeyError: The region name is not registered.
        """
        raise NotImplementedError

    def kv_persistent_region(self):
        """Allocate CPU-backed buffers bound to the ``kv_cache`` lifecycle.

        Stays mapped during weights-only sleep (keeping L2 cache copies and
        signal tables usable) and is backed up and unmapped during ``kv_cache``
        or full sleep, isolated from discardable KV/weight allocator pools.
        """
        raise NotImplementedError

    def cuda_graph(self, graph, *, pool, stream, tag: str):
        """Capture context for ``graph``: ``torch.cuda.graph`` whose private
        memory pool, when the saver is enabled, lands in the pausable region
        ``tag`` (discarded on pause; every replay rewrites it before reading).
        """
        raise NotImplementedError

    def capture_segment(
        self,
        graph,
        *,
        pool,
        stream,
        tag: str,
        capture_error_mode: str,
    ):
        """Capture one warmed-up breakable segment on its existing stream.

        The real saver uses its public graph API to tag private-pool storage.
        The no-op owner needs no allocator setup or per-segment synchronization.

        Args:
            graph: CUDA graph object receiving the captured segment.
            pool: Optional private graph memory pool handle.
            stream: CUDA stream on which the segment is captured.
            tag: Memory-saver region tag for private-pool storage.
            capture_error_mode: CUDA stream capture error mode passed to the
                capture API (for example ``"thread_local"``).

        Returns:
            A context manager bracketing segment capture.
        """
        raise NotImplementedError

    def pause(self, tag: str | None = None):
        raise NotImplementedError

    def resume(self, tag: str | None = None):
        raise NotImplementedError


class _TorchMemorySaverAdapterReal(TorchMemorySaverAdapter):
    # A leader's local completion cannot certify its peers' device mappings.
    requires_replica_memory_transitions: ClassVar[bool] = True

    @contextmanager
    def named_region(self, name: str):
        """Resolve the owner's pool and reuse it across nested allocation scopes."""
        pool = _buffer_memory_savers[_NAMED_REGION_POOLS[name]]
        # The native pause/resume API operates on process-wide tags. Restore
        # before weight updates, even when KV is still paused. Back up values:
        # some buffers contain constant tables, pointers and kernel semaphores.
        # A backend can construct or grow the shared WorkspacePool. TMS disallows
        # nested regions; allocations in this case already have the right owner.
        if _active_buffer_pool.get() is pool:
            yield
            return
        token = _active_buffer_pool.set(pool)
        try:
            with (
                _non_expandable_allocation(),
                pool.region(tag="weights", enable_cpu_backup=True),
            ):
                yield
        finally:
            _active_buffer_pool.reset(token)

    @contextmanager
    def kv_persistent_region(self):
        """Allocate KV-lifecycle persistent buffers in an isolated saver pool."""
        pool = _buffer_memory_savers["kv_persistent_buffers"]
        if _active_buffer_pool.get() is pool:
            yield
            return
        token = _active_buffer_pool.set(pool)
        try:
            with (
                _non_expandable_allocation(),
                pool.region(tag="kv_cache", enable_cpu_backup=True),
            ):
                yield
        finally:
            _active_buffer_pool.reset(token)

    def configure_subprocess(self):
        return torch_memory_saver.configure_subprocess()

    @contextmanager
    def region(self, tag: str | None = None, enable_cpu_backup: bool = False):
        with (
            _defer_communication_initializers(),
            _non_expandable_allocation(),
            _primary_memory_saver.region(
                tag=tag or "default", enable_cpu_backup=enable_cpu_backup
            ),
        ):
            yield

    @contextmanager
    def _capture_cuda_graph(
        self,
        graph,
        *,
        pool,
        stream,
        tag: str,
        capture_error_mode: str,
    ):
        """Back up graph RNG state before capturing discardable buffers."""
        # PyTorch creates seed/offset storage when the generator is first
        # registered, before graph capture enters its private allocator pool.
        with self.named_region("runtime_states"):
            graph.register_generator_state(
                torch.cuda.default_generators[torch.cuda.current_device()]
            )
        # Requires the library's preload hook mode, which configure_subprocess
        # sets up for the scheduler processes.
        with (
            _non_expandable_allocation(),
            _primary_memory_saver.cuda_graph(
                cuda_graph=graph,
                pool=pool,
                stream=stream,
                capture_error_mode=capture_error_mode,
                tag=tag,
                enable_cpu_backup=False,
            ),
        ):
            yield

    def cuda_graph(self, graph, *, pool, stream, tag: str):
        """Capture a CUDA graph in the discardable region ``tag``."""
        # Whole-step decode and drafter captures keep "global" mode for
        # stricter cross-thread error detection; breakable prefill segments use
        # capture_segment() with an explicit capture_error_mode (such as
        # "thread_local") so pinned host-allocator background threads do not
        # invalidate an open segment.
        return self._capture_cuda_graph(
            graph,
            pool=pool,
            stream=stream,
            tag=tag,
            capture_error_mode="global",
        )

    def capture_segment(
        self,
        graph,
        *,
        pool,
        stream,
        tag: str,
        capture_error_mode: str,
    ):
        """Capture one breakable segment in the discardable region ``tag``."""
        return self._capture_cuda_graph(
            graph,
            pool=pool,
            stream=stream,
            tag=tag,
            capture_error_mode=capture_error_mode,
        )

    def pause(self, tag: str | None = None):
        _trace_memory_pools("before_pause", tag)
        with _non_expandable_allocation():
            result = _primary_memory_saver.pause(tag=tag)
        _trace_memory_pools("after_pause", tag)
        return result

    def resume(self, tag: str | None = None):
        _trace_memory_pools("before_resume", tag)
        with _non_expandable_allocation():
            result = _primary_memory_saver.resume(tag=tag)
        _trace_memory_pools("after_resume", tag)
        return result


class _TorchMemorySaverAdapterNoop(TorchMemorySaverAdapter):
    @contextmanager
    def named_region(self, name: str):
        """Validate the owner name; only kernel state leaves the default pool.

        Kernel state is allocated once, before capture, and never freed. Its
        own pool keeps it out of segments that transients leave free, which
        startup could otherwise not release. A capture keeps its allocations.
        """
        if name not in _NAMED_REGION_POOLS:
            raise KeyError(name)
        # Ascend's CPU Torch build and CPU-only hosts have no CUDA pool to take.
        if (
            name != "kernel_state"
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            yield
            return
        device = torch.cuda.current_device()
        pool = _UNMANAGED_KERNEL_STATE_POOLS.get(device)
        if pool is None:
            with torch.cuda.device(device):
                pool = _UNMANAGED_KERNEL_STATE_POOLS[device] = torch.cuda.MemPool()
        # Torch records to one pool once; nested kernel state already lands in it.
        if _active_buffer_pool.get() is pool:
            yield
            return
        token = _active_buffer_pool.set(pool)
        try:
            with torch.cuda.use_mem_pool(pool, device):
                yield
        finally:
            _active_buffer_pool.reset(token)

    @contextmanager
    def kv_persistent_region(self):
        yield

    @contextmanager
    def configure_subprocess(self):
        yield

    @contextmanager
    def region(self, tag: str | None = None, enable_cpu_backup: bool = False):
        yield

    def cuda_graph(self, graph, *, pool, stream, tag: str):
        return torch.cuda.graph(graph, pool=pool, stream=stream)

    @contextmanager
    def capture_segment(
        self,
        graph,
        *,
        pool,
        stream,
        tag: str,
        capture_error_mode: str,
    ):
        """Capture one warmed-up breakable segment directly on ``stream``."""
        # BreakableCapture already collected garbage and ordered this stream
        # after warmup. Do not repeat torch.cuda.graph's device sync/cache trim.
        with torch.cuda.stream(stream):
            graph.capture_begin(pool=pool, capture_error_mode=capture_error_mode)
            try:
                yield
            finally:
                graph.capture_end()

    def pause(self, tag: str | None = None):
        pass

    def resume(self, tag: str | None = None):
        pass
