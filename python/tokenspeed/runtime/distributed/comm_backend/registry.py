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

"""Global communication backend management.

Provides global CommBackend and TritonRSAGBackend singletons and a rank-local
registry for plugin communication lifecycle owners (CommLifecycleOwner).
"""

from typing import Protocol

from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_backend.base import CommBackend

_global_backend: CommBackend | None = None


def initialize_comm_backend(use_pynccl: bool = False) -> CommBackend:
    """Create and configure the global communication backend."""
    global _global_backend

    if current_platform().is_npu:
        from tokenspeed.runtime.distributed.comm_backend.hccl import HcclBackend

        _global_backend = HcclBackend()
    else:
        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

        _global_backend = AutoBackend()
        _global_backend.configure(use_pynccl=use_pynccl)
    return _global_backend


def set_global_backend(backend: CommBackend) -> None:
    """Install ``backend`` as the global CommBackend."""
    global _global_backend
    _global_backend = backend


def get_global_backend() -> CommBackend:
    """Get the global CommBackend, creating AutoBackend if not initialized."""
    global _global_backend
    if _global_backend is None:
        initialize_comm_backend()
    return _global_backend


class CommLifecycleOwner(Protocol):
    """Rank-local storage for a collective. Hooks run on the drained forward thread.

    Register in the same collective order on participating ranks. Both release()
    and restore() must be idempotent from any intermediate state. A failed
    release() may be retried, and restore() may run on an owner whose release()
    failed or never ran. close() must succeed from any state because
    DeviceHandle.shutdown_model may call it while asleep after release() or
    after a failed release() or restore(). Registration changes belong to
    quiescent setup/teardown, after disposing graphs that reference a removed owner.
    """

    def release(self) -> None: ...
    def restore(self) -> None: ...
    def close(self) -> None: ...


_comm_owners: dict[int, CommLifecycleOwner] = {}


def register_comm_lifecycle_owner(owner: CommLifecycleOwner) -> None:
    """Keep the owner alive until shutdown or explicit unregistration."""
    _comm_owners[id(owner)] = owner


def unregister_comm_lifecycle_owner(owner: CommLifecycleOwner) -> None:
    _comm_owners.pop(id(owner), None)


def comm_lifecycle_owners() -> tuple[CommLifecycleOwner, ...]:
    return tuple(_comm_owners.values())


def should_release_symmetric_comm_on_sleep() -> bool:
    """Return True when symmetric-memory comm workspaces should release on sleep."""
    from tokenspeed.runtime.utils.env import envs, global_server_args_dict

    return bool(
        global_server_args_dict.get("enable_memory_saver", False)
        and envs.TOKENSPEED_RELEASE_SYMMETRIC_COMM_ON_SLEEP.get()
    )
