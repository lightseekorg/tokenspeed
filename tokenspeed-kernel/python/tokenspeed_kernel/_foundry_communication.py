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


"""Communication state of a saved tensor-parallel CUDA graph."""

from __future__ import annotations

import json
import re
import struct
from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path

_COLLECTIVE = re.compile(
    "nccl|nvshmem|mnnvl|all.?reduce|all.?gather|reduce.?scatter|all.?to.?all|"
    "broadcast|multicast|lamport|oneshot|shard.?exchange",
    re.IGNORECASE,
)
_MNNVL_ALLREDUCE = re.compile(
    r"mnnvl_allreduce_fusion_kernel_(?:oneshot|twoshot)(?=I|$)"
)

_tracking_peer_memory = False
_symm_ranges: set[tuple[int, int]] = set()
_ipc_ranges: dict[int, tuple[int, int]] = {}


def record_symm_mem_handle(handle, tensor=None) -> None:
    """Record every unicast, multicast and signal-pad range of a symmetric handle."""
    if tensor is not None:
        storage = tensor.untyped_storage()
        ptr = int(storage.data_ptr())
        size = int(storage.nbytes())
        if ptr and size > 0:
            _symm_ranges.add((ptr, ptr + size))
    buf_size = int(handle.buffer_size or 0)
    if buf_size > 0:
        for ptr in handle.buffer_ptrs:
            addr = int(ptr)
            if addr:
                _symm_ranges.add((addr, addr + buf_size))
        mc = int(handle.multicast_ptr or 0)
        if mc:
            _symm_ranges.add((mc, mc + buf_size))
    sig_size = int(handle.signal_pad_size or 0)
    if sig_size > 0:
        for ptr in handle.signal_pad_ptrs:
            addr = int(ptr)
            if addr:
                _symm_ranges.add((addr, addr + sig_size))
    table_bytes = max(8, 8 * int(handle.world_size or 0))
    for addr in (
        int(handle.buffer_ptrs_dev or 0),
        int(handle.signal_pad_ptrs_dev or 0),
    ):
        if addr:
            _symm_ranges.add((addr, addr + table_bytes))


def record_ipc_ranges(pointers: Sequence[int], size: int) -> None:
    """Record peer-mapped CUDA IPC allocations while archive tracking is active."""
    if not _tracking_peer_memory or size <= 0:
        return
    for ptr in pointers:
        addr = int(ptr)
        if addr:
            _ipc_ranges[addr] = (addr, addr + size)


def release_ipc_ranges(pointers: Sequence[int]) -> None:
    """Drop freed CUDA IPC allocations so reused local addresses do not collide."""
    if not _tracking_peer_memory:
        return
    for ptr in pointers:
        if ptr:
            _ipc_ranges.pop(int(ptr), None)


def track_peer_memory() -> None:
    """Track symmetric-memory and IPC ranges created during a TP archive save."""
    global _tracking_peer_memory
    if _tracking_peer_memory:
        return
    _tracking_peer_memory = True
    from torch._C._distributed_c10d import _SymmetricMemory

    original = _SymmetricMemory.rendezvous

    def tracked_rendezvous(*args, **kwargs):
        handle = original(*args, **kwargs)
        tensor = args[0] if args else kwargs.get("tensor")
        record_symm_mem_handle(handle, tensor)
        return handle

    _SymmetricMemory.rendezvous = staticmethod(tracked_rendezvous)


def peer_memory_ranges() -> list[tuple[int, int]]:
    """Return every live symmetric-memory, multicast and CUDA IPC address range."""
    return [*_symm_ranges, *_ipc_ranges.values()]


def _merge_ranges(ranges: Sequence[tuple[int, int]]) -> tuple[list[int], list[int]]:
    ordered = sorted((lo, hi) for lo, hi in ranges if lo < hi)
    if not ordered:
        return [], []
    starts = [ordered[0][0]]
    ends = [ordered[0][1]]
    for lo, hi in ordered[1:]:
        if lo <= ends[-1]:
            if hi > ends[-1]:
                ends[-1] = hi
        else:
            starts.append(lo)
            ends.append(hi)
    return starts, ends


def _addr_in_ranges(addr: int, starts: list[int], ends: list[int]) -> bool:
    if not starts or addr < starts[0] or addr >= ends[-1]:
        return False
    idx = bisect_right(starts, addr) - 1
    return idx >= 0 and addr < ends[idx]


def _hex_touches_ranges(value_hex: str, starts: list[int], ends: list[int]) -> bool:
    if not starts:
        return False
    raw = bytes.fromhex(value_hex)
    usable = len(raw) - (len(raw) % 8)
    for (addr,) in struct.iter_unpack("<Q", raw[:usable]):
        if _addr_in_ranges(addr, starts, ends):
            return True
    return False


def _value_touches_ranges(value, starts: list[int], ends: list[int]) -> bool:
    if not starts or value is None or isinstance(value, bool):
        return False
    if isinstance(value, int):
        return _addr_in_ranges(value, starts, ends)
    if isinstance(value, str):
        if value.startswith(("0x", "0X")):
            try:
                return _addr_in_ranges(int(value, 16), starts, ends)
            except ValueError:
                return False
        return False
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "value_hex" and isinstance(item, str):
                if _hex_touches_ranges(item, starts, ends):
                    return True
            elif _value_touches_ranges(item, starts, ends):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_value_touches_ranges(item, starts, ends) for item in value)
    return False


def _kernel_params_touch_ranges(
    params: dict,
    starts: list[int],
    ends: list[int],
    *,
    skip_index: int | None = None,
) -> bool:
    if not starts:
        return False
    for i, item in enumerate(params.get("kernelParams") or ()):
        if item.get("index", i) == skip_index:
            continue
        value = item.get("value_hex")
        if isinstance(value, str) and _hex_touches_ranges(value, starts, ends):
            return True
    extra = params.get("extra")
    if extra:
        if isinstance(extra, str):
            return _hex_touches_ranges(extra, starts, ends)
        if isinstance(extra, dict) and isinstance(extra.get("value_hex"), str):
            return _hex_touches_ranges(extra["value_hex"], starts, ends)
        # An opaque extra launch buffer cannot be checked against peer ranges.
        return True
    return False


def _mnnvl_workspace(params: dict) -> list[int] | None:
    # Only these two kernels take MnnvlCommArgs as their second argument
    # (trtllm_mnnvl_allreduce_fusion.cuh). The new worker fills the peer table.
    if not _MNNVL_ALLREDUCE.search(params["function_name"]):
        return None
    match params.get("kernelParams"):
        case [_, {"index": 1, "size": 32, "value_hex": value}]:
            return list(struct.unpack("<4Q", bytes.fromhex(value)))
    return None


def captured_workspace(
    root: Path,
    paths: list[str | None],
    *,
    peer_ranges: Sequence[tuple[int, int]] = (),
) -> list[int] | None:
    """Return the MNNVL pointers, [] for no collective, or None for a required capture."""
    starts, ends = _merge_ranges(peer_ranges)
    workspace = []
    for path in paths:
        if path is None:
            continue
        for node in json.loads((root / path).read_bytes())["nodes"]:
            node_type = node["type"]
            if node_type == "EmptyNode":
                continue
            if node_type in ("MemsetNode", "MemcpyNode"):
                if _value_touches_ranges(node.get("params"), starts, ends):
                    return None
                continue
            if node_type != "KernelNode":
                return None
            params = node["params"]
            pointers = _mnnvl_workspace(params)
            if pointers is not None:
                if workspace and workspace != pointers:
                    return None
                if _kernel_params_touch_ranges(params, starts, ends, skip_index=1):
                    return None
                workspace = pointers
                continue
            if _COLLECTIVE.search(params["function_name"]):
                return None
            if _kernel_params_touch_ranges(params, starts, ends):
                return None
    return workspace


def capture_prefix(
    workspaces: list[list[int] | None],
    live: list[int] | None,
    *,
    eager_indices: set[int],
) -> int:
    """Capture through the last incompatible variant to preserve allocation order."""
    for i in reversed(range(len(workspaces))):
        # workspaces.json has three cases. Even an eager SUM cannot make a
        # captured event, unsupported collective or stale peer mapping safe.
        match workspaces[i]:
            case [] if i in eager_indices:
                continue
            case [_, _, _, _] as pointers if pointers == live:
                continue
            case _:
                return i + 1
    return 0
