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

"""GPU tensors next to unmapped memory.

A kernel that reads outside of an operand and drops the value passes every
comparison of results, and stops a server where the operand happens to lie at
the end of a mapped range. A guarded tensor always lies there.
"""

import ctypes
import dataclasses
from typing import Any, Literal

import torch
from tokenspeed_kernel_amd.ops.gfx950._peer_memory import hip_runtime

_PINNED = 1  # hipMemAllocationTypePinned
_DEVICE = 1  # hipMemLocationTypeDevice
_MINIMUM = 0  # hipMemAllocationGranularityMinimum
_READ_WRITE = 3  # hipMemAccessFlagsProtReadWrite


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _Properties(ctypes.Structure):
    # hipMemAllocationProp; the fields after the location stay 0.
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle_type", ctypes.c_int),
        ("location", _Location),
        ("rest", ctypes.c_uint64 * 4),
    ]


class _Access(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


def _call(name: str, *args) -> None:
    error = getattr(hip_runtime(), name)(*args)
    if error:
        raise RuntimeError(f"{name}: {hip_runtime().hipGetErrorString(error).decode()}")


class GuardedMemory:
    """Copies of tensors, each in a memory mapping of its own between addresses
    that are reserved and never mapped. The copies live as long as the process.

    Args:
        device: The GPU of the copies.
        place: Where a tensor lies in its mapping: at its ``"end"``, so that an
            access behind the tensor faults, or at its ``"start"``, so that an
            access in front of it does. On the other side, the rest of the
            tensor's last page is mapped.
    """

    def __init__(self, device: torch.device, *, place: Literal["start", "end"]) -> None:
        if place not in ("start", "end"):
            raise ValueError(f"place {place!r}")
        self.device = device
        self.place = place
        self.location = _Location(_DEVICE, device.index)
        self.properties = _Properties(_PINNED, 0, self.location)
        page = ctypes.c_size_t()
        _call(
            "hipMemGetAllocationGranularity",
            ctypes.byref(page),
            ctypes.byref(self.properties),
            _MINIMUM,
        )
        self.page = page.value

    def _map(self, nbytes: int) -> int:
        """The address of ``nbytes`` (whole pages) between unmapped pages."""
        base, handle = ctypes.c_void_p(), ctypes.c_void_p()
        size, zero = ctypes.c_size_t(nbytes), ctypes.c_ulonglong(0)
        _call(
            "hipMemAddressReserve",
            ctypes.byref(base),
            ctypes.c_size_t(nbytes + 2 * self.page),
            ctypes.c_size_t(0),
            None,
            zero,
        )
        first = ctypes.c_void_p(base.value + self.page)
        _call(
            "hipMemCreate",
            ctypes.byref(handle),
            size,
            ctypes.byref(self.properties),
            zero,
        )
        _call("hipMemMap", first, size, ctypes.c_size_t(0), handle, zero)
        access = _Access(self.location, _READ_WRITE)
        _call("hipMemSetAccess", first, size, ctypes.byref(access), ctypes.c_size_t(1))
        return first.value

    def copy(self, value: Any) -> Any:
        """``value`` with every tensor in it copied: a tensor, or a dict, a
        tuple or a dataclass of values. Anything else stays as it is."""
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return value  # no kernel has an address to read
            nbytes = value.numel() * value.element_size()
            mapped = -(-nbytes // self.page) * self.page
            address = self._map(mapped) + (mapped - nbytes) * (self.place == "end")
            return tensor_at(address, value.shape, value.dtype, self.device).copy_(
                value
            )
        if isinstance(value, dict):
            return {key: self.copy(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(self.copy(item) for item in value)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.replace(
                value,
                **{
                    field.name: self.copy(getattr(value, field.name))
                    for field in dataclasses.fields(value)
                },
            )
        return value


def tensor_at(
    address: int, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """The contiguous tensor at a GPU address that the caller keeps mapped."""
    out = torch.empty(0, dtype=dtype, device=device)
    nbytes = out.new_empty(shape, device="meta").numel() * out.element_size()
    storage = torch._C._construct_storage_from_data_pointer(address, device, nbytes)
    return out.set_(storage, 0, shape)
