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

"""libascendcl asynchronous SDMA memcpy wrappers."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Sequence
from typing import Literal

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

_POINTER_AND_SIZE_ARE_U64 = (
    ctypes.sizeof(ctypes.c_void_p) == 8 and ctypes.sizeof(ctypes.c_size_t) == 8
)

ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2

ACL_MEM_LOCATION_TYPE_HOST = 0
ACL_MEM_LOCATION_TYPE_DEVICE = 1

# CANN batch memcpy caps per-call descriptor count around 4096 entries.
ACL_MEMCPY_BATCH_MAX_COUNT = 4096

_SIZE_MAX = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1


class _AclrtMemLocation(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("type", ctypes.c_int32),
    ]


class _AclrtMemcpyBatchAttr(ctypes.Structure):
    _fields_ = [
        ("dstLoc", _AclrtMemLocation),
        ("srcLoc", _AclrtMemLocation),
        ("rsv", ctypes.c_uint8 * 16),
    ]


_DstArrayType = ctypes.c_void_p * ACL_MEMCPY_BATCH_MAX_COUNT
_SrcArrayType = ctypes.c_void_p * ACL_MEMCPY_BATCH_MAX_COUNT
_SizeArrayType = ctypes.c_size_t * ACL_MEMCPY_BATCH_MAX_COUNT
_AttrArrayType = _AclrtMemcpyBatchAttr * 1
_AttrIndexArrayType = ctypes.c_size_t * 1


class _BatchScratch(threading.local):
    """Thread-local reusable ctypes descriptor buffers for aclrtMemcpyBatchAsync."""

    def __init__(self) -> None:
        super().__init__()
        self.dst_arr = _DstArrayType()
        self.src_arr = _SrcArrayType()
        self.size_arr = _SizeArrayType()
        self.attrs = _AttrArrayType()
        self.attrs_indexes = _AttrIndexArrayType(0)
        self.fail_index = ctypes.c_size_t(_SIZE_MAX)
        self.fail_index_ptr = ctypes.byref(self.fail_index)


_BATCH_SCRATCH = _BatchScratch()


_ascendcl_lock = threading.Lock()
_ascendcl = None
_batch_async_fn = None
_memcpy_async_fn = None


def _load_ascendcl():
    global _ascendcl, _batch_async_fn, _memcpy_async_fn
    if _ascendcl is not None:
        return _ascendcl, _batch_async_fn, _memcpy_async_fn
    with _ascendcl_lock:
        if _ascendcl is not None:
            return _ascendcl, _batch_async_fn, _memcpy_async_fn
        lib = ctypes.CDLL("libascendcl.so")
        memcpy_async = lib.aclrtMemcpyAsync
        memcpy_async.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        memcpy_async.restype = ctypes.c_int32

        batch_async = getattr(lib, "aclrtMemcpyBatchAsync", None)
        if batch_async is not None:
            batch_async.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
                ctypes.POINTER(_AclrtMemcpyBatchAttr),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
            ]
            batch_async.restype = ctypes.c_int32

        # Publish function pointers before _ascendcl so lock-free readers
        # never observe (lib, None, None).
        _batch_async_fn = batch_async
        _memcpy_async_fn = memcpy_async
        _ascendcl = lib
        return _ascendcl, _batch_async_fn, _memcpy_async_fn


def _check_acl_error(err, *, op_name: str, detail: str = "") -> None:
    code = int(getattr(err, "value", err))
    if code != 0:
        suffix = f" ({detail})" if detail else ""
        raise RuntimeError(f"{op_name} failed with error code {code}{suffix}")


def ascend_memcpy_batch_async(
    *,
    dst_addrs: Sequence[int],
    src_addrs: Sequence[int],
    sizes: Sequence[int],
    direction: Literal["d2h", "h2d"],
    device_id: int,
    stream_ptr: int,
) -> None:
    """Enqueue asynchronous H2D or D2H SDMA copies on an Ascend stream.

    Uses ``aclrtMemcpyBatchAsync`` (chunked to ``ACL_MEMCPY_BATCH_MAX_COUNT``)
    when exported by ``libascendcl.so``, and falls back to ``aclrtMemcpyAsync``
    on CANN builds without the batch symbol.

    Args:
        dst_addrs: Destination byte addresses.
        src_addrs: Source byte addresses.
        sizes: Byte count of each copy pair.
        direction: ``"d2h"`` (Device to Host) or ``"h2d"`` (Host to Device).
        device_id: NPU device index owning the Device addresses.
        stream_ptr: Raw ``aclrtStream`` pointer (already flushed against
            ``torch_npu``'s host task queue via ``stream.npu_stream``).
    """
    count = len(dst_addrs)
    if len(src_addrs) != count or len(sizes) != count:
        raise ValueError("dst_addrs, src_addrs, and sizes must have equal length")
    if direction not in ("d2h", "h2d"):
        raise ValueError(f"unknown Ascend memcpy direction {direction!r}")
    if device_id < 0:
        raise ValueError(f"device_id must be non-negative, got {device_id}")
    if count == 0:
        return

    _, batch_async, memcpy_async = _load_ascendcl()
    stream_arg = ctypes.c_void_p(int(stream_ptr))

    if batch_async is not None:
        scratch = _BATCH_SCRATCH
        attr = scratch.attrs[0]
        if direction == "d2h":
            attr.srcLoc.id = int(device_id)
            attr.srcLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE
            attr.dstLoc.id = 0
            attr.dstLoc.type = ACL_MEM_LOCATION_TYPE_HOST
        else:
            attr.srcLoc.id = 0
            attr.srcLoc.type = ACL_MEM_LOCATION_TYPE_HOST
            attr.dstLoc.id = int(device_id)
            attr.dstLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE

        use_zero_copy_u64 = (
            np is not None
            and _POINTER_AND_SIZE_ARE_U64
            and isinstance(dst_addrs, np.ndarray)
            and isinstance(src_addrs, np.ndarray)
            and isinstance(sizes, np.ndarray)
            and dst_addrs.ndim == 1
            and src_addrs.ndim == 1
            and sizes.ndim == 1
            and dst_addrs.dtype == np.uint64
            and src_addrs.dtype == np.uint64
            and sizes.dtype == np.uint64
            and dst_addrs.flags.c_contiguous
            and src_addrs.flags.c_contiguous
            and sizes.flags.c_contiguous
            and dst_addrs.flags.aligned
            and src_addrs.flags.aligned
            and sizes.flags.aligned
        )
        if use_zero_copy_u64:
            dst_base_ptr = dst_addrs.ctypes.data
            src_base_ptr = src_addrs.ctypes.data
            size_base_ptr = sizes.ctypes.data
            for start in range(0, count, ACL_MEMCPY_BATCH_MAX_COUNT):
                chunk = min(ACL_MEMCPY_BATCH_MAX_COUNT, count - start)
                byte_offset = start * 8
                dst_ptr = ctypes.cast(
                    dst_base_ptr + byte_offset, ctypes.POINTER(ctypes.c_void_p)
                )
                src_ptr = ctypes.cast(
                    src_base_ptr + byte_offset, ctypes.POINTER(ctypes.c_void_p)
                )
                size_ptr = ctypes.cast(
                    size_base_ptr + byte_offset, ctypes.POINTER(ctypes.c_size_t)
                )
                scratch.fail_index.value = _SIZE_MAX
                err = batch_async(
                    dst_ptr,
                    size_ptr,
                    src_ptr,
                    size_ptr,
                    chunk,
                    scratch.attrs,
                    scratch.attrs_indexes,
                    1,
                    scratch.fail_index_ptr,
                    stream_arg,
                )
                _check_acl_error(
                    err,
                    op_name="aclrtMemcpyBatchAsync",
                    detail=(
                        f"chunk_start={start}, chunk_size={chunk}, "
                        f"fail_index={scratch.fail_index.value}"
                    ),
                )
            return

        # Normalize any ndarray inputs to Python ints before assigning into
        # ctypes pointer/size arrays (NumPy scalars raise TypeError on c_void_p).
        if np is not None:
            if isinstance(dst_addrs, np.ndarray):
                dst_addrs = dst_addrs.tolist()
            if isinstance(src_addrs, np.ndarray):
                src_addrs = src_addrs.tolist()
            if isinstance(sizes, np.ndarray):
                sizes = sizes.tolist()
        dst_arr = scratch.dst_arr
        src_arr = scratch.src_arr
        size_arr = scratch.size_arr
        for start in range(0, count, ACL_MEMCPY_BATCH_MAX_COUNT):
            end = min(start + ACL_MEMCPY_BATCH_MAX_COUNT, count)
            chunk = end - start
            if start == 0 and end == count:
                dst_arr[:chunk] = dst_addrs
                src_arr[:chunk] = src_addrs
                size_arr[:chunk] = sizes
            else:
                dst_arr[:chunk] = dst_addrs[start:end]
                src_arr[:chunk] = src_addrs[start:end]
                size_arr[:chunk] = sizes[start:end]
            scratch.fail_index.value = _SIZE_MAX
            err = batch_async(
                dst_arr,
                size_arr,
                src_arr,
                size_arr,
                chunk,
                scratch.attrs,
                scratch.attrs_indexes,
                1,
                scratch.fail_index_ptr,
                stream_arg,
            )
            _check_acl_error(
                err,
                op_name="aclrtMemcpyBatchAsync",
                detail=(
                    f"chunk_start={start}, chunk_size={chunk}, "
                    f"fail_index={scratch.fail_index.value}"
                ),
            )
        return

    kind = (
        ACL_MEMCPY_DEVICE_TO_HOST if direction == "d2h" else ACL_MEMCPY_HOST_TO_DEVICE
    )
    for index, (dst, src, size) in enumerate(zip(dst_addrs, src_addrs, sizes)):
        err = memcpy_async(
            ctypes.c_void_p(int(dst)),
            int(size),
            ctypes.c_void_p(int(src)),
            int(size),
            kind,
            stream_arg,
        )
        _check_acl_error(
            err,
            op_name="aclrtMemcpyAsync",
            detail=f"index={index}, size={size}",
        )


ascend_memcpy_batch_async._accepts_numpy_u64 = True


__all__ = [
    "ACL_MEMCPY_BATCH_MAX_COUNT",
    "ACL_MEMCPY_DEVICE_TO_HOST",
    "ACL_MEMCPY_HOST_TO_DEVICE",
    "ACL_MEM_LOCATION_TYPE_DEVICE",
    "ACL_MEM_LOCATION_TYPE_HOST",
    "ascend_memcpy_batch_async",
]
