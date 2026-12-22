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

"""CUDA driver batch copies for stream-ordered Host transfers."""

from __future__ import annotations

import ctypes
from functools import cache

import torch


@cache
def _batch_api():
    # The unversioned CUDA driver symbol retains the CUDA 12.8 ABI (including
    # failIdx), even with a newer runtime. Pass NumPy columns directly: boxing
    # every address as a CUdeviceptr would hold the GIL on the submit thread.
    if torch.version.cuda is None:
        return None
    try:
        from cuda.bindings import driver

        batch = ctypes.CDLL("libcuda.so.1").cuMemcpyBatchAsync
        attributes = driver.CUmemcpyAttributes()
        attributes.srcAccessOrder = (
            driver.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
        )
    except (ImportError, AttributeError, OSError):
        # Older drivers/bindings and non-Linux platforms retain ordinary IO.
        return None
    ptr = ctypes.c_void_p
    batch.argtypes = [
        ptr,
        ptr,
        ptr,
        ctypes.c_size_t,
        ptr,
        ptr,
        ctypes.c_size_t,
        ptr,
        ptr,
    ]
    batch.restype = ctypes.c_int
    return batch, attributes


def supports_duplex(device: torch.device) -> bool:
    return device.type == "cuda" and _batch_api() is not None


def copy_batch(dst, src, sizes, stream):
    batch, attributes = _batch_api()
    index = ctypes.c_size_t(0)
    failed = ctypes.c_size_t()
    error = batch(
        dst.ctypes.data,
        src.ctypes.data,
        sizes.ctypes.data,
        len(sizes),
        attributes.getPtr(),
        ctypes.byref(index),
        1,
        ctypes.byref(failed),
        stream.cuda_stream,
    )
    if error:
        raise RuntimeError(
            f"cuMemcpyBatchAsync failed with {error} at copy {failed.value}"
        )
