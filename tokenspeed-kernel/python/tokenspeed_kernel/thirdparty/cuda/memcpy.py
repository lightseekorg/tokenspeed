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

"""CUDA runtime asynchronous DMA wrappers (``cudaMemcpyBatchAsync`` / ``cudaMemcpyAsync``)."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Literal

import torch

_batch_disabled = False


@functools.cache
def _load_cudart():
    try:
        import cuda.bindings.runtime as cudart
    except ImportError:
        return None
    try:
        attr = cudart.cudaMemcpyAttributes()
        attr.srcAccessOrder = (
            cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
        )
        attr.flags = cudart.cudaMemcpyFlags.cudaMemcpyFlagPreferOverlapWithCompute
        batch_attrs = [attr]
    except AttributeError:
        batch_attrs = None
    return cudart, batch_attrs


def cuda_memcpy_batch_async(
    *,
    dst_addrs: Sequence[int],
    src_addrs: Sequence[int],
    sizes: Sequence[int],
    direction: Literal["d2h", "h2d"],
    device: torch.device,
    stream,
) -> bool:
    """Enqueue async CUDA DMA via ``cudaMemcpyBatchAsync`` with ``cudaMemcpyAsync`` fallback."""
    global _batch_disabled
    loaded = _load_cudart()
    if loaded is None:
        return False
    cudart, batch_attrs = loaded
    count = len(sizes)
    if len(dst_addrs) != count or len(src_addrs) != count:
        raise ValueError("dst_addrs, src_addrs, and sizes must have equal length")
    if direction not in ("d2h", "h2d"):
        raise ValueError(f"unknown CUDA memcpy direction {direction!r}")
    if count == 0:
        return True

    ok = cudart.cudaError_t.cudaSuccess
    with torch.cuda.device(device):
        active = stream if stream is not None else torch.cuda.current_stream(device)
        stream_ptr = int(active.cuda_stream)
        if batch_attrs is not None and not _batch_disabled and count > 1 and stream_ptr:
            try:
                res = cudart.cudaMemcpyBatchAsync(
                    dst_addrs, src_addrs, sizes, count, batch_attrs, [0], 1, stream_ptr
                )
            except (AttributeError, TypeError):
                _batch_disabled = True
            else:
                err = res[0] if isinstance(res, tuple) else res
                fail_idx = res[1] if isinstance(res, tuple) and len(res) > 1 else None
                if err == ok:
                    return True
                if err in (
                    cudart.cudaError_t.cudaErrorNotSupported,
                    cudart.cudaError_t.cudaErrorCallRequiresNewerDriver,
                ):
                    cudart.cudaGetLastError()
                    _batch_disabled = True
                else:
                    suffix = f" (fail_idx={fail_idx})" if fail_idx is not None else ""
                    raise RuntimeError(f"cudaMemcpyBatchAsync failed: {err}{suffix}")

        kind = (
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
            if direction == "d2h"
            else cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        )
        for dst, src, size in zip(dst_addrs, src_addrs, sizes, strict=True):
            res = cudart.cudaMemcpyAsync(dst, src, size, kind, stream_ptr)
            err = res[0] if isinstance(res, tuple) else res
            if err != ok:
                raise RuntimeError(f"cudaMemcpyAsync failed: {err}")
    return True


__all__ = ["cuda_memcpy_batch_async"]
