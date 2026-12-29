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

"""KV cache kernel entry points."""

import functools

import torch


def fp4_kv_head_dim(row_bytes: int, *, inline_scales: bool) -> int:
    """Return the logical width of an E2M1 cache head from its storage width."""
    if not inline_scales:
        return row_bytes * 2
    # Every 16 channels occupy eight payload bytes and one scale byte.
    blocks, remainder = divmod(row_bytes, 9)
    if remainder or not blocks:
        raise ValueError("inline FP4 KV requires nine bytes per 16 channels")
    return blocks * 16


def valid_fp4_kv_layout(
    k: torch.Tensor,
    v: torch.Tensor,
    k_scale: torch.Tensor | float | None,
    v_scale: torch.Tensor | float | None,
    *,
    head_dim: int,
) -> bool:
    """Check FP4 row metadata. Two absent scale planes select inline scales."""
    if (
        head_dim <= 0
        or head_dim % 16
        or k.ndim != 3
        or v.shape != k.shape
        or k.shape[1] <= 0
        or any(
            x.dtype != torch.uint8 or x.device != k.device or x.stride(-1) != 1
            for x in (k, v)
        )
    ):
        return False
    payload_bytes, scale_bytes = head_dim // 2, head_dim // 16
    if k_scale is None and v_scale is None:
        return k.shape[-1] == payload_bytes + scale_bytes
    return (
        k.shape[-1] == payload_bytes
        and k.shape[0] % 4 == 0
        and all(
            isinstance(x, torch.Tensor)
            and x.shape == (*k.shape[:2], scale_bytes)
            and x.dtype == torch.uint8
            and x.device == k.device
            and x.stride(-1) == 1
            for x in (k_scale, v_scale)
        )
    )


def _resolve_execution_device(device: str | torch.device) -> torch.device:
    execution_device = torch.device(device)
    if execution_device.type != "cpu" and execution_device.index is None:
        return torch.device(
            execution_device.type,
            torch.get_device_module(execution_device).current_device(),
        )
    return execution_device


def _validate_copy_byte_ranges(
    backing: torch.Tensor, ranges: list[tuple[int, int, int]]
) -> None:
    if backing.dtype != torch.uint8 or not backing.is_contiguous():
        raise ValueError("backing must be a contiguous uint8 tensor")
    backing_bytes = backing.numel()
    for src_offset, dst_offset, size in ranges:
        if (
            src_offset < 0
            or dst_offset < 0
            or size <= 0
            or src_offset + size > backing_bytes
            or dst_offset + size > backing_bytes
        ):
            raise ValueError("ranges must be non-empty and lie within backing")
    # O(N log N) wave-safety check: destinations must be mutually disjoint and
    # no destination may overlap any source within the same wave.
    dst_intervals = sorted((dst, dst + size) for _, dst, size in ranges)
    for index in range(1, len(dst_intervals)):
        if dst_intervals[index - 1][1] > dst_intervals[index][0]:
            raise ValueError("copy ranges must have non-overlapping destinations")
    src_intervals = sorted((src, src + size) for src, _, size in ranges)
    s_idx = 0
    d_idx = 0
    while s_idx < len(src_intervals) and d_idx < len(dst_intervals):
        s_start, s_end = src_intervals[s_idx]
        d_start, d_end = dst_intervals[d_idx]
        if s_start < d_end and d_start < s_end:
            raise ValueError(
                "copy ranges must not overlap sources and destinations within one wave"
            )
        if s_end <= d_end:
            s_idx += 1
        else:
            d_idx += 1


@functools.cache
def _supports_host_byte_ops(device_type: str, platform) -> bool:
    if device_type != ("npu" if platform.is_npu else "cuda"):
        return False
    from tokenspeed_kernel.ops.kvcache import cute_dsl  # noqa: F401
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    registry = KernelRegistry.get()
    signature = format_signature(backing=dense_tensor_format(torch.uint8))
    return all(
        bool(
            registry.get_for_operator(
                "kvcache", mode, platform=platform, format_signature=signature
            )
        )
        for mode in ("zero_host_byte_ranges", "copy_host_byte_ranges")
    )


def supports_host_byte_ops(device: str | torch.device) -> bool:
    """Return whether registered GPU host byte-range kernels support ``device``."""
    device_type = torch.device(device).type
    if device_type == "cpu":
        return False
    from tokenspeed_kernel.platform import current_platform

    try:
        platform = current_platform()
    except RuntimeError:
        return False
    return _supports_host_byte_ops(device_type, platform)


def _dispatch_host_byte_op(
    mode: str,
    backing: torch.Tensor,
    ranges: list[tuple[int, ...]],
    execution_device: torch.device,
) -> None:
    from tokenspeed_kernel.ops.kvcache import cute_dsl  # noqa: F401
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    kernel = select_kernel(
        "kvcache",
        mode,
        format_signature(backing=dense_tensor_format(backing.dtype)),
    )
    kernel(backing, ranges, device=execution_device)


def zero_byte_ranges(
    backing: torch.Tensor, ranges: list[tuple[int, int]], *, device: str | torch.device
) -> None:
    """Zero byte ranges using the allocation's placement and execution device.

    Args:
        backing: Contiguous uint8 allocation; CUDA execution requires pinned
            memory when the allocation is on the host.
        ranges: (byte offset, byte count) pairs relative to the tensor's data_ptr.
        device: Execution device. GPU work follows its current stream; callers
            retain host allocations until that work completes. CPU execution
            clears CPU allocations synchronously.
    """
    if not ranges:
        return
    if backing.dtype != torch.uint8 or not backing.is_contiguous():
        raise ValueError("backing must be a contiguous uint8 tensor")
    if any(
        offset < 0 or size <= 0 or offset + size > backing.numel()
        for offset, size in ranges
    ):
        raise ValueError("ranges must be non-empty and lie within backing")

    execution_device = _resolve_execution_device(device)
    if execution_device.type == "cpu":
        if backing.device.type != "cpu":
            raise ValueError("CPU zeroing requires host storage")
        for offset, size in ranges:
            backing[offset : offset + size].zero_()
    elif backing.device.type == "cpu":
        _dispatch_host_byte_op(
            "zero_host_byte_ranges", backing, ranges, execution_device
        )
    else:
        from tokenspeed_kernel.ops.kvcache.triton import (
            zero_byte_ranges as zero_device_byte_ranges,
        )

        zero_device_byte_ranges(backing, ranges)


def copy_byte_ranges(
    backing: torch.Tensor,
    ranges: list[tuple[int, int, int]],
    *,
    device: str | torch.device,
) -> None:
    """Copy wave-safe byte ranges within one contiguous uint8 host allocation.

    Args:
        backing: Contiguous uint8 host allocation; CUDA execution requires
            pinned memory.
        ranges: ``(src_offset, dst_offset, size)`` triples relative to the
            tensor's ``data_ptr``. Destinations must be mutually disjoint and
            disjoint from all sources in the wave.
        device: Execution device. GPU work follows its current stream; callers
            retain host allocations until that work completes. CPU execution
            copies CPU allocations synchronously.
    """
    if not ranges:
        return
    if backing.device.type != "cpu":
        raise ValueError("copy_byte_ranges requires host storage")
    _validate_copy_byte_ranges(backing, ranges)

    execution_device = _resolve_execution_device(device)
    if execution_device.type == "cpu":
        for src_offset, dst_offset, size in ranges:
            backing[dst_offset : dst_offset + size].copy_(
                backing[src_offset : src_offset + size]
            )
        return
    _dispatch_host_byte_op("copy_host_byte_ranges", backing, ranges, execution_device)


def zero_page_groups(backing, groups):
    """Clear validated pages across monolithic arena groups, on the current stream.

    Each group supplies its host page IDs, device field descriptor table and
    maximum field size. The arena owns the backing bytes and field tables.
    """
    from tokenspeed_kernel.ops.kvcache import triton  # noqa: F401
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    kernel = select_kernel(
        "kvcache",
        "zero_page_groups",
        format_signature(backing=dense_tensor_format(backing.dtype)),
    )
    kernel(backing, groups)
