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

    execution_device = torch.device(device)
    if execution_device.type == "cpu":
        if backing.device.type != "cpu":
            raise ValueError("CPU zeroing requires host storage")
        for offset, size in ranges:
            backing[offset : offset + size].zero_()
    elif backing.device.type == "cpu":
        from tokenspeed_kernel.ops.kvcache.cute_dsl import (
            cute_dsl_zero_host_byte_ranges,
        )

        cute_dsl_zero_host_byte_ranges(backing, ranges, device=execution_device)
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
    """Copy wave-safe byte ranges within one contiguous uint8 allocation.

    Args:
        backing: Contiguous uint8 allocation; CUDA execution requires pinned
            memory when the allocation is on the host.
        ranges: ``(src_offset, dst_offset, size)`` triples relative to the
            tensor's ``data_ptr``. Destinations must be mutually disjoint and
            disjoint from all sources in the wave.
        device: Execution device. GPU work follows its current stream; callers
            retain host allocations until that work completes. CPU execution
            copies CPU allocations synchronously.
    """
    if not ranges:
        return
    from tokenspeed_kernel.ops.kvcache.cute_dsl import (
        _validate_copy_byte_ranges,
        cute_dsl_copy_host_byte_ranges,
    )

    _validate_copy_byte_ranges(backing, ranges)

    execution_device = torch.device(device)
    if execution_device.type == "cpu":
        if backing.device.type != "cpu":
            raise ValueError("CPU copying requires host storage")
        for src_offset, dst_offset, size in ranges:
            backing[dst_offset : dst_offset + size].copy_(
                backing[src_offset : src_offset + size]
            )
    elif backing.device.type == "cpu":
        cute_dsl_copy_host_byte_ranges(backing, ranges, device=execution_device)
    else:
        for src_offset, dst_offset, size in ranges:
            backing[dst_offset : dst_offset + size].copy_(
                backing[src_offset : src_offset + size]
            )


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
