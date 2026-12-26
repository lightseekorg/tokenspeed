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

"""CuTe DSL launchers for sparse KV residency, with cached dynamic-row executors."""

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_COMPILED = {}


def _ptr(tensor, dtype):
    from cutlass import cute
    from cutlass.cute.runtime import make_ptr

    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=dtype.width // 8
    )


def _is_contiguous_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(strides), strict=True):
        if dim != 1 and stride != expected:
            return False
        expected *= dim
    return True


def _host_row_layout(host, device) -> tuple[int, int, int, int]:
    """Return ``(row_bytes, page_shift, page_mask, host_page_stride_bytes)``.

    Accepts either:
    - 2D+ flat contiguous ``host`` with shape ``(num_rows, *device.shape[1:])``
      (``page_shift=0, page_mask=0, host_page_stride_bytes=row_bytes``), or
    - 3D+ paged strided ``host`` with shape
      ``(num_pages, page_tokens, *device.shape[1:])`` where ``page_tokens`` is
      a power of two, intra-page rows are contiguous, and pages are separated by
      constant ``host_page_stride_bytes = host.stride(0) * host.element_size()``.
    """
    if host.dtype != device.dtype:
        raise ValueError(
            f"host dtype {host.dtype} must match device dtype {device.dtype}"
        )
    row_shape = tuple(device.shape[1:])
    row_elems = device.shape[1:].numel()
    elem_size = device.element_size()
    row_bytes = row_elems * elem_size

    if tuple(host.shape[1:]) == row_shape:
        if not host.is_contiguous():
            raise ValueError("flat host tensor must be contiguous")
        return row_bytes, 0, 0, row_bytes

    if host.ndim == device.ndim + 1 and tuple(host.shape[2:]) == row_shape:
        page_tokens = int(host.shape[1])
        if page_tokens <= 0 or (page_tokens & (page_tokens - 1)) != 0:
            raise ValueError(
                f"paged host tensor requires power-of-two page_tokens, got {page_tokens}"
            )
        page_elems = page_tokens * row_elems
        if host.stride(0) < page_elems or not _is_contiguous_strides(
            (page_tokens, *row_shape), tuple(host.stride()[1:])
        ):
            raise ValueError(
                "paged host tensor requires contiguous intra-page rows and "
                "non-overlapping page stride"
            )
        page_shift = page_tokens.bit_length() - 1
        page_mask = page_tokens - 1
        host_page_stride_bytes = int(host.stride(0)) * elem_size
        return row_bytes, page_shift, page_mask, host_page_stride_bytes

    raise ValueError(
        f"host shape {tuple(host.shape)} is incompatible with device row shape {row_shape}"
    )


def _copy_word(host, device, host_page_stride_bytes: int):
    import cutlass

    row_bytes = device.shape[1:].numel() * device.element_size()
    alignment = row_bytes | host.data_ptr() | device.data_ptr() | host_page_stride_bytes
    if alignment % 16 == 0:
        return 16, cutlass.Uint128
    if alignment % 4 == 0:
        return 4, cutlass.Uint32
    return 1, cutlass.Uint8


def _launch(key, factory, args, device):
    import cuda.bindings.driver as cuda
    from cutlass import cute

    with torch.cuda.device(device):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        cache_key = (device.index, *key)
        compiled = _COMPILED.get(cache_key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"offload CuTe kernel must be warmed before capture: {key}"
                )
            compiled = cute.compile(factory(), *args, stream)
            _COMPILED[cache_key] = compiled
        compiled(*args, stream)


@register_kernel(
    "kvcache",
    "zero_host_byte_ranges",
    name="cute_dsl_zero_host_byte_ranges",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0), vendors=frozenset({"nvidia"})
    ),
    signatures=format_signatures("backing", "dense", {torch.uint8}),
    priority=Priority.PERFORMANT,
)
def cute_dsl_zero_host_byte_ranges(backing, ranges, *, device):
    """Zero pinned-host byte ranges on device's current CUDA stream.

    ``ranges`` contains (offset, size) pairs relative to the contiguous uint8
    ``backing`` view, including its storage offset. The caller owns its lifetime
    through completion. Range counts and sizes do not specialize the kernel.
    This lifecycle operation consumes CPU metadata outside graph capture.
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
    if execution_device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("CuTe host zeroing requires an NVIDIA CUDA device")
    if backing.device.type != "cpu" or not backing.is_pinned():
        raise ValueError("CuTe host zeroing requires pinned host storage")

    import cutlass
    from tokenspeed_kernel.ops.kvcache._cute_dsl.zero import ZeroHostByteRanges

    use_vec16 = backing.data_ptr() % 16 == 0 and all(
        (offset | size) % 16 == 0 for offset, size in ranges
    )
    word_bytes = 16 if use_vec16 else 1
    dtype = cutlass.Uint128 if use_vec16 else cutlass.Uint8
    scaled_ranges = (
        [(offset // 16, size // 16) for offset, size in ranges] if use_vec16 else ranges
    )

    with torch.cuda.device(execution_device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "host range clearing must run outside CUDA graph capture"
            )
        execution_device = torch.device("cuda", torch.cuda.current_device())
        table = (
            torch.tensor(scaled_ranges, dtype=torch.int64)
            .pin_memory()
            .to(execution_device, non_blocking=True)
        )
        tiles = min(
            max(1, (1024 + len(scaled_ranges) - 1) // len(scaled_ranges)),
            (max(size for _, size in scaled_ranges) + 255) // 256,
        )
        _launch(
            ("zero_host_byte_ranges", word_bytes),
            lambda: ZeroHostByteRanges(word_bytes),
            (
                _ptr(backing, dtype),
                _ptr(table, cutlass.Int64),
                cutlass.Int32(len(scaled_ranges)),
                cutlass.Int32(tiles),
            ),
            execution_device,
        )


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


@register_kernel(
    "kvcache",
    "copy_host_byte_ranges",
    name="cute_dsl_copy_host_byte_ranges",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0), vendors=frozenset({"nvidia"})
    ),
    signatures=format_signatures("backing", "dense", {torch.uint8}),
    priority=Priority.PERFORMANT,
)
def cute_dsl_copy_host_byte_ranges(backing, ranges, *, device):
    """Copy wave-safe pinned-host byte ranges on device's current CUDA stream.

    ``ranges`` contains ``(src_offset, dst_offset, size)`` triples relative to
    the contiguous uint8 ``backing`` view, including its storage offset. All
    destinations must be mutually disjoint and disjoint from all sources within
    a single call. Selects 16-byte ``Uint128`` vectorized copies when aligned
    and falls back to 1-byte ``Uint8`` otherwise.
    """
    if not ranges:
        return
    _validate_copy_byte_ranges(backing, ranges)
    execution_device = torch.device(device)
    if execution_device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("CuTe host copying requires an NVIDIA CUDA device")
    if backing.device.type != "cpu" or not backing.is_pinned():
        raise ValueError("CuTe host copying requires pinned host storage")

    import cutlass
    from tokenspeed_kernel.ops.kvcache._cute_dsl.copy_host import CopyHostByteRanges

    use_vec16 = backing.data_ptr() % 16 == 0 and all(
        (src | dst | size) % 16 == 0 for src, dst, size in ranges
    )
    word_bytes = 16 if use_vec16 else 1
    dtype = cutlass.Uint128 if use_vec16 else cutlass.Uint8
    scaled_ranges = (
        [(src // 16, dst // 16, size // 16) for src, dst, size in ranges]
        if use_vec16
        else ranges
    )

    with torch.cuda.device(execution_device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("host range copying must run outside CUDA graph capture")
        execution_device = torch.device("cuda", torch.cuda.current_device())
        table = (
            torch.tensor(scaled_ranges, dtype=torch.int64)
            .pin_memory()
            .to(execution_device, non_blocking=True)
        )
        tiles = min(
            max(1, (1024 + len(scaled_ranges) - 1) // len(scaled_ranges)),
            (max(size for _, _, size in scaled_ranges) + 255) // 256,
        )
        _launch(
            ("copy_host_byte_ranges", word_bytes),
            lambda: CopyHostByteRanges(word_bytes),
            (
                _ptr(backing, dtype),
                _ptr(table, cutlass.Int64),
                cutlass.Int32(len(scaled_ranges)),
                cutlass.Int32(tiles),
            ),
            execution_device,
        )


@register_kernel(
    "kvcache",
    "offload_materialize",
    name="cute_dsl_offload_materialize",
    solution="cute_dsl",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0), vendors=frozenset({"nvidia"})
    ),
    signatures=format_signatures("selected", "dense", {torch.int32, torch.int64}),
    priority=Priority.PERFORMANT,
)
def cute_dsl_offload_materialize(
    topk,
    rids,
    keys,
    current_hot,
    miss_ids,
    miss_dst,
    output,
    host,
    device,
    lru_slots,
    slot_order,
    free_counts,
    miss_counts,
    entry_dest,
    hash_keys,
    hash_owners,
    *,
    hot,
    stride,
    queries,
):
    """Resolve request unions and copy unique misses; preserve selection order.

    History IDs, write destinations and scratch destinations are int64. Final
    attention read mappings may be int32 when the bound hot pool fits that ABI.
    Hash owners, per-request LRU slot indices and counts remain int32.
    Scratch is allocated by the cache storage plan. Each request's miss IDs
    and destinations form a compact prefix of length ``miss_counts``.
    ``entry_dest`` holds canonical destinations; hash arrays are empty for the
    shared-table geometry. Mutates tags/LRU/miss outputs and returns via output.
    """
    if not rids.numel():
        return

    import cutlass
    from tokenspeed_kernel.ops.kvcache._cute_dsl.offload_hash import HashResolve

    topk = topk.contiguous()
    width = topk.shape[-1] * queries
    from tokenspeed_kernel.ops.kvcache.offload import _hash_plan

    reserved = stride - hot
    size, shared, ring_size = _hash_plan(
        queries, topk.shape[-1], hot=hot, reserved=reserved, device=device.device
    )
    arrays = (
        topk,
        rids,
        keys,
        current_hot,
        miss_ids,
        miss_dst,
        output,
        lru_slots,
        slot_order,
        free_counts,
        miss_counts,
        entry_dest,
        hash_keys,
        hash_owners,
    )
    args = (
        tuple(
            _ptr(t, cutlass.Int64 if t.dtype == torch.int64 else cutlass.Int32)
            for t in arrays
        ),
        cutlass.Int32(rids.numel()),
    )
    geometry = (hot, stride, queries, width, size, shared, ring_size)
    _launch(
        ("hash", *geometry, *(t.dtype for t in arrays)),
        lambda: HashResolve(*geometry),
        args,
        device.device,
    )
    cute_dsl_offload_copy_rows_compacted(
        host,
        device,
        miss_ids,
        miss_dst,
        miss_counts,
        batch=rids.numel(),
        width=width,
    )


def cute_dsl_offload_copy_rows(host, device, full_ids, hot_ids, *, writeback):
    """Copy paired rows as integer bytes, including mapped pinned Host memory."""
    import cutlass
    from tokenspeed_kernel.ops.kvcache._cute_dsl.offload_hash import CopyRows

    row_bytes, page_shift, page_mask, host_page_stride_bytes = _host_row_layout(
        host, device
    )
    word, dtype = _copy_word(host, device, host_page_stride_bytes)
    bypass_16b = word == 16
    host_page_stride = (
        host_page_stride_bytes if bypass_16b else host_page_stride_bytes // word
    )
    args = (
        cutlass.Int64(host.data_ptr()) if bypass_16b else _ptr(host, dtype),
        cutlass.Int64(device.data_ptr()) if bypass_16b else _ptr(device, dtype),
        _ptr(
            full_ids, cutlass.Int64 if full_ids.dtype == torch.int64 else cutlass.Int32
        ),
        _ptr(hot_ids, cutlass.Int64 if hot_ids.dtype == torch.int64 else cutlass.Int32),
        cutlass.Int32(full_ids.numel()),
        cutlass.Int32(page_shift),
        cutlass.Int32(page_mask),
        cutlass.Int64(host_page_stride),
    )
    if full_ids.numel():
        _launch(
            ("copy", row_bytes, word, writeback, full_ids.dtype, hot_ids.dtype),
            lambda: CopyRows(row_bytes // word, writeback, bypass_16b),
            args,
            device.device,
        )


def cute_dsl_offload_copy_rows_compacted(
    host, device, miss_ids, miss_dst, miss_counts, *, batch, width
):
    """Copy the first miss_counts[b] pairs in each width-strided request list."""
    if not batch:
        return

    import cutlass
    from tokenspeed_kernel.ops.kvcache._cute_dsl.offload_hash import CopyRowsCompacted

    row_bytes, page_shift, page_mask, host_page_stride_bytes = _host_row_layout(
        host, device
    )
    word, dtype = _copy_word(host, device, host_page_stride_bytes)
    bypass_16b = word == 16
    host_page_stride = (
        host_page_stride_bytes if bypass_16b else host_page_stride_bytes // word
    )
    miss_arrays = (miss_ids, miss_dst, miss_counts)
    args = (
        cutlass.Int64(host.data_ptr()) if bypass_16b else _ptr(host, dtype),
        cutlass.Int64(device.data_ptr()) if bypass_16b else _ptr(device, dtype),
        *(
            _ptr(t, cutlass.Int64 if t.dtype == torch.int64 else cutlass.Int32)
            for t in miss_arrays
        ),
        cutlass.Int32(batch),
        cutlass.Int32(page_shift),
        cutlass.Int32(page_mask),
        cutlass.Int64(host_page_stride),
    )
    _launch(
        ("copy_compacted", row_bytes, word, width, *(t.dtype for t in miss_arrays)),
        lambda: CopyRowsCompacted(row_bytes // word, width, bypass_16b),
        args,
        device.device,
    )


def _metadata(mode, tensors, n, geometry, *, extra):
    import cutlass
    from tokenspeed_kernel.ops.kvcache._cute_dsl.offload_hash import RowMetadata

    types = tuple(
        cutlass.Int64 if t.dtype == torch.int64 else cutlass.Int32 for t in tensors
    )
    args = (
        tuple(_ptr(t, dt) for t, dt in zip(tensors, types, strict=True)),
        cutlass.Int32(n),
        tuple(cutlass.Int32(x) for x in (extra or (0, 0, 0))),
    )
    if n:
        _launch(
            (mode, *geometry, *types),
            lambda: RowMetadata(mode, *geometry),
            args,
            tensors[-1].device,
        )


def current_slots(rids, positions, full, keys, out, *, hot, stride, queries, cyclic):
    """Install current tags and return compute rows before projection writes KV."""
    _metadata(
        "current",
        (rids, positions, full, keys, out),
        full.numel(),
        (hot, stride, queries, cyclic),
        extra=(),
    )


def accepted_ids(full, accepted, out, *, queries):
    """Mask rejected draft history IDs for accepted-prefix write-through."""
    _metadata(
        "accepted", (full, accepted, out), full.numel(), (0, 0, queries, 0), extra=()
    )


def reset_lru(lru_slots, rids, *, hot):
    """Reset all partitions when rids is None, or the supplied request slots."""
    if rids is None:
        _metadata(
            "reset_all", (lru_slots,), lru_slots.numel(), (hot, 0, 0, 0), extra=()
        )
    else:
        _metadata(
            "reset", (rids, lru_slots), rids.numel() * hot, (hot, 0, 0, 0), extra=()
        )


def seed_rows(host, device, keys, seeded, rids, history_rows, hot_rows):
    """Copy backend-resolved seed pairs once, then publish each seeded flag."""
    import cutlass
    from tokenspeed_kernel.ops.kvcache._cute_dsl.offload_hash import SeedRows

    history_rows = history_rows.contiguous()
    hot_rows = hot_rows.contiguous()
    row_bytes, page_shift, page_mask, host_page_stride_bytes = _host_row_layout(
        host, device
    )
    word, dtype = _copy_word(host, device, host_page_stride_bytes)
    bypass_16b = word == 16
    host_page_stride = (
        host_page_stride_bytes if bypass_16b else host_page_stride_bytes // word
    )
    meta_ptrs = tuple(
        _ptr(t, cutlass.Int64 if t.dtype == torch.int64 else cutlass.Int32)
        for t in (keys, seeded, rids, history_rows, hot_rows)
    )
    args = (
        cutlass.Int64(host.data_ptr()) if bypass_16b else _ptr(host, dtype),
        cutlass.Int64(device.data_ptr()) if bypass_16b else _ptr(device, dtype),
        meta_ptrs,
        cutlass.Int32(rids.numel()),
        cutlass.Int32(history_rows.shape[1]),
        cutlass.Int32(page_shift),
        cutlass.Int32(page_mask),
        cutlass.Int64(host_page_stride),
    )
    if rids.numel() and history_rows.shape[1]:
        _launch(
            (
                "seed",
                row_bytes,
                word,
                *(t.dtype for t in (keys, seeded, rids, history_rows, hot_rows)),
            ),
            lambda: SeedRows(row_bytes // word, bypass_16b),
            args,
            device.device,
        )
        _metadata("mark_seeded", (rids, seeded), rids.numel(), (0, 0, 0, 0), extra=())


def seed_locations(
    table, positions, requests, *, page_size, hot, stride, queries, cyclic
):
    """Resolve page rows at the backend boundary, returning history/hot pairs."""
    history = torch.empty(
        (requests.numel(), hot + cyclic), dtype=torch.int64, device=table.device
    )
    hot_rows = torch.empty_like(history)
    _metadata(
        "seed_locations",
        (table, positions, requests, history, hot_rows),
        history.numel(),
        (hot, stride, queries, cyclic),
        extra=(table.stride(0), table.shape[1], page_size),
    )
    return history, hot_rows
