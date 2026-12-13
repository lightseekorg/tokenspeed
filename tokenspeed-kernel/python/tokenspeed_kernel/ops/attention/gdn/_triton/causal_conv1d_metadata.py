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

"""Per-forward, layer-shared scheduling for the short causal convolution."""

from dataclasses import dataclass

import torch
from tokenspeed_kernel._triton import tl, triton

CAUSAL_CONV1D_BLOCK_M = 8


# offsets starts CHUNKS int32s into its allocation: its alignment follows the batch
@triton.jit(
    do_not_specialize=["CHUNKS", "SEQUENCES"],
    do_not_specialize_on_alignment=["offsets"],
)
def _refresh_conv_capacity_kernel(
    boundaries,
    batches,
    offsets,
    # Batch-shaped counts stay unspecialized, so every batch shape shares one binary.
    CHUNKS,
    SEQUENCES,
    BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    chunk = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cursor = tl.full((), 0, tl.int32)
    request = tl.full((BLOCK,), -1, tl.int32)
    local = tl.full((BLOCK,), 0, tl.int32)
    for row in range(SEQUENCES):
        length = tl.load(boundaries + row + 1) - tl.load(boundaries + row)
        count = tl.cdiv(length, BLOCK_M).to(tl.int32)
        live = (chunk >= cursor) & (chunk < cursor + count)
        request = tl.where(live, row, request)
        local = tl.where(live, chunk - cursor, local)
        cursor += count
    tl.store(batches + chunk, request, chunk < CHUNKS)
    tl.store(offsets + chunk, local, chunk < CHUNKS)


def refresh_causal_conv1d_capacity_metadata(query_start_loc, metadata, token_capacity):
    """Refresh fixed-capacity conv maps once for all layers in a forward.

    Args:
        query_start_loc: Live device packed boundaries [sequences+1].
        metadata: Writable graph-owned maps with
            ceil(token_capacity / block_m) + sequences - 1 entries each.
        token_capacity: Total packed token capacity, not capacity per sequence.

    Returns:
        None. Inactive programs receive PAD_SLOT_ID (-1), causing the existing
        convolution kernel to exit before its unmasked history loads.
    """
    sequences = query_start_loc.numel() - 1
    chunks = triton.cdiv(token_capacity, metadata.block_m) + sequences - 1
    if (
        metadata.batch_indices.numel() != chunks
        or metadata.chunk_offsets.numel() != chunks
    ):
        raise ValueError("Conv capacity map extent differs from planning capacity")
    _refresh_conv_capacity_kernel[(triton.cdiv(chunks, 256),)](
        query_start_loc,
        metadata.batch_indices,
        metadata.chunk_offsets,
        CHUNKS=chunks,
        SEQUENCES=sequences,
        BLOCK_M=metadata.block_m,
        BLOCK=256,
    )


@dataclass(frozen=True)
class CausalConv1dPrefillMetadata:
    """Program-to-request/chunk maps, read-only while layers consume them.

    Ordinary maps belong to one forward. Capacity maps belong to the graph
    owner and are refreshed in consumer-stream order before the next replay.
    Frozen fields prevent rebinding, not mutation of the tensors' contents.
    Exact prefill maps also retain host boundaries for registered kernels that
    plan from sequence lengths without reading device data back to the host.
    """

    batch_indices: torch.Tensor
    chunk_offsets: torch.Tensor
    block_m: int
    cu_seqlens_cpu: torch.Tensor | None = None


def build_causal_conv1d_capacity_metadata(
    query_start_loc: torch.Tensor, token_capacity: int, block_m: int
) -> CausalConv1dPrefillMetadata:
    """Allocate and initialize a compact, replay-stable convolution schedule.

    Device boundaries partition at most token_capacity tokens. Each request
    can contribute one partial block, so ceil(capacity / block_m) + N - 1
    slots bound the sum of per-request block counts. Unused slots are inert.
    Returns graph-owned maps refreshed in place before each forward.
    """
    sequences = query_start_loc.numel() - 1
    if token_capacity <= 0 or block_m <= 0 or sequences <= 0:
        raise ValueError(
            "Conv capacity requires positive tokens, block size and requests"
        )
    count = triton.cdiv(token_capacity, block_m) + sequences - 1
    indices = torch.empty((2, count), dtype=torch.int32, device=query_start_loc.device)
    metadata = CausalConv1dPrefillMetadata(indices[0], indices[1], block_m)
    refresh_causal_conv1d_capacity_metadata(query_start_loc, metadata, token_capacity)
    return metadata


@triton.jit(do_not_specialize_on_alignment=["chunk_offsets"])
def _build_causal_conv1d_metadata_kernel(
    query_start_loc,
    batch_indices,
    chunk_offsets,
    BLOCK_M: tl.constexpr,
    REQUEST_BLOCK: tl.constexpr,
    STORE_BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    first_chunk = tl.zeros((), query_start_loc.dtype.element_ty)
    for base in range(0, request, REQUEST_BLOCK):
        rows = base + tl.arange(0, REQUEST_BLOCK)
        starts = tl.load(query_start_loc + rows, mask=rows < request, other=0)
        ends = tl.load(query_start_loc + rows + 1, mask=rows < request, other=0)
        first_chunk += tl.sum(tl.cdiv(ends - starts, BLOCK_M))
    start = tl.load(query_start_loc + request)
    end = tl.load(query_start_loc + request + 1)
    count = tl.cdiv(end - start, BLOCK_M)
    offsets = tl.arange(0, STORE_BLOCK)
    for base in range(tl.cdiv(count, STORE_BLOCK)):
        local = base * STORE_BLOCK + offsets
        tl.store(batch_indices + first_chunk + local, request, mask=local < count)
        tl.store(chunk_offsets + first_chunk + local, local, mask=local < count)


def build_causal_conv1d_prefill_metadata(
    query_start_loc: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    block_m: int,
) -> CausalConv1dPrefillMetadata:
    """Build convolution indices once; every layer consumes the same tensors.

    Args:
        query_start_loc: Contiguous int32/int64 device boundaries [requests+1],
            beginning at zero; their differences must equal seq_lens_cpu.
        seq_lens_cpu: CPU integer lengths [requests], from the same metadata
            build as query_start_loc. Used only to size the output, never
            uploaded or read back from the GPU.
        block_m: Tokens per convolution program; also used by the consumer.

    Returns:
        Two exactly sized int32 device index arrays, their block size, and
        host int64 sequence boundaries.
        Storage belongs to this forward, not a mutable cross-forward cache.
        Empty requests produce no programs. CUDA/HIP uses one Triton launch
        with no index-table initialization or H2D; CPU provides a reference.
    """
    if block_m <= 0:
        raise ValueError("convolution block_m must be positive")
    if (
        seq_lens_cpu.device.type != "cpu"
        or seq_lens_cpu.ndim != 1
        or seq_lens_cpu.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("seq_lens_cpu must be a one-dimensional CPU integer tensor")
    if (
        query_start_loc.ndim != 1
        or not query_start_loc.is_contiguous()
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or query_start_loc.numel() != seq_lens_cpu.numel() + 1
    ):
        raise ValueError(
            "query_start_loc must contain one boundary per request plus one"
        )
    lengths = seq_lens_cpu.tolist()
    if any(length < 0 for length in lengths):
        raise ValueError("convolution sequence lengths must be nonnegative")
    counts = [(length + block_m - 1) // block_m for length in lengths]
    num_programs = sum(counts)
    indices = torch.empty(
        (2, num_programs), dtype=torch.int32, device=query_start_loc.device
    )
    cu_seqlens_cpu = torch.empty(len(lengths) + 1, dtype=torch.int64)
    cu_seqlens_cpu[0] = 0
    cu_seqlens_cpu[1:] = torch.cumsum(seq_lens_cpu.to(torch.int64), dim=0)
    metadata = CausalConv1dPrefillMetadata(
        batch_indices=indices[0],
        chunk_offsets=indices[1],
        block_m=block_m,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    if num_programs == 0:
        return metadata
    if query_start_loc.is_cuda:
        _build_causal_conv1d_metadata_kernel[(len(lengths),)](
            query_start_loc,
            metadata.batch_indices,
            metadata.chunk_offsets,
            BLOCK_M=block_m,
            REQUEST_BLOCK=128,
            STORE_BLOCK=256,
        )
    else:
        host_indices = torch.empty((2, num_programs), dtype=torch.int32)
        cursor = 0
        for request, count in enumerate(counts):
            if count > 0:
                host_indices[0, cursor : cursor + count] = request
                host_indices[1, cursor : cursor + count] = torch.arange(
                    count, dtype=torch.int32
                )
                cursor += count
        if query_start_loc.device.type != "cpu":
            indices.copy_(host_indices.pin_memory(), non_blocking=True)
        else:
            indices.copy_(host_indices)
    return metadata
