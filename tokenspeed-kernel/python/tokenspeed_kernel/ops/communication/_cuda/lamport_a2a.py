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

"""TokenSpeed bit-preserving, intra-node Lamport A2A.

CUDA C++ expresses the system-scoped 64-bit packet transactions explicitly.
Projection callers own topology admission, padding and NCCL fallback.

Packet and chunk exchange support 2, 4 or 8 NVLink-connected GPUs per process
group. Peer indexing specializes for the group size, with no implicit fallback.
"""

from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
from tokenspeed_kernel.ops.communication._cuda.symmetric_memory import (
    empty_owned_symmetric,
)
from tokenspeed_kernel.ops.communication.fabric import group_has_fabric, host_identity
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.op_profile import OpProfile, profile_function
from tokenspeed_kernel.profile_communication import record_communication_route
from tokenspeed_kernel.registry import register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import persistent_workspace_region


class TokenSpeedA2ALamportState:
    """Persistent TP2/4/8 scratch, initialized collectively before graph capture.

    The supplied process group must contain 2, 4 or 8 GPUs, irrespective
    of the total number of GPUs in the job.

    All ranks must call in the same order, with equal physical shapes, on one
    serialized stream. Outputs are borrowed unless the caller supplies storage.
    Empty logical owners must participate using zero-padded physical rows.
    Three generations protect readers from faster peers; each 64-bit packet
    embeds a 32-bit epoch and 32 payload bits, preserving signed zero and NaN
    payloads exactly.
    """

    def __init__(self, group, max_rows, channels, device, blocks):
        # The finalizer also runs if setup fails partway through.
        self.handle = self.chunk_handle = self.chunk_flag_handle = None

        from tokenspeed_kernel.thirdparty.flashinfer.jit import build_cuda_module

        contracts = [None] * group.size()
        dist.all_gather_object(
            contracts, (host_identity(), max_rows, channels, blocks), group=group
        )
        if any(contract[1:] != contracts[0][1:] for contract in contracts):
            raise ValueError(
                "A2A requires identical capacity, channels, and grid on all ranks"
            )
        if len({contract[0] for contract in contracts}) > 1 and not group_has_fabric(
            dist.get_process_group_ranks(group)
        ):
            raise ValueError("Cross-node A2A requires NVLink fabric on every rank")
        self.tp_size = group.size()
        if (
            self.tp_size not in (2, 4, 8)
            or max_rows < 1
            or channels < 2 * self.tp_size
            or channels % (2 * self.tp_size)
        ):
            raise ValueError(
                "Requires TP2/4/8, positive capacity, and two-BF16-aligned shards"
            )
        self.words = max_rows * channels // 2
        if 3 * self.words + 2 * self.tp_size > 2**31 - 1:
            raise ValueError("A2A workspace exceeds 32-bit indexing")
        if (
            not 1
            <= blocks
            <= torch.cuda.get_device_properties(device).multi_processor_count
        ):
            raise ValueError("Grid must be positive and no larger than the SM count")
        self.group = group
        self.rank = group.rank()
        self.ranks = tuple(dist.get_process_group_ranks(group))
        self.group_name = f"lamport_a2a:tp={self.tp_size}"
        self.max_rows = max_rows
        self.channels = channels
        self.blocks = blocks
        self.chunk_threshold_bytes = None
        self.chunk_scratch = self.chunk_peers = None
        self.chunk_flags = self.chunk_flag_peers = None
        self.chunk_control = self.chunk_module = None
        self.fp8_output = self.fp8_scales = None
        self.chunk_capacity = self.words // 2
        with torch.inference_mode(False):
            self.scratch = empty_owned_symmetric(
                (3 * self.words + 2 * self.tp_size,), dtype=torch.int64, device=device
            )
        self.scratch.zero_()
        # Rendezvous retains GPU pointer tables in addition to the visible tensors.
        with persistent_workspace_region():
            self.handle = symm.rendezvous(self.scratch, group=group)
            self.peers = torch.tensor(
                [
                    self.handle.get_buffer(
                        r, self.scratch.shape, self.scratch.dtype
                    ).data_ptr()
                    for r in range(self.tp_size)
                ],
                dtype=torch.int64,
                device=device,
            )
            self.control = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=device)
            self.output = torch.empty(
                max_rows * channels, dtype=torch.bfloat16, device=device
            )
        self.module = build_cuda_module(
            "tokenspeed_lamport_a2a_v4",
            [Path(__file__).with_name("lamport_a2a.cu")],
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def __del__(self) -> None:
        # Keep scratch tensors alive while PyTorch drops the peer mappings.
        # Freeing scratch first can abort during multicast unbind in Torch 2.9.
        self.handle = None
        self.chunk_handle = None
        self.chunk_flag_handle = None

    def prepare_fp8_quantization(self):
        """Allocate borrowed FP8 values and MN-major FP32 scales before capture.

        Only the forward [M,K] -> [TP*M,K/TP] exchange is quantized. Every
        channel shard must contain complete 128-element quantization groups.
        Packet/chunk storage and generations remain shared with BF16 calls.
        """
        if self.channels % (128 * self.tp_size):
            raise ValueError("Fused A2A quantization requires 128-aligned shards")
        if self.fp8_output is not None:
            return
        padded_rows = (self.tp_size * self.max_rows + 3) // 4 * 4
        self.fp8_output = torch.empty(
            (padded_rows, self.channels // self.tp_size),
            dtype=torch.float8_e4m3fn,
            device=self.output.device,
        )
        self.fp8_scales = torch.empty(
            padded_rows * (self.channels // self.tp_size // 128),
            dtype=torch.float32,
            device=self.output.device,
        )

    def prepare_chunk_exchange(self, threshold_bytes):
        """Collectively enable vectorized chunk publication before capture.

        Inputs at least threshold_bytes use chunk flags; smaller inputs retain
        the packet kernel. All peers must agree. Channel shards must be aligned
        to eight BF16 values. Separate scratch/generations ensure chunk payloads
        are never interpreted as packet readiness tags after a size transition.
        Extra scratch is three payload buffers plus per-CTA flags.
        """
        from tokenspeed_kernel.thirdparty.flashinfer.jit import build_cuda_module

        thresholds = [None] * self.group.size()
        dist.all_gather_object(thresholds, threshold_bytes, group=self.group)
        if any(value != threshold_bytes for value in thresholds):
            raise ValueError("All A2A peers must agree on the chunk threshold")
        if threshold_bytes <= 0 or self.channels % (8 * self.tp_size):
            raise ValueError(
                "Chunk exchange requires a positive threshold and eight-BF16-aligned shards"
            )
        if self.chunk_threshold_bytes is not None:
            if self.chunk_threshold_bytes != threshold_bytes:
                raise ValueError("A prepared chunk threshold cannot be changed")
            return
        device = self.output.device
        with torch.inference_mode(False):
            self.chunk_scratch = empty_owned_symmetric(
                (3 * self.chunk_capacity,), dtype=torch.int64, device=device
            )
            self.chunk_flags = empty_owned_symmetric(
                (3 * self.tp_size * self.blocks,), dtype=torch.int64, device=device
            )
        self.chunk_flags.zero_()
        with persistent_workspace_region():
            self.chunk_handle = symm.rendezvous(self.chunk_scratch, group=self.group)
            self.chunk_flag_handle = symm.rendezvous(self.chunk_flags, group=self.group)
            self.chunk_peers = torch.tensor(
                [
                    self.chunk_handle.get_buffer(
                        r, self.chunk_scratch.shape, torch.int64
                    ).data_ptr()
                    for r in range(self.tp_size)
                ],
                dtype=torch.int64,
                device=device,
            )
            self.chunk_flag_peers = torch.tensor(
                [
                    self.chunk_flag_handle.get_buffer(
                        r, self.chunk_flags.shape, torch.int64
                    ).data_ptr()
                    for r in range(self.tp_size)
                ],
                dtype=torch.int64,
                device=device,
            )
            self.chunk_control = torch.tensor([1, 0], dtype=torch.int64, device=device)
        self.chunk_module = build_cuda_module(
            "tokenspeed_chunk_a2a_v4",
            [Path(__file__).with_name("chunk_a2a.cu")],
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=self.group)
        self.chunk_threshold_bytes = threshold_bytes


def _state_buffers(state):
    return (
        state.output,
        state.scratch,
        state.control,
        state.peers,
        state.chunk_scratch,
        state.chunk_flags,
        state.chunk_control,
        state.chunk_peers,
        state.chunk_flag_peers,
        state.fp8_output,
        state.fp8_scales,
    )


def _tensor_range(tensor: torch.Tensor) -> tuple[torch.device, int, int]:
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return tensor.device, start, start + storage.nbytes()


def _ranges_overlap(
    tensor: torch.Tensor, buffers: tuple[torch.Tensor | None, ...]
) -> bool:
    device, start, end = _tensor_range(tensor)
    if start == end:
        return False
    for buf in buffers:
        if buf is None:
            continue
        bdev, bstart, bend = _tensor_range(buf)
        if bdev == device and bstart < bend and start < bend and bstart < end:
            return True
    return False


@register_kernel(
    family="communication",
    mode="stateful_all_to_all",
    name="cuda_tokenspeed_a2a_lamport",
    solution="cuda",
    signatures=format_signatures(("inputs",), "dense", {torch.bfloat16}),
)
@profile_function(
    "communication",
    "lamport_a2a",
    implementation="cuda_tokenspeed_a2a_lamport",
    profile=OpProfile(
        "lamport_a2a.v1",
        scalar_args=("state.tp_size", "state.channels", "inverse"),
    ),
)
def tokenspeed_a2a_lamport(state, inputs, inverse, out: torch.Tensor | None):
    """Exchange BF16 channel shards while preserving every input bit.

    Forward: [M,K] -> [TP*M,K/TP]. Inverse: [TP*M,K/TP] -> [M,K].
    inputs must be contiguous BF16 with a 16-byte-aligned address.
    state owns persistent scratch; inverse explicitly chooses layout.
    out=None returns borrowed state.output, valid until the next call. A supplied
    out must have the exact result shape, be contiguous BF16 on the same device,
    and have a 16-byte-aligned address without aliasing inputs or state storage.
    The kernel writes directly into out and returns it, without an extra copy.
    Every peer must use the same shape/direction on one serialized stream.
    Keep state and output storage alive until their queued consumers finish.
    """
    if inputs.ndim != 2:
        raise ValueError("A2A input must be a matrix")
    record_communication_route(
        ranks=state.ranks,
        group_name=state.group_name,
        backend="tokenspeed",
        workspace="symm_mem",
        algorithm="all_to_all",
        protocol="lamport",
    )
    buffers = _state_buffers(state)
    if _ranges_overlap(inputs, buffers):
        raise ValueError("Input must not alias A2A state storage")
    size = state.tp_size
    rows = inputs.shape[0] // size if inverse else inputs.shape[0]
    shape = (size * rows, state.channels // size) if inverse else (rows, state.channels)
    if (
        tuple(inputs.shape) != shape
        or not 1 <= rows <= state.max_rows
        or inputs.dtype != torch.bfloat16
        or inputs.device != state.output.device
        or not inputs.is_contiguous()
        or inputs.data_ptr() % 16
    ):
        raise ValueError(
            "Input shape, dtype, device, contiguity, or 16-byte alignment "
            "violates the A2A contract"
        )
    result_shape = (
        (rows, state.channels) if inverse else (size * rows, state.channels // size)
    )
    if out is None:
        output = state.output[: inputs.numel()].view(result_shape)
    else:
        if (
            tuple(out.shape) != result_shape
            or out.dtype != torch.bfloat16
            or out.device != inputs.device
            or not out.is_contiguous()
            or out.data_ptr() % 16
        ):
            raise ValueError(
                "Output must match the A2A result shape, dtype, device, "
                "contiguity, and 16-byte alignment"
            )
        # A separate destination preserves ownership across subsequent calls.
        # Reject shared storage conservatively, including protocol metadata.
        if _ranges_overlap(out, (inputs, *buffers)):
            raise ValueError("Output must not alias A2A inputs or state storage")
        output = out
    if (
        state.chunk_threshold_bytes is not None
        and inputs.numel() * inputs.element_size() >= state.chunk_threshold_bytes
    ):
        state.chunk_module.exchange_chunk(
            state.chunk_flag_peers,
            inputs,
            output,
            state.chunk_peers,
            state.chunk_control,
            state.chunk_scratch,
            state.chunk_flags,
            state.chunk_capacity,
            rows,
            state.channels,
            state.rank,
            state.blocks,
            inverse,
            pdl_enabled(),
        )
        return output
    state.module.exchange(
        inputs,
        output,
        state.peers,
        state.control,
        state.scratch,
        state.words,
        rows,
        state.channels,
        state.rank,
        state.blocks,
        inverse,
        pdl_enabled(),
    )
    return output


@register_kernel(
    family="communication",
    mode="stateful_all_to_all_fp8_quantize",
    name="cuda_tokenspeed_a2a_lamport_fp8_quantize",
    solution="cuda",
    signatures=format_signatures(("inputs",), "dense", {torch.bfloat16}),
)
@profile_function(
    "communication",
    "lamport_a2a_fp8_quantize",
    implementation="cuda_tokenspeed_a2a_lamport_fp8_quantize",
    profile=OpProfile(
        "lamport_a2a.v1",
        scalar_args=("state.tp_size", "state.channels"),
    ),
)
def tokenspeed_a2a_lamport_fp8_quantize(state, inputs):
    """Exchange BF16 shards and quantize ready 128-element groups in one kernel.

    Args:
        state: TokenSpeedA2ALamportState with FP8 buffers prepared before capture.
        inputs: Contiguous BF16 [M,K], with equal positive physical M on all peers.

    Returns:
        Borrowed FP8 [P,K/TP] and MN-major FP32 scales [K/(128*TP),P], where
        P=round_up(TP*M,4). Padding is zero/one, matching the prepared quantizer.
        Buffers last until the next quantized call. Ordinary stream ordering
        suffices; no external tile-readiness protocol or quantization is needed.
    """
    if (
        state.fp8_output is None
        or inputs.ndim != 2
        or inputs.dtype != torch.bfloat16
        or inputs.device != state.output.device
        or not inputs.is_contiguous()
        or inputs.shape[1] != state.channels
        or not 0 < inputs.shape[0] <= state.max_rows
        or inputs.data_ptr() % 16
    ):
        raise ValueError("Invalid fused A2A quantization input or unprepared state")
    if _ranges_overlap(inputs, _state_buffers(state)):
        raise ValueError("Fused A2A input must not alias state storage")
    record_communication_route(
        ranks=state.ranks,
        group_name=state.group_name,
        backend="tokenspeed",
        workspace="symm_mem",
        algorithm="all_to_all",
        protocol="lamport",
    )
    rows = inputs.shape[0]
    padded_rows = (state.tp_size * rows + 3) // 4 * 4
    values = state.fp8_output[:padded_rows]
    scale_count = padded_rows * (state.channels // state.tp_size // 128)
    scales = state.fp8_scales[:scale_count].view(-1, padded_rows)
    if (
        state.chunk_threshold_bytes is not None
        and inputs.numel() * inputs.element_size() >= state.chunk_threshold_bytes
    ):
        state.chunk_module.exchange_chunk_fp8(
            state.chunk_flag_peers,
            inputs,
            values,
            scales,
            state.chunk_peers,
            state.chunk_control,
            state.chunk_scratch,
            state.chunk_flags,
            state.chunk_capacity,
            rows,
            state.channels,
            state.rank,
            state.blocks,
            pdl_enabled(),
        )
    else:
        state.module.exchange_fp8(
            inputs,
            values,
            scales,
            state.peers,
            state.control,
            state.scratch,
            state.words,
            rows,
            state.channels,
            state.rank,
            state.blocks,
            pdl_enabled(),
        )
    return values, scales


@register_kernel(
    family="communication",
    mode="stateful_all_to_all_fp8",
    name="cuda_tokenspeed_a2a_lamport_fp8",
    solution="cuda",
    signatures=format_signatures(("inputs",), "dense", {torch.float8_e4m3fn}),
)
@profile_function(
    "communication",
    "lamport_a2a_fp8",
    implementation="cuda_tokenspeed_a2a_lamport_fp8",
    profile=OpProfile(
        "lamport_a2a.v1",
        scalar_args=("state.tp_size", "state.channels", "rows"),
    ),
)
def tokenspeed_a2a_lamport_fp8(state, inputs, input_scales, rows):
    """Exchange prequantized row shards and per-128 scales in one kernel.

    Args:
        state: Collectively prepared TokenSpeedA2ALamportState.
        inputs: Contiguous, four-byte-aligned E4M3 [local_rows,K].
        input_scales: Contiguous FP32 [local_rows,K/128], preserved bit for bit.
        rows: Common positive physical rows per owner, at least local_rows.
            Unequal and empty owners publish zero padding inside the kernel.

    Returns:
        Borrowed E4M3 [TP*rows,K/TP] and row-major FP32 scales
        [TP*rows,K/(128*TP)]. Both share state.output and remain valid until
        the next exchange. No quantization or additional preparation is needed.
        Each shard must contain complete 128-element groups.
    """
    if (
        state.channels % (128 * state.tp_size)
        or inputs.ndim != 2
        or inputs.dtype != torch.float8_e4m3fn
        or inputs.device != state.output.device
        or not inputs.is_contiguous()
        or inputs.data_ptr() % 4
        or inputs.shape[1] != state.channels
        or not 0 < rows <= state.max_rows
        or not 0 <= inputs.shape[0] <= rows
        or input_scales.shape != (inputs.shape[0], state.channels // 128)
        or input_scales.dtype != torch.float32
        or input_scales.device != inputs.device
        or not input_scales.is_contiguous()
    ):
        raise ValueError("Prequantized A2A requires FP8 row inputs and per-128 scales")
    buffers = _state_buffers(state)
    if any(_ranges_overlap(t, buffers) for t in (inputs, input_scales)):
        raise ValueError("Prequantized A2A inputs must not alias state storage")
    record_communication_route(
        ranks=state.ranks,
        group_name=state.group_name,
        backend="tokenspeed",
        workspace="symm_mem",
        algorithm="all_to_all",
        protocol="lamport",
    )
    # Values and scales together need less space than the BF16 output. Views
    # share the existing lifetime without adding another persistent allocation.
    count = rows * state.channels
    storage = state.output.view(torch.uint8)
    values = (
        storage[:count]
        .view(torch.float8_e4m3fn)
        .view(state.tp_size * rows, state.channels // state.tp_size)
    )
    scales = (
        storage[count : count + count // 128 * 4]
        .view(torch.float32)
        .view(state.tp_size * rows, state.channels // (128 * state.tp_size))
    )
    state.module.exchange_prequantized(
        inputs,
        input_scales,
        values,
        scales,
        state.peers,
        state.control,
        state.scratch,
        state.words,
        rows,
        state.channels,
        state.rank,
        state.blocks,
        pdl_enabled(),
    )
    return values, scales
