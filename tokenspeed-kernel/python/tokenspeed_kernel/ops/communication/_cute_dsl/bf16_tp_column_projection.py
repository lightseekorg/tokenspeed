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

"""Symmetric storage and compiled launches of the BF16 TP4 column projection."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass.cute.runtime import from_dlpack
from tokenspeed_kernel.ops.communication._cuda.symmetric_memory import (
    empty_owned_symmetric,
)
from tokenspeed_kernel.ops.communication._cute_dsl.bf16_tp_column_projection_kernel import (
    CHUNK_K,
    CONTROL_WORDS,
    GROUP_K,
    MAX_GROUPS,
    PEER_INPUTS,
    RANK,
    ROW_ALIGN,
    TP_SIZE,
    Bf16TPColumnProjectionKernel,
)

# Token tile widths; the MMA tile is 256 weight rows by one of these.
TILE_N_CHOICES = (64, 96, 128, 160, 192, 224, 256)


def _aligned_rows(rows: int) -> int:
    return (rows + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN


def pick_tile_n(shard_rows: int, packed_tokens: int, num_clusters: int) -> int:
    """Smallest token tile with no more GEMM waves than the largest tile.

    Each wave gives every 2-CTA cluster one 256 x tile_n tile; at the fewest
    waves, a narrower tile shortens each one.
    """
    m_tiles = -(-shard_rows // 256)
    waves = {
        n: -(-m_tiles * -(-packed_tokens // n) // num_clusters) for n in TILE_N_CHOICES
    }
    return min(n for n in TILE_N_CHOICES if waves[n] == waves[TILE_N_CHOICES[-1]])


def bf16_tp_column_projection_supported(
    group_size: int, input_size: int, output_size: int, device: torch.device
) -> bool:
    """Whether Bf16TPColumnProjectionState accepts these dimensions."""
    return (
        group_size == TP_SIZE
        and input_size > 0
        and output_size > 0
        and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3))
        and input_size % CHUNK_K == 0
        and -(-input_size // CHUNK_K // GROUP_K) <= MAX_GROUPS
        and output_size % (TP_SIZE * 8) == 0
    )


class Bf16TPColumnProjectionState:
    """Collectively prepared BF16 TP4 column projection, before graph capture.

    The caller writes this rank's input rows into ``input_view(owner_rows)``;
    ``run`` returns this rank's rows of the receive buffer. That output stays
    valid until the next ``run`` on this state; the next call's input
    publication orders every peer's writes after the current consumers.

    Args:
        group: Four NVLink-connected ranks with multicast, in weight-shard order.
        device: This rank's SM100 or SM103 device.
        max_rows: Maximum rows on any owner.
        input_size: Input width K, a multiple of 64.
        output_size: Padded output width N, a multiple of 32.

    Sequential layers share this state and supply their own weight shards.
    Concurrent streams need separate states. Close collectively after
    destroying the graphs that captured it.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        max_rows: int,
        input_size: int,
        output_size: int,
    ) -> None:
        if max_rows < 1 or not bf16_tp_column_projection_supported(
            group.size(), input_size, output_size, device
        ):
            raise ValueError(
                "BF16 TP4 column projection requires TP4 SM100/SM103 ranks, "
                "K divisible by 64 (at most 14336) and N divisible by 32"
            )
        capacity = _aligned_rows(max_rows)
        groups = (input_size // CHUNK_K + GROUP_K - 1) // GROUP_K
        if (
            TP_SIZE * capacity > 2**31 - 1
            or (TP_SIZE - 1) * max_rows * groups > 2**31 - 1
        ):
            raise ValueError("BF16 TP4 packed rows and pull-unit counts must fit int32")
        self.group = group
        self.device = device
        self.rank = group.rank()
        self.max_rows = max_rows
        self.input_size = input_size
        self.output_size = output_size
        self.shard_size = output_size // TP_SIZE
        self.capacity = capacity
        self.closed = False
        self.inputs = empty_owned_symmetric(
            (TP_SIZE * self.capacity, input_size), dtype=torch.bfloat16, device=device
        )
        self.receive = empty_owned_symmetric(
            (self.capacity, output_size), dtype=torch.bfloat16, device=device
        )
        self.control = empty_owned_symmetric(
            (CONTROL_WORDS,), dtype=torch.int64, device=device
        )
        self.control.zero_()
        tensors = (self.inputs, self.receive, self.control)
        self.handles = [symm_mem.rendezvous(t, group) for t in tensors]
        multicast = int(self.handles[2].multicast_ptr or 0)
        if not multicast:
            raise ValueError("BF16 TP4 column projection requires NVLink multicast")
        peer_inputs = [
            self.handles[0].get_buffer(p, self.inputs.shape, self.inputs.dtype)
            for p in range(TP_SIZE)
        ]
        peer_receives = [
            self.handles[1].get_buffer(p, self.receive.shape, self.receive.dtype)
            for p in range(TP_SIZE)
        ]
        pointers = torch.tensor(
            [t.data_ptr() for t in peer_inputs]
            + [multicast, self.control.data_ptr(), self.rank],
            dtype=torch.int64,
            device=device,
        )
        self.control[PEER_INPUTS : RANK + 1].copy_(pointers)
        # Each owner's receive rows at this rank's columns, M-major for TMA stores.
        columns = slice(self.rank * self.shard_size, (self.rank + 1) * self.shard_size)
        self.receive_views = tuple(
            from_dlpack(r[:, columns].t().unsqueeze(-1), assumed_align=16)
            for r in peer_receives
        )
        self.inputs_cute = from_dlpack(self.inputs.unsqueeze(-1), assumed_align=16)
        self.control_cute = from_dlpack(self.control, assumed_align=16)

        max_clusters = utils.HardwareInfo(
            device_id=device.index
        ).get_max_active_clusters(2)
        clusters = torch.tensor(max_clusters, dtype=torch.int32, device=device)
        dist.all_reduce(clusters, op=dist.ReduceOp.MIN, group=group)
        self.num_ctas = int(clusters.item()) * 2
        tiles = sorted(
            {
                pick_tile_n(self.shard_size, packed, self.num_ctas // 2)
                for packed in range(ROW_ALIGN, TP_SIZE * self.capacity + 1, ROW_ALIGN)
            }
        )
        weight = torch.zeros(
            (self.shard_size, input_size), dtype=torch.bfloat16, device=device
        )
        warm_rows = (min(self.capacity, ROW_ALIGN),) * TP_SIZE
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        self.compiled = {}
        for tile_n in tiles:
            kernel = Bf16TPColumnProjectionKernel(self.capacity, self.num_ctas, tile_n)
            args = self._arguments(weight, warm_rows)
            self.compiled[tile_n] = cute.compile(kernel, *args, options="--opt-level=2")
            # Warm every launch before capture; the call also advances epochs
            # identically on every rank.
            self.compiled[tile_n](*args)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def _arguments(self, weight: torch.Tensor, owner_rows: tuple[int, ...]) -> tuple:
        return (
            from_dlpack(weight.unsqueeze(-1), assumed_align=16),
            self.inputs_cute,
            *self.receive_views,
            self.control_cute,
            *(cutlass.Int32(rows) for rows in owner_rows),
            cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )

    def _check_rows(self, owner_rows: tuple[int, ...]) -> None:
        if self.closed:
            raise RuntimeError("BF16 TP4 column projection state is closed")
        if (
            len(owner_rows) != TP_SIZE
            or min(owner_rows) < 0
            or max(owner_rows) > self.max_rows
        ):
            raise ValueError("BF16 TP4 column projection counts exceed capacity")

    def input_view(self, owner_rows: tuple[int, ...]) -> torch.Tensor:
        """This rank's input rows [owner_rows[rank], K] for the next ``run``.

        Owners are packed in rank order at 32-row aligned offsets, so the view
        depends on every owner's count; pass the same counts to ``run``.
        """
        self._check_rows(owner_rows)
        offset = sum(_aligned_rows(rows) for rows in owner_rows[: self.rank])
        return self.inputs[offset : offset + owner_rows[self.rank]]

    def run(
        self,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        owner_rows: tuple[int, ...],
    ) -> torch.Tensor:
        """Project every owner's rows by this rank's weight shard.

        Args:
            inputs: ``input_view(owner_rows)``, already written by the caller.
            weight: Contiguous BF16 [N/4, K] output-channel shard.
            owner_rows: Rows per owner in group-rank order, identical on every
                rank; counts may differ or be zero.

        Returns:
            BF16 [owner_rows[rank], N] view of the receive buffer, valid until
            the next ``run`` on this state.
        """
        if (
            inputs.dtype != torch.bfloat16
            or inputs.device != self.device
            or not inputs.is_contiguous()
        ):
            raise ValueError(
                "BF16 TP4 column projection inputs must be contiguous BF16 on the state device"
            )
        expected = self.input_view(owner_rows)
        if inputs.shape != expected.shape or (
            owner_rows[self.rank]
            and (
                inputs.data_ptr() != expected.data_ptr()
                or inputs.stride() != expected.stride()
            )
        ):
            raise ValueError(
                "BF16 TP4 column projection inputs must be input_view(owner_rows)"
            )
        if (
            weight.shape != (self.shard_size, self.input_size)
            or weight.dtype != torch.bfloat16
            or weight.device != self.device
            or not weight.is_contiguous()
            or weight.data_ptr() % 16
        ):
            raise ValueError(
                f"BF16 TP4 column projection weight must be contiguous BF16 "
                f"{(self.shard_size, self.input_size)} on {self.device}"
            )
        output = self.receive[: owner_rows[self.rank]]
        if max(owner_rows) == 0:
            return output
        packed = sum(_aligned_rows(rows) for rows in owner_rows)
        tile_n = pick_tile_n(self.shard_size, packed, self.num_ctas // 2)
        self.compiled[tile_n](*self._arguments(weight, owner_rows))
        return output

    def close(self) -> None:
        """Release peer mappings collectively after all graph consumers finish."""
        if self.closed:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.compiled = {}
        self.receive_views = ()
        self.inputs_cute = self.control_cute = None
        self.handles = []
        self.inputs = self.receive = self.control = None
        self.closed = True
