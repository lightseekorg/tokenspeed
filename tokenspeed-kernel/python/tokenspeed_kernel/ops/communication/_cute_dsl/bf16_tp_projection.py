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

"""BF16 column/row projection workspaces and startup compilation."""

from collections.abc import Iterator
from typing import NamedTuple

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
from tokenspeed_kernel.ops.communication._cute_dsl.bf16_tp_projection_kernel import (
    CHUNK_K,
    COLUMN_STORE_STEP,
    GROUP_K,
    ROW_ALIGN,
    Bf16TPProjectionKernel,
    Bf16TPRowProjectionKernel,
    ceil_div,
    column_control_layout,
    pick_tile_n,
)
from tokenspeed_kernel.ops.communication._cute_dsl.tp_projection_communication import (
    _row_bucket,
)
from tokenspeed_kernel.ops.communication.fabric import MulticastUnavailable
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.workspace import persistent_workspace_region


def _aligned_rows(rows: int) -> int:
    return (rows + ROW_ALIGN - 1) // ROW_ALIGN * ROW_ALIGN


def bf16_tp_column_projection_supported(
    group_size: int, input_size: int, output_size: int, device: torch.device
) -> bool:
    return (
        group_size > 1
        and input_size > 0
        and output_size > 0
        and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3))
        and input_size % CHUNK_K == 0
        and output_size % (group_size * 8) == 0
    )


def bf16_tp_row_projection_supported(
    group_size: int, input_size: int, output_size: int, device: torch.device
) -> bool:
    return (
        group_size > 1
        and input_size > 0
        and output_size > 0
        and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3))
        and input_size % (group_size * CHUNK_K) == 0
        and output_size % 8 == 0
    )


def _dynamic_row_tensor(tensor: torch.Tensor):
    tensor = tensor.view(-1).view(tensor.shape)
    return from_dlpack(tensor, assumed_align=16).mark_compact_shape_dynamic(
        mode=0, stride_order=tensor.dim_order()
    )


class ColumnTile(NamedTuple):
    tile_n: int
    store_rows: int


_COLUMN_TILES = tuple(
    ColumnTile(width, store)
    for width in range(64, 257, COLUMN_STORE_STEP)
    for store in (ROW_ALIGN, COLUMN_STORE_STEP)
    if width % store == 0
)


def _column_layouts(world: int, max_rows: int) -> Iterator[tuple[int, int]]:
    """Yield the reachable (16-row, 32-row) padded totals for any split."""
    # Each nonempty owner can save one half of its last 32-row block.
    # If capacity ends in the first half, owners reaching it must save it.
    full_blocks = world * (ceil_div(max_rows, COLUMN_STORE_STEP) // 2)
    for blocks in range(1, world * ceil_div(max_rows, ROW_ALIGN) + 1):
        packed32 = blocks * ROW_ALIGN
        for halves in range(max(0, blocks - full_blocks), min(blocks, world) + 1):
            yield packed32 - halves * COLUMN_STORE_STEP, packed32


class ColumnTilePlan:
    """Warm each distinct winner across all reachable owner layouts."""

    def __init__(
        self,
        world: int,
        max_rows: int,
        input_size: int,
        shard_size: int,
        clusters: int,
    ) -> None:
        if min(world, max_rows, input_size, shard_size, clusters) < 1:
            raise ValueError(
                "Column projection dimensions and cluster count must be positive"
            )
        self._weight_tiles = ceil_div(shard_size, 256)
        self._input_size = input_size
        self._clusters = clusters
        self._plan = {
            layout: self._pick(*layout) for layout in _column_layouts(world, max_rows)
        }
        self.tiles = tuple(sorted(set(self._plan.values())))

    def _pick(self, packed16: int, packed32: int) -> ColumnTile:
        def cost(tile: ColumnTile) -> tuple[int, int, int]:
            width, store = tile
            packed = packed16 if store == COLUMN_STORE_STEP else packed32
            blocks = self._weight_tiles * ceil_div(packed, width)
            waves = ceil_div(blocks, self._clusters)
            # Charge a 32-column prologue per wave and one extra K stage
            # when narrower stores double the number of TMA instructions.
            work = self._input_size + (CHUNK_K if store < ROW_ALIGN else 0)
            return waves * (width + 32) * work, -width, -store

        return min(_COLUMN_TILES, key=cost)

    def select(self, owner_rows: tuple[int, ...]) -> ColumnTile:
        """Choose a warmed tile using the actual padding, including idle owners."""
        packed16 = sum(ceil_div(n, COLUMN_STORE_STEP) for n in owner_rows)
        packed32 = sum(ceil_div(n, ROW_ALIGN) for n in owner_rows)
        return self._plan[packed16 * COLUMN_STORE_STEP, packed32 * ROW_ALIGN]


class Bf16TPColumnProjectionState:
    """Collectively prepared BF16 TP column projection, before graph capture.

    The caller supplies this rank's ordinary contiguous input rows;
    ``run`` returns this rank's rows of the receive buffer. That output stays
    valid until the next ``run`` on this state; the next call's input
    publication orders every peer's writes after the current consumers.

    Args:
        group: NVLink-connected ranks with multicast, in weight-shard order.
        device: This rank's SM100 or SM103 device.
        max_rows: Maximum rows on any owner.
        input_size: Input width K, a multiple of 64.
        output_size: Padded output width N, with each shard a multiple of eight.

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
                "BF16 column projection requires SM100/SM103 peers, "
                "K divisible by 64 and 16-byte aligned output shards"
            )
        self.world_size = group.size()
        capacity = _aligned_rows(max_rows)
        groups = (input_size // CHUNK_K + GROUP_K - 1) // GROUP_K
        if self.world_size * capacity + 255 > 2**31 - 1:
            raise ValueError("BF16 TP packed rows and transfer counts must fit int32")
        self.control_layout = column_control_layout(self.world_size, groups)
        self.group = group
        self.device = device
        self.rank = group.rank()
        self.max_rows = max_rows
        self.input_size = input_size
        self.output_size = output_size
        self.shard_size = output_size // self.world_size
        self.capacity = capacity
        self.closed = False
        self.enable_pdl = pdl_enabled()
        self.inputs = empty_owned_symmetric(
            (self.world_size * self.capacity, input_size),
            dtype=torch.bfloat16,
            device=device,
        )
        self.receive = empty_owned_symmetric(
            (self.capacity, output_size), dtype=torch.bfloat16, device=device
        )
        self.control = empty_owned_symmetric(
            (self.control_layout.word_count,), dtype=torch.int64, device=device
        )
        self.control.zero_()
        tensors = (self.inputs, self.receive, self.control)
        # Keep peer pointer tables in the persistent pool and warmup tensors outside.
        with persistent_workspace_region():
            self.handles = [symm_mem.rendezvous(t, group) for t in tensors]
        multicast = int(self.handles[2].multicast_ptr or 0)
        input_multicast = int(self.handles[0].multicast_ptr or 0)
        # Vote zero if either mapping is missing so all peers decline before warmup.
        max_clusters = (
            utils.HardwareInfo(device_id=device.index).get_max_active_clusters(2)
            if multicast and input_multicast
            else 0
        )
        clusters = torch.tensor(max_clusters, dtype=torch.int32, device=device)
        dist.all_reduce(clusters, op=dist.ReduceOp.MIN, group=group)
        self.num_ctas = int(clusters.item()) * 2
        if not self.num_ctas:
            raise MulticastUnavailable(
                "BF16 TP column projection requires NVLink multicast"
            )
        peer_receives = [
            self.handles[1].get_buffer(p, self.receive.shape, self.receive.dtype)
            for p in range(self.world_size)
        ]
        pointers = torch.tensor(
            [input_multicast, multicast, self.control.data_ptr(), self.rank],
            dtype=torch.int64,
            device=device,
        )
        self.control[
            self.control_layout.input_multicast : self.control_layout.rank + 1
        ].copy_(pointers)
        # Each owner's receive rows at this rank's columns, M-major for TMA stores.
        columns = slice(self.rank * self.shard_size, (self.rank + 1) * self.shard_size)
        self.receive_views = tuple(
            from_dlpack(r[:, columns].t().unsqueeze(-1), assumed_align=16)
            for r in peer_receives
        )
        self.inputs_cute = from_dlpack(self.inputs.unsqueeze(-1), assumed_align=16)
        self.control_cute = from_dlpack(self.control, assumed_align=16)

        self.plan = ColumnTilePlan(
            self.world_size, max_rows, input_size, self.shard_size, self.num_ctas // 2
        )
        weight = torch.zeros(
            (self.shard_size, input_size), dtype=torch.bfloat16, device=device
        )
        warm_rows = (ROW_ALIGN,) * self.world_size
        warm_inputs = self.inputs[self.rank * ROW_ALIGN : (self.rank + 1) * ROW_ALIGN]
        warm_inputs.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        self.compiled = {}
        args = self._arguments(warm_inputs, weight, warm_rows)
        for tile in self.plan.tiles:
            kernel = Bf16TPProjectionKernel(
                self.capacity,
                self.num_ctas,
                tile.tile_n,
                store_rows=tile.store_rows,
                world_size=self.world_size,
                row_parallel=False,
                use_input_multicast=True,
                enable_pdl=self.enable_pdl,
            )
            self.compiled[tile] = cute.compile(kernel, *args, options="--opt-level=2")
            # Warm every launch before capture; the call also advances epochs
            # identically on every rank.
            self.compiled[tile](*args)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def _arguments(
        self, inputs: torch.Tensor, weight: torch.Tensor, owner_rows: tuple[int, ...]
    ) -> tuple:
        return (
            from_dlpack(weight.unsqueeze(-1), assumed_align=16),
            self.inputs_cute,
            self.receive_views,
            self.control_cute,
            from_dlpack(
                inputs.view(-1).view(inputs.shape), assumed_align=16
            ).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            None,
            None,
            tuple(cutlass.Int32(rows) for rows in owner_rows),
            cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )

    def _check_rows(self, owner_rows: tuple[int, ...]) -> None:
        if self.closed:
            raise RuntimeError("BF16 TP column projection state is closed")
        if (
            len(owner_rows) != self.world_size
            or min(owner_rows) < 0
            or max(owner_rows) > self.max_rows
        ):
            raise ValueError("BF16 TP column projection counts exceed capacity")

    def borrow_column_output(self, owner_rows: tuple[int, ...]) -> torch.Tensor:
        """Return local receive rows for consumption before the next projection."""
        self._check_rows(owner_rows)
        return self.receive[: owner_rows[self.rank]]

    def run(
        self,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        owner_rows: tuple[int, ...],
    ) -> torch.Tensor:
        """Project every owner's rows by this rank's weight shard.

        Args:
            inputs: Contiguous BF16 [owner_rows[rank], K] local input rows.
            weight: Contiguous BF16 [N/P, K] output-channel shard.
            owner_rows: Rows per owner in group-rank order, identical on every
                rank; counts may differ or be zero.

        Returns:
            BF16 [owner_rows[rank], N] view of the receive buffer, valid until
            the next ``run`` on this state.
        """
        self._check_rows(owner_rows)
        if (
            inputs.dtype != torch.bfloat16
            or inputs.device != self.device
            or not inputs.is_contiguous()
            or inputs.data_ptr() % 16
            or inputs.shape != (owner_rows[self.rank], self.input_size)
        ):
            raise ValueError(
                "BF16 TP column projection inputs must be contiguous, 16-byte-aligned BF16 local rows on the state device"
            )
        if (
            weight.shape != (self.shard_size, self.input_size)
            or weight.dtype != torch.bfloat16
            or weight.device != self.device
            or not weight.is_contiguous()
            or weight.data_ptr() % 16
        ):
            raise ValueError(
                f"BF16 TP column projection weight must be contiguous BF16 "
                f"{(self.shard_size, self.input_size)} on {self.device}"
            )
        output = self.receive[: owner_rows[self.rank]]
        if max(owner_rows) == 0:
            return output
        tile = self.plan.select(owner_rows)
        self.compiled[tile](*self._arguments(inputs, weight, owner_rows))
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


class Bf16TPRowProjectionState:
    """BF16 all-to-all/GEMM/reduce-scatter, prepared collectively before serving.

    Args:
        group: NVLink-connected projection ranks in input-shard order.
        device: This rank's SM100/SM103 device.
        max_rows: Maximum physical input rows on any owner.
        input_size: Full input width, with each weight shard a multiple of64.
        output_size: Full output width, a multiple of eight.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        max_rows: int,
        input_size: int,
        output_size: int,
    ) -> None:
        if max_rows < 1 or not bf16_tp_row_projection_supported(
            group.size(), input_size, output_size, device
        ):
            raise ValueError(
                "BF16 row projection requires SM100/SM103 peers, K shards "
                "divisible by 64 and N divisible by 8"
            )
        self.group = group
        self.device = device
        self.rank = group.rank()
        self.world_size = group.size()
        self.max_rows = max_rows
        self.input_size = input_size
        self.output_size = output_size
        self.gemm_input_size = input_size // self.world_size
        self.capacity = _row_bucket(max_rows, True, self.world_size)
        if self.world_size * self.capacity + 255 > 2**31 - 1:
            raise ValueError("BF16 TP packed rows must fit int32 TMA coordinates")
        self.closed = False
        self.enable_pdl = pdl_enabled()
        active = torch.tensor(
            utils.HardwareInfo(device_id=device.index).get_max_active_clusters(2) * 2,
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(active, op=dist.ReduceOp.MIN, group=group)
        self.num_ctas = int(active.item())
        flag_words = 16 + self.num_ctas
        epoch_offset = ceil_div(flag_words, 16) * 16
        self.a = empty_owned_symmetric(
            (self.world_size * self.capacity, self.gemm_input_size),
            dtype=torch.bfloat16,
            device=device,
        )
        self.receive = empty_owned_symmetric(
            (self.capacity, self.world_size * output_size),
            dtype=torch.bfloat16,
            device=device,
        )
        self.receive.view(torch.int16).fill_(-32768)
        self.ready = empty_owned_symmetric(
            (flag_words,), dtype=torch.int64, device=device
        )
        self.ack = empty_owned_symmetric(
            (flag_words,), dtype=torch.int64, device=device
        )
        self.input_flags = empty_owned_symmetric(
            (epoch_offset + self.world_size * 16,), dtype=torch.int64, device=device
        )
        for flags in (self.ready, self.ack, self.input_flags):
            flags.zero_()
        tensors = (self.a, self.receive, self.ready, self.ack, self.input_flags)
        self.handles = [symm_mem.rendezvous(t, group) for t in tensors]
        self.peer_tensors = tuple(
            tuple(
                handle.get_buffer(
                    (self.rank + peer) % self.world_size, tensor.shape, tensor.dtype
                )
                for peer in range(self.world_size)
            )
            for handle, tensor in zip(self.handles, tensors)
        )
        self.input_peers = tuple(
            from_dlpack(t.unsqueeze(-1), assumed_align=16) for t in self.peer_tensors[0]
        )
        self.peer_ready, self.peer_ack, self.peer_input_flags = (
            tuple(from_dlpack(t, assumed_align=16) for t in peers)
            for peers in self.peer_tensors[2:]
        )
        self.input_multicast_ptr = int(self.handles[4].multicast_ptr or 0)
        banks = self.input_flags[epoch_offset:].view(self.world_size, 16)
        peer_banks = tuple(
            banks[(self.rank + peer) % self.world_size]
            for peer in range(self.world_size)
        )
        self.peer_input_flags_local = tuple(
            from_dlpack(t, assumed_align=16) for t in peer_banks
        )
        self.peer_ack_local = (
            tuple(from_dlpack(t[1:2], assumed_align=8) for t in peer_banks)
            if self.input_multicast_ptr
            else self.peer_ack
        )
        self.ready_cute = from_dlpack(self.ready, assumed_align=16)
        self.ack_cute = from_dlpack(self.ack, assumed_align=16)
        self.input_flags_cute = from_dlpack(self.input_flags, assumed_align=16)
        buckets = [32]
        while buckets[-1] < self.capacity:
            buckets.append(_row_bucket(buckets[-1] + 1, True, self.world_size))
        self.row_views = {
            rows: (
                from_dlpack(
                    self.a[: self.world_size * rows].unsqueeze(-1), assumed_align=16
                ),
                (
                    from_dlpack(
                        self.receive[:rows].view(
                            self.world_size * rows, output_size, 1
                        ),
                        assumed_align=16,
                    ),
                    from_dlpack(self.receive[:rows].unsqueeze(-1), assumed_align=16),
                    *(
                        from_dlpack(
                            t[:rows]
                            .view(self.world_size, rows, output_size)[self.rank]
                            .unsqueeze(-1),
                            assumed_align=16,
                        )
                        for t in self.peer_tensors[1]
                    ),
                ),
            )
            for rows in buckets
        }
        weight = torch.zeros(
            (output_size, self.gemm_input_size), dtype=torch.bfloat16, device=device
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        self.compiled = {}
        for rows in buckets:
            packed = self.world_size * rows
            clusters = self.num_ctas // 2
            single_wave = ceil_div(output_size, 256) * ceil_div(packed, 256) <= clusters
            tile_n = pick_tile_n(
                output_size, packed, clusters, max_tile_n=160 if single_wave else 256
            )
            kernel = Bf16TPRowProjectionKernel(
                rows,
                self.num_ctas,
                tile_n,
                self.rank,
                world_size=self.world_size,
                use_input_multicast=bool(self.input_multicast_ptr),
                enable_pdl=self.enable_pdl,
            )
            inputs = torch.zeros(
                (rows, input_size), dtype=torch.bfloat16, device=device
            )
            out = torch.empty((rows, output_size), dtype=torch.bfloat16, device=device)
            args = self._arguments(inputs, weight, rows, out, rows)
            self.compiled[rows] = cute.compile(
                kernel,
                *args[:2],
                self.num_ctas,
                *args[2:],
                lambda value: value,
                options="--opt-level=2",
            )
            self.compiled[rows](*args)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def _arguments(
        self,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        bucket: int,
        out: torch.Tensor,
        live_rows: int,
    ) -> tuple:
        a, peers = self.row_views[bucket]
        return (
            a,
            from_dlpack(weight.unsqueeze(-1), assumed_align=16),
            cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
            _dynamic_row_tensor(out),
            peers,
            self.ready_cute,
            self.peer_ready,
            self.ack_cute,
            self.peer_ack_local,
            cutlass.Int32(self.rank),
            _dynamic_row_tensor(inputs),
            self.input_peers,
            self.input_flags_cute,
            (
                self.peer_input_flags_local
                if bucket >= 160 and self.input_multicast_ptr
                else self.peer_input_flags
            ),
            cutlass.Int64(self.input_multicast_ptr),
            cutlass.Int32(live_rows),
        )

    def run(
        self,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: None,
        owner_rows: tuple[int, ...],
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Write the owner's full output, preserving rank-ordered FP32 reduction."""
        if self.closed:
            raise RuntimeError("BF16 row projection state is closed")
        if (
            len(owner_rows) != self.world_size
            or min(owner_rows) < 0
            or max(owner_rows) > self.max_rows
        ):
            raise ValueError("BF16 row projection counts exceed prepared capacity")
        if weight_scales is not None:
            raise ValueError("BF16 projection does not accept quantization scales")
        rows = owner_rows[self.rank]
        for name, tensor, shape in (
            ("inputs", inputs, (rows, self.input_size)),
            ("weight", weight, (self.output_size, self.gemm_input_size)),
            ("out", out, (rows, self.output_size)),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"BF16 row projection {name} must have shape {shape} and BF16 dtype on {self.device}"
                )
            if not tensor.is_contiguous() or tensor.data_ptr() % 16:
                raise ValueError(
                    f"BF16 row projection {name} must be contiguous and 16-byte aligned"
                )
        live_rows = max(owner_rows)
        if live_rows:
            bucket = _row_bucket(live_rows, True, self.world_size)
            self.compiled[bucket](
                *self._arguments(inputs, weight, bucket, out, live_rows)
            )
        return out

    def close(self) -> None:
        """Release peer mappings collectively after captured consumers retire."""
        if self.closed:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.compiled = {}
        self.row_views = {}
        self.input_peers = ()
        self.peer_ready = self.peer_ack = self.peer_input_flags = ()
        self.peer_input_flags_local = self.peer_ack_local = ()
        self.ready_cute = self.ack_cute = self.input_flags_cute = None
        self.peer_tensors = ()
        self.handles = []
        self.a = self.receive = self.ready = self.ack = self.input_flags = None
        self.input_multicast_ptr = 0
        self.closed = True
