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

"""Token-aware all-gather and reduce-scatter of BF16 rows over Iris.

Rank r of a group owns ``counts[r]`` consecutive rows, in rank order. The
all-gather gives every rank all rows; the reduce-scatter sums every rank's
``[sum(counts), width]`` partials and gives rank r its own rows. The counts
are runtime arguments, so every token mix runs one compiled kernel.

Each launch stages its input into the rank's symmetric scratch, meets its
peers at a per-program rendezvous, and pulls what it needs from the peers'
scratch. A program stages exactly the tiles its peers' program of the same
index pulls, so the per-program rendezvous orders every read after its
write. The last program of a rank to finish waits for every peer program
to finish reading before the launch ends, so the next launch on the stream
may overwrite the scratch, whatever its counts.
"""

import torch
from tokenspeed_kernel._triton import gl, gluon, triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_peer_pointers,
    _iris_rendezvous,
    iris_arch_policy,
)

_MAX_WORLD_SIZE = 8
_BLOCK = 2048
_NUM_WARPS = 4
_MAX_PROGRAMS = 128


@gluon.jit
def _token_exchange_exit(
    done_ptr,
    exit_flags,
    heaps,
    RANK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    """The rank's last program waits until every peer program read its scratch.

    done_ptr holds this rank's finished-program count, reset by the last
    program, then the rank's call count. Peers' finishes reach exit_flags.
    """
    WAIT_VMEM()
    gl.barrier()
    finished = gl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
    if finished == gl.num_programs(0) - 1:
        gl.atomic_xchg(done_ptr, 0, sem="relaxed", scope="gpu")
        call = gl.atomic_add(done_ptr + 1, 1, sem="relaxed", scope="gpu") + 1
        _iris_rendezvous(
            exit_flags, heaps, 0, call.to(gl.uint32), RANK, NUM_WARPS, False
        )


@gluon.jit(do_not_specialize=["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"])
def _iris_token_all_gather(
    input_ptr,
    output_ptr,
    scratch,
    entry_flags,
    exit_flags,
    done_ptr,
    heaps,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_PAYLOAD_LOAD: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    WORLD_SIZE: gl.constexpr = len(heaps)
    counts = (c0, c1, c2, c3, c4, c5, c6, c7)
    pid = gl.program_id(0)
    programs = gl.num_programs(0)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    lanes = gl.arange(0, BLOCK, layout=layout)

    local = counts[RANK] * WIDTH
    for tile in range(pid, gl.cdiv(local, BLOCK), programs):
        offsets = tile * BLOCK + lanes
        mask = offsets < local
        values = gl.amd.cdna4.buffer_load(input_ptr, offsets, mask, 0)
        gl.amd.cdna4.buffer_store(values, scratch, offsets, mask)
    WAIT_VMEM()
    gl.barrier()
    epoch = (
        gl.atomic_add(
            entry_flags + pid * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    _iris_rendezvous(entry_flags, heaps, pid, epoch, RANK, NUM_WARPS, True)

    # Every tile reads all peers before it stores, so the peer loads overlap.
    peers = _iris_peer_pointers(scratch, heaps, RANK)
    longest = counts[0]
    for peer in gl.static_range(1, WORLD_SIZE):
        longest = gl.maximum(longest, counts[peer])
    for tile in range(pid, gl.cdiv(longest * WIDTH, BLOCK), programs):
        offsets = tile * BLOCK + lanes
        values = ()
        for peer in gl.static_range(WORLD_SIZE):
            values += (
                gl.amd.cdna4.buffer_load(
                    peers[peer],
                    offsets,
                    offsets < counts[peer] * WIDTH,
                    0,
                    cache=PEER_PAYLOAD_LOAD,
                ),
            )
        first_row = 0
        for peer in gl.static_range(WORLD_SIZE):
            gl.amd.cdna4.buffer_store(
                values[peer],
                output_ptr,
                first_row * WIDTH + offsets,
                offsets < counts[peer] * WIDTH,
            )
            first_row += counts[peer]
    _token_exchange_exit(done_ptr, exit_flags, heaps, RANK, NUM_WARPS, WAIT_VMEM)


@gluon.jit(do_not_specialize=["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"])
def _iris_token_reduce_scatter(
    input_ptr,
    output_ptr,
    scratch,
    entry_flags,
    exit_flags,
    done_ptr,
    heaps,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_PAYLOAD_LOAD: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    WORLD_SIZE: gl.constexpr = len(heaps)
    counts = (c0, c1, c2, c3, c4, c5, c6, c7)
    pid = gl.program_id(0)
    programs = gl.num_programs(0)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    lanes = gl.arange(0, BLOCK, layout=layout)

    # Stage each owner's rows with the tiling its pull uses.
    first_row = 0
    own_row = 0
    for owner in gl.static_range(WORLD_SIZE):
        elements = counts[owner] * WIDTH
        if owner == RANK:
            own_row = first_row
        for tile in range(pid, gl.cdiv(elements, BLOCK), programs):
            offsets = first_row * WIDTH + tile * BLOCK + lanes
            mask = (tile * BLOCK + lanes) < elements
            values = gl.amd.cdna4.buffer_load(input_ptr, offsets, mask, 0)
            gl.amd.cdna4.buffer_store(values, scratch, offsets, mask)
        first_row += counts[owner]
    WAIT_VMEM()
    gl.barrier()
    epoch = (
        gl.atomic_add(
            entry_flags + pid * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    _iris_rendezvous(entry_flags, heaps, pid, epoch, RANK, NUM_WARPS, True)

    peers = _iris_peer_pointers(scratch, heaps, RANK)
    elements = counts[RANK] * WIDTH
    for tile in range(pid, gl.cdiv(elements, BLOCK), programs):
        local = tile * BLOCK + lanes
        mask = local < elements
        offsets = own_row * WIDTH + local
        # Every rank sums in rank order, so each row rounds alike everywhere.
        total = gl.amd.cdna4.buffer_load(
            peers[0], offsets, mask, 0, cache=PEER_PAYLOAD_LOAD
        ).to(gl.float32)
        for peer in gl.static_range(1, WORLD_SIZE):
            total += gl.amd.cdna4.buffer_load(
                peers[peer], offsets, mask, 0, cache=PEER_PAYLOAD_LOAD
            ).to(gl.float32)
        gl.amd.cdna4.buffer_store(total.to(gl.bfloat16), output_ptr, local, mask)
    _token_exchange_exit(done_ptr, exit_flags, heaps, RANK, NUM_WARPS, WAIT_VMEM)


class IrisTokenExchange:
    """Own one group's scratch and flags for token-aware BF16 row exchanges.

    Every rank of the group issues the same exchanges, with the same counts,
    in one stream order.
    """

    # The kernels keep element offsets (row * width + column) in int32, and
    # the buffer loads and stores take 32-bit byte offsets into descriptors
    # of at most 2**31 - 1 bytes: a 16-byte access ending at 2**31 already
    # falls outside. Two bytes an element bound the scratch, the output and
    # every row offset to just under 2**30 elements. Exchanges past it keep
    # their fallback (can_run).
    MAX_ELEMENTS = (1 << 30) - 1024

    @staticmethod
    def supported(world_size: int) -> bool:
        return 2 <= world_size <= _MAX_WORLD_SIZE

    @staticmethod
    def heap_bytes(max_elements: int, world_size: int) -> int:
        """Heap bytes of a state holding ``max_elements`` BF16 rows' elements."""
        return allocation_bytes((max_elements,), torch.bfloat16) + 2 * (
            allocation_bytes((_MAX_PROGRAMS, world_size), torch.uint32)
            + allocation_bytes((world_size,), torch.uint32)
            + allocation_bytes((2,), torch.int32)
        )

    def __init__(self, peers: IrisGroup, max_elements: int):
        world_size = peers.world_size
        if not self.supported(world_size):
            raise ValueError(f"unsupported Iris token exchange: world={world_size}")
        if not 0 < max_elements <= self.MAX_ELEMENTS:
            raise ValueError(
                f"Iris token exchange capacity {max_elements} is outside "
                f"(0, {self.MAX_ELEMENTS}]: its buffer offsets are 32-bit"
            )
        self.peers = peers
        self.max_elements = max_elements
        self.scratch = peers.ctx.zeros((max_elements,), dtype=torch.bfloat16)
        self.flags = {
            op: (
                peers.ctx.zeros((_MAX_PROGRAMS, world_size), dtype=torch.uint32),
                peers.ctx.zeros((world_size,), dtype=torch.uint32),
                peers.ctx.zeros((2,), dtype=torch.int32),
            )
            for op in ("all_gather", "reduce_scatter")
        }
        self._policy = iris_arch_policy()

    def can_run(self, tensor: torch.Tensor, rows: int) -> bool:
        """Whether ``rows`` total rows of ``tensor``'s width fit the scratch."""
        return (
            tensor.dtype == torch.bfloat16
            and tensor.dim() == 2
            and tensor.is_cuda
            and tensor.shape[1] % 8 == 0
            and rows * tensor.shape[1] <= self.max_elements
        )

    def _launch(self, kernel, op, tensor, output, counts, width) -> None:
        world_size = self.peers.world_size
        entry_flags, exit_flags, done = self.flags[op]
        tiles = triton.cdiv(max(max(counts) * width, 1), _BLOCK)
        padded = list(counts) + [0] * (_MAX_WORLD_SIZE - world_size)
        kernel[(min(_MAX_PROGRAMS, tiles),)](
            tensor,
            output,
            self.scratch,
            entry_flags,
            exit_flags,
            done,
            self.peers.addresses[:world_size],
            *padded,
            RANK=self.peers.rank,
            WIDTH=width,
            BLOCK=_BLOCK,
            NUM_WARPS=_NUM_WARPS,
            PEER_PAYLOAD_LOAD=self._policy.peer_payload_load,
            WAIT_VMEM=self._policy.wait_vmem,
            num_warps=_NUM_WARPS,
        )

    def all_gather(self, tensor: torch.Tensor, counts: list[int]) -> torch.Tensor:
        """Gather every rank's ``[counts[r], width]`` rows in rank order."""
        rank = self.peers.rank
        if tensor.shape[0] != counts[rank] or not tensor.is_contiguous():
            raise ValueError(
                f"all_gather needs {counts[rank]} contiguous rows on rank {rank}, "
                f"got shape {tuple(tensor.shape)}"
            )
        width = tensor.shape[1]
        output = torch.empty(
            (sum(counts), width), dtype=tensor.dtype, device=tensor.device
        )
        self._launch(
            _iris_token_all_gather, "all_gather", tensor, output, counts, width
        )
        return output

    def reduce_scatter(self, tensor: torch.Tensor, counts: list[int]) -> torch.Tensor:
        """Sum every rank's ``[sum(counts), width]`` rows; return this rank's."""
        rank = self.peers.rank
        if tensor.shape[0] != sum(counts) or not tensor.is_contiguous():
            raise ValueError(
                f"reduce_scatter needs {sum(counts)} contiguous rows, "
                f"got shape {tuple(tensor.shape)}"
            )
        width = tensor.shape[1]
        output = torch.empty(
            (counts[rank], width), dtype=tensor.dtype, device=tensor.device
        )
        self._launch(
            _iris_token_reduce_scatter, "reduce_scatter", tensor, output, counts, width
        )
        return output
