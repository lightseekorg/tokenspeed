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


"""Prepared Iris collectives sharing one context and stable symmetric storage.

Prepared operations retain their buffers and GPU synchronization counters.
Fusions can explicitly reuse those buffers when their execution is ordered.
"""

import logging
import math
from typing import TYPE_CHECKING, Tuple

import torch
import torch.distributed as dist
from tokenspeed_kernel._triton import gl, triton
from tokenspeed_kernel.platform import current_platform

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris import IrisGroup
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerLamportTwoShot,
        StagedPullTwoShot,
    )
    from tokenspeed_kernel.ops.communication._iris.broadcast import IrisBroadcast
    from tokenspeed_kernel.ops.communication._iris.markov_walk import IrisMarkovWalk
    from tokenspeed_kernel.ops.communication._iris.quantized_residual_rmsnorm import (
        QuantizedResidualRMSNorm,
    )
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )
    from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax

logger = logging.getLogger(__file__)

# Rows of the fused AR+RMSNorm that reduce through its Lamport mailbox.
_LAMPORT_MAX_ROWS = 16
_platform = current_platform()
IRIS_ALL_REDUCE_MAX_BYTES = 512 << 10
# Largest BF16 all-reduce payload, by group size, that a generic CDNA4 state
# serves (iris_all_reduce_max_bytes). On MI355X ([rows, 4096] BF16, graph
# replay and back-to-back eager launches) the TP4 and TP8 staged and producer
# pulls beat RCCL at every payload from 512 KiB to 64 MiB: by 10-35% up to
# 4 MiB and 3-12% from 16 MiB. The window stops at 16 MiB, where a group's
# state (about 72 MiB of symmetric heap with its staging) still fits the
# heap's minimum size beside the other collectives. TP2 stages through the
# one-shot, which loses to RCCL past 1.5 MiB, so it keeps the default.
_CDNA4_ALL_REDUCE_MAX_BYTES = {4: 16 << 20, 8: 16 << 20}
_PACKED_WORD_BYTES = 8
_TWO_SHOT_WORLD_SIZES = (4, 8)
_PRODUCER_TWO_SHOT_MIN_BYTES = {4: 160 << 10, 8: 96 << 10}
# Model discovery imports this adapter on Ascend, where Gluon is unavailable.
_PRODUCER_DIRECT_GL_DTYPES = (
    {
        torch.bfloat16: gl.bfloat16,
        torch.float16: gl.float16,
        torch.float32: gl.float32,
    }
    if gl is not None
    else {}
)
IRIS_AR_RMSNORM_STATES: dict = {}
# Prepared quantized reductions, by (id(group), width, quantization, group).
IRIS_QUANTIZED_AR_RMSNORM_STATES: dict = {}


def configure_iris(*, heap_size: int | None, allocator_type: str | None) -> None:
    """Configure the shared context before preparing any Iris collective.

    Args:
        heap_size: Initial heap capacity in bytes, or None for automatic sizing.
        allocator_type: Iris allocator name, or None for ``vmem_chunked`` when
            the world spans hosts and Iris's ``torch`` default otherwise. Iris's
            ``IRIS_ALLOCATOR`` environment override retains its normal precedence.
    """
    from tokenspeed_kernel.ops.communication._iris import configure_iris as configure

    configure(heap_size=heap_size, allocator_type=allocator_type)


def discover_iris_world() -> bool:
    """Decide whether one Iris heap can map every world rank; every rank calls it.

    Run it on AMD during distributed initialization: the first call is a world
    collective, and later calls return the cached answer.
    """
    from tokenspeed_kernel.ops.communication._iris import discover_world

    return discover_world()


def reserve_iris_heap(owner: str, nbytes: int) -> None:
    """Reserve ``nbytes`` of the shared Iris heap for ``owner``, replacing its
    earlier reservation. The heap is created with every reservation on top of
    the size its creator planned, so call this before the heap exists: a live
    heap does not grow."""
    from tokenspeed_kernel.ops.communication._iris import reserve_heap

    reserve_heap(owner, nbytes)


def create_iris_heap() -> None:
    """Create the shared Iris heap now, at the minimum size plus every
    reservation, for a caller that allocates from it before any collective
    creates it (``iris_symmetric_heap``). Every rank of the world calls it;
    a later creator reuses the heap."""
    from tokenspeed_kernel.ops.communication._iris import (
        MIN_HEAP_BYTES,
        get_or_create_context,
    )

    get_or_create_context(heap_size=MIN_HEAP_BYTES)


def iris_heap_bytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    """The heap bytes that an allocation of ``shape`` and ``dtype`` takes,
    alignment included."""
    from tokenspeed_kernel.ops.communication._iris import allocation_bytes

    return allocation_bytes(shape, dtype)


def iris_symmetric_heap(group: dist.ProcessGroup, rank: int, device: torch.device):
    """The shared Iris context and the heap addresses of ``group``'s ranks
    (``rank`` this process's rank in it), once the communication preparation
    has created the heap. Buffers allocated from the context must have been
    reserved (``reserve_iris_heap``) before the heap existed.

    Returns:
        ``(context, iris_group)``: ``context.zeros(shape, dtype=)`` allocates
        at the same heap offset on every rank; ``iris_group.bases`` holds each
        rank's heap base, and ``iris_group.finish_prepare()`` ends the group's
        preparation.

    Raises:
        RuntimeError: The heap does not exist yet.
    """
    from tokenspeed_kernel.ops.communication._iris import IrisGroup, existing_context

    context = existing_context()
    return context, IrisGroup(context, group, rank, device)


def iris_maps_world() -> bool | None:
    """``discover_iris_world``'s cached answer, or None before it ran."""
    from tokenspeed_kernel.ops.communication._iris import maps_world

    return maps_world()


def iris_all_reduce_max_bytes(world_size: int) -> int:
    """Largest payload a generic all-reduce state serves for a group.

    It bounds both the staged and the producer-direct payload of the state a
    runtime creates for a group no model prepared; larger payloads take RCCL.
    CDNA4 TP4 and TP8 groups get the measured window of
    ``_CDNA4_ALL_REDUCE_MAX_BYTES``; other devices and group sizes keep
    ``IRIS_ALL_REDUCE_MAX_BYTES``.

    Args:
        world_size: Number of ranks in the all-reduce group.

    Returns:
        The window in bytes.
    """
    if _platform.is_cdna4:
        return _CDNA4_ALL_REDUCE_MAX_BYTES.get(world_size, IRIS_ALL_REDUCE_MAX_BYTES)
    return IRIS_ALL_REDUCE_MAX_BYTES


def producer_direct_all_reduce_can_run(
    world_size: int,
    total_numel: int,
    dtype: torch.dtype,
    max_bytes: int,
) -> bool:
    """Check the generic AMD producer-direct kernel's payload requirements.

    Args:
        world_size: Number of ranks participating in the all-reduce.
        total_numel: Total number of elements in the payload.
        dtype: Element type of the payload.
        max_bytes: Byte capacity of the producer-direct symmetric input buffer.

    Returns:
        Whether the group size and element type are supported and the payload is
        positive, packed-word aligned, and within the input-buffer capacity.
    """
    element_bytes = dtype.itemsize
    return (
        world_size in (2, 4, 8)
        and total_numel > 0
        and dtype in _PRODUCER_DIRECT_GL_DTYPES
        and _PACKED_WORD_BYTES % element_bytes == 0
        and total_numel % (_PACKED_WORD_BYTES // element_bytes) == 0
        and total_numel * element_bytes <= max_bytes
    )


def _use_two_stage_producer_direct(
    world_size: int,
    total_numel: int,
    dtype: torch.dtype,
) -> bool:
    min_bytes = _PRODUCER_TWO_SHOT_MIN_BYTES.get(world_size)
    return (
        min_bytes is not None
        and total_numel * dtype.itemsize >= min_bytes
        and _use_two_stage_plain(world_size, total_numel, dtype)
    )


def _use_two_stage_plain(
    world_size: int,
    numel: int,
    dtype: torch.dtype,
) -> bool:
    """Use two-shot when the input splits into whole packed words per rank."""
    return (
        dtype in _PRODUCER_DIRECT_GL_DTYPES
        and world_size in _TWO_SHOT_WORLD_SIZES
        and numel % (world_size * (_PACKED_WORD_BYTES // dtype.itemsize)) == 0
    )


def _get_available_gpu_memory(gpu_id: int, empty_cache: bool = True) -> float:
    if torch.cuda.is_available():
        with torch.cuda.device(gpu_id):
            if empty_cache:
                torch.cuda.empty_cache()
            free_gpu_memory, _ = torch.cuda.mem_get_info()
            return free_gpu_memory / (1 << 30)
    return 0.0


class IrisAllReduce:
    """Own one group's prepared staged and producer-direct all-reduce storage."""

    @staticmethod
    def heap_bytes(
        staged_max_numel: int,
        producer_direct_max_numel: int,
        world_size: int,
        dtype: torch.dtype,
    ) -> int:
        """Return symmetric storage bytes for the group's element capacities.

        Excludes the Lamport mailbox; see ``lamport_heap_bytes``.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            all_reduce_heap_bytes,
        )

        return all_reduce_heap_bytes(
            staged_max_numel, producer_direct_max_numel, world_size, dtype
        )

    @staticmethod
    def lamport_heap_bytes(
        staged_max_numel: int,
        producer_direct_max_numel: int,
        world_size: int,
        dtype: torch.dtype,
    ) -> int:
        """Return the extra symmetric storage required for Lamport.

        Args:
            staged_max_numel: Maximum staged payload in elements.
            producer_direct_max_numel: Maximum producer-direct payload in elements.
            world_size: Number of ranks in the all-reduce group.
            dtype: Payload element type.

        Returns:
            Mailbox size in bytes to add above the heap floor, or zero if unused.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            all_reduce_lamport_heap_bytes,
        )

        return all_reduce_lamport_heap_bytes(
            staged_max_numel, producer_direct_max_numel, world_size, dtype
        )

    def __init__(
        self,
        peers: "IrisGroup",
        staged_max_numel: int,
        producer_direct_max_numel: int,
        dtype: torch.dtype,
    ):
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            ProducerBuffer,
            ProducerLamport,
            ProducerPull,
            StagedPullOneShot,
            StagedPullTwoShot,
            staged_tuning,
        )

        if min(staged_max_numel, producer_direct_max_numel) < 0:
            raise ValueError("Iris all-reduce capacities must be non-negative")
        self.peers = peers
        self.group = peers.group
        self.rank_in_group = peers.rank
        self.world_size = peers.world_size
        self.device = peers.device
        self.dtype = dtype
        self.staged_max_numel = staged_max_numel
        self.producer_direct_max_numel = producer_direct_max_numel
        self.producer = (
            ProducerBuffer(peers, producer_direct_max_numel, dtype)
            if producer_direct_max_numel
            else None
        )
        self.producer_pull = (
            ProducerPull(self.producer) if self.producer is not None else None
        )
        self.staged = (
            StagedPullOneShot(
                peers,
                staged_max_numel,
                dtype,
                block_size=StagedPullOneShot.BLOCK_SIZE,
                num_subgroups=StagedPullOneShot.NUM_SUBGROUPS,
            )
            if staged_max_numel
            else None
        )
        tuning = staged_tuning(staged_max_numel, peers.world_size, dtype)
        self.tuned_staged = (
            StagedPullOneShot(
                peers, tuning[0], dtype, block_size=tuning[1], num_subgroups=tuning[2]
            )
            if tuning is not None
            else None
        )
        self.staged_two_shot = (
            StagedPullTwoShot(peers, staged_max_numel, dtype)
            if staged_max_numel and StagedPullTwoShot.supported(peers.world_size, dtype)
            else None
        )
        lamport_numel = ProducerLamport.all_reduce_numel(
            staged_max_numel, producer_direct_max_numel, peers.world_size, dtype
        )
        self.lamport = (
            ProducerLamport(peers, max_numel=lamport_numel) if lamport_numel else None
        )
        self.lamport_two_shot: "ProducerLamportTwoShot | None" = None

    @staticmethod
    def lamport_two_shot_heap_bytes(max_numel: int, world_size: int) -> int:
        """Return the symmetric storage that enable_lamport_two_shot allocates."""
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            ProducerLamportTwoShot,
        )

        return ProducerLamportTwoShot.heap_bytes(max_numel, world_size)

    @staticmethod
    def lamport_two_shot_supported(world_size: int, dtype: torch.dtype) -> bool:
        """Whether enable_lamport_two_shot serves this group size and dtype."""
        return _platform.is_cdna4 and world_size == 4 and dtype == torch.bfloat16

    def enable_lamport_two_shot(self, max_numel: int) -> None:
        """Reduce producer-direct payloads up to ``max_numel`` with the Lamport two-shot.

        On CDNA4 TP4 it beat the producer pull at every measured decode size
        ([6, 768] rows of 5120 BF16, MI355X graph replay). Collective: every
        rank calls it in the same order, before graph capture, with the heap
        reserved (lamport_two_shot_heap_bytes). A second call keeps the state
        if its rounded capacity (ProducerLamportTwoShot.capacity) covers
        ``max_numel``.

        Raises:
            RuntimeError: Off CDNA4 TP4 BF16, or when a second call asks for
                more than the prepared capacity.
            ValueError: When ``max_numel`` holds no complete per-rank tile or
                its capacity reaches 2**31 elements.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            ProducerLamportTwoShot,
        )

        if not self.lamport_two_shot_supported(self.world_size, self.dtype):
            raise RuntimeError(
                "The Lamport two-shot requires CDNA4, a group of 4 ranks and "
                f"BF16; got {self.world_size} ranks of {self.dtype}"
            )
        if self.lamport_two_shot is not None:
            if self.lamport_two_shot.max_numel < ProducerLamportTwoShot.capacity(
                max_numel, self.world_size
            ):
                raise RuntimeError("Lamport two-shot was prepared below this capacity")
            return
        self.lamport_two_shot = ProducerLamportTwoShot(self.peers, max_numel)
        self.peers.finish_prepare()

    def lamport_mhc_post_serves(self, shape: tuple[int, ...]) -> bool:
        """Whether all_reduce_symmetric_mhc_post runs the Lamport two-shot for [T, H]."""
        return (
            self.lamport_two_shot is not None
            and len(shape) == 2
            and shape[-1] % self.lamport_two_shot.TILE == 0
            and self.lamport_two_shot.can_run(shape[0] * shape[1])
        )

    def all_reduce(
        self, tensor: torch.Tensor, op=None, safe: bool = True, async_op: bool = False
    ) -> torch.Tensor:
        """Reduce in place; optionally return a separate copy of the result."""
        if op is None:
            op = dist.ReduceOp.SUM
        assert op == dist.ReduceOp.SUM, f"Iris all-reduce only supports SUM, got {op}"
        assert not async_op, "Iris all-reduce does not support async_op"
        assert tensor.dtype == self.dtype
        assert 0 < tensor.numel() <= self.staged_max_numel
        if self.lamport is not None and self.lamport.can_run(tensor.numel()):
            self._lamport_in_place(tensor)
        elif (
            self.tuned_staged is not None
            and tensor.numel() == self.tuned_staged.slots.shape[1]
        ):
            self.tuned_staged.run(tensor, tensor)
        elif self.staged_two_shot is not None and self.staged_two_shot.can_run(
            tensor.numel()
        ):
            self.staged_two_shot.run(tensor, tensor, rank_ordered=False)
        else:
            assert self.staged is not None
            self.staged.run(tensor, tensor)
        return tensor.clone() if safe else tensor

    def acquire_outputs(
        self, shapes: tuple[tuple[int, ...], ...]
    ) -> tuple[torch.Tensor, ...]:
        """Return symmetric views whose contents the next producer use overwrites."""
        assert self.producer is not None
        return self.producer.acquire(shapes)

    def owns_outputs(self, tensors: tuple[torch.Tensor, ...]) -> bool:
        return self.producer is not None and self.producer.owns(tensors)

    def _lamport_in_place(self, tensor: torch.Tensor) -> None:
        """Reduce ``tensor`` in place through the Lamport mailbox.

        Lamport's vector accesses need a 16-byte-aligned tensor. A view that is
        only element-aligned goes through an aligned copy instead of another
        protocol: the choice must depend on the payload size alone, so every
        rank runs the same collective.
        """
        if tensor.data_ptr() % self.lamport.TRANSACTION_BYTES == 0:
            self.lamport.run(tensor, tensor)
            return
        aligned = tensor.clone()
        self.lamport.run(aligned, aligned)
        tensor.copy_(aligned)

    def all_reduce_symmetric(
        self, tensors: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Reduce producer outputs into caller-owned local storage."""
        assert self.owns_outputs(tensors)
        assert self.producer_pull is not None
        shapes = tuple(tuple(tensor.shape) for tensor in tensors)
        numel = sum(tensor.numel() for tensor in tensors)
        use_lamport = self.lamport is not None and self.lamport.can_run(numel)
        if not use_lamport and not self.producer_pull.can_run(shapes):
            raise RuntimeError(
                "Prepared Iris producer reduction does not support these outputs"
            )
        output = torch.empty(numel, dtype=self.dtype, device=self.device)
        if use_lamport:
            self.lamport.run(self.producer.data, output)
        elif self.lamport_two_shot is not None and self.lamport_two_shot.can_run(numel):
            # FP32 (r0 + r1) + (r2 + r3) at TP4, as the two-shot pull sums;
            # the one-shot pull it replaces at small sizes sums in rank order.
            self.lamport_two_shot.run(self.producer.data, output, numel, None, None)
        else:
            self.producer_pull.run(output)
        return self.producer.views(output, shapes)

    def can_reduce_mhc_post(
        self,
        tensor: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> bool:
        """Whether all_reduce_symmetric_mhc_post serves these operands."""
        hidden = tensor.shape[-1] if tensor.ndim == 2 else 0
        return (
            self.owns_outputs((tensor,))
            and self.producer_pull is not None
            and self.producer_pull.can_run((tuple(tensor.shape),))
            and tensor.dtype == residual.dtype == torch.bfloat16
            and hidden % (_PACKED_WORD_BYTES // tensor.element_size()) == 0
            and residual.shape == (tensor.shape[0], 4, hidden)
            and residual.is_contiguous()
            and post.dtype == comb.dtype == torch.float32
            and post.shape == (tensor.shape[0], 4)
            and post.is_contiguous()
            and comb.shape == (tensor.shape[0], 4, 4)
            and comb.is_contiguous()
        )

    def all_reduce_symmetric_mhc_post(
        self,
        tensor: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce a producer output and apply the hc=4 mHC post in one kernel.

        Args:
            tensor: Acquired BF16 producer output [T, H].
            residual: BF16 residual streams [T, 4, H].
            post: FP32 post coefficients [T, 4].
            comb: FP32 combination [T, 4 input, 4 output].

        Returns:
            The new BF16 residual streams [T, 4, H], as gluon_mhc_post_gfx950
            computes them from the reduced rows.
        """
        if not self.can_reduce_mhc_post(tensor, residual, post, comb):
            raise RuntimeError("Iris producer reduction cannot fuse these operands")
        out = torch.empty_like(residual)
        if self.lamport_mhc_post_serves(tuple(tensor.shape)):
            self.lamport_two_shot.run(
                self.producer.data, out, tensor.numel(), None, (residual, post, comb)
            )
        else:
            self.producer_pull.run(out, (residual, post, comb))
        return out

    def can_reduce_mhc_post_local(
        self,
        tensor: torch.Tensor,
        addend: torch.Tensor | None,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> bool:
        """Whether all_reduce_mhc_post_local serves these operands."""
        rows, hidden = tensor.shape if tensor.ndim == 2 else (0, 0)
        return (
            self.lamport_mhc_post_serves(tuple(tensor.shape))
            and tensor.dtype == residual.dtype == torch.bfloat16
            and tensor.is_contiguous()
            and (
                addend is None
                or (
                    addend.dtype == torch.bfloat16
                    and addend.shape == tensor.shape
                    and addend.is_contiguous()
                )
            )
            and residual.shape == (rows, 4, hidden)
            and residual.is_contiguous()
            and post.dtype == comb.dtype == torch.float32
            and post.shape == (rows, 4)
            and post.is_contiguous()
            and comb.shape == (rows, 4, 4)
            and comb.is_contiguous()
        )

    def all_reduce_mhc_post_local(
        self,
        tensor: torch.Tensor,
        addend: torch.Tensor | None,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        """all_reduce_symmetric_mhc_post of a partial in ordinary memory.

        The Lamport two-shot reads its input locally, so the partial needs no
        producer-direct memory. With ``addend``, the partial is tensor +
        addend, added as a separate BF16 add would.
        """
        if not self.can_reduce_mhc_post_local(tensor, addend, residual, post, comb):
            raise RuntimeError("Iris Lamport reduction cannot fuse these operands")
        out = torch.empty_like(residual)
        self.lamport_two_shot.run(
            tensor, out, tensor.numel(), addend, (residual, post, comb)
        )
        return out


def create_iris_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    staged_max_numel: int,
    producer_direct_max_numel: int,
    dtype: torch.dtype,
    heap_size: int | None,
    device: torch.device | None,
) -> IrisAllReduce:
    """Prepare generic staged and producer pull implementations.

    Args:
        group: Collective process group.
        rank_in_group: This process's rank within the group.
        staged_max_numel: Maximum payload staged from ordinary tensors.
        producer_direct_max_numel: Maximum payload written directly by producers.
        dtype: Element type of the payload.
        heap_size: Initial shared heap capacity in bytes, or None to size it.
        device: Owning device, or None for the current device.

    Returns:
        A prepared operation. Its implementations own storage and synchronization.
    """
    assert type(group) == dist.ProcessGroup
    assert dist.is_initialized() and _platform.is_amd
    if min(staged_max_numel, producer_direct_max_numel) < 0:
        raise ValueError("Iris all-reduce capacities must be non-negative")
    from tokenspeed_kernel.ops.communication._iris import (
        HEAP_HEADROOM_BYTES,
        MIN_HEAP_BYTES,
        IrisGroup,
        get_or_create_context,
    )

    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")
    if heap_size is None:
        capacities = (staged_max_numel, producer_direct_max_numel, group.size(), dtype)
        heap_size = max(
            MIN_HEAP_BYTES,
            IrisAllReduce.heap_bytes(*capacities) + HEAP_HEADROOM_BYTES,
        ) + IrisAllReduce.lamport_heap_bytes(*capacities)
    ctx = get_or_create_context(heap_size=heap_size)
    peers = IrisGroup(ctx, group, rank_in_group, device)
    state = IrisAllReduce(peers, staged_max_numel, producer_direct_max_numel, dtype)
    peers.finish_prepare()
    return state


def iris_all_reduce(
    state: "IrisAllReduce",
    tensor: torch.Tensor,
    op=None,
    safe: bool = True,
    async_op: bool = False,
) -> torch.Tensor:
    return state.all_reduce(tensor, op=op, safe=safe, async_op=async_op)


def iris_acquire_outputs(
    state: "IrisAllReduce",
    shapes: tuple[tuple[int, ...], ...],
) -> tuple[torch.Tensor, ...]:
    """Return consecutive symmetric producer-output views for Iris."""
    return state.acquire_outputs(shapes)


def iris_all_reduce_symmetric(
    state: "IrisAllReduce",
    tensors: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Return caller-owned reductions of consecutive symmetric producer outputs."""
    return state.all_reduce_symmetric(tensors)


def iris_lamport_residual_rmsnorm_supported(
    world_size: int, hidden_size: int, dtype: torch.dtype
) -> bool:
    """Whether the row-owned Lamport reduction + residual RMSNorm serves a group.

    Args:
        world_size: Number of ranks in the group.
        hidden_size: Row width in elements.
        dtype: Element type of the reduced rows and the residual.

    Returns:
        Whether this device has the kernel for this group size, width and dtype.
    """
    # Iris is installed only on ROCm, so check the device before importing it.
    if dtype != torch.bfloat16 or not _platform.is_cdna4:
        return False
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )

    return LamportResidualRMSNorm.supported(world_size, hidden_size)


def prepare_iris_lamport_residual_rmsnorm(
    all_reduce: IrisAllReduce, max_rows: int, hidden_size: int
) -> "LamportResidualRMSNorm":
    """Allocate the fused reduction's mailboxes on a prepared group's heap.

    Collective: every rank of the group calls it in the same order, before
    graph capture. The mailboxes come from the shared heap that the group's
    first preparation sized; Iris's allocator enforces its capacity.

    Args:
        all_reduce: The group's prepared all-reduce, which supplies the peers.
        max_rows: Most rows one call reduces, at most
            ``LamportResidualRMSNorm.MAX_ROWS``.
        hidden_size: Row width in elements.

    Returns:
        The prepared operation, used with ``iris_lamport_residual_rmsnorm``.
    """
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )

    state = LamportResidualRMSNorm(all_reduce.peers, max_rows, hidden_size)
    all_reduce.peers.finish_prepare()
    return state


def iris_lamport_residual_rmsnorm(
    state: "LamportResidualRMSNorm",
    tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum ``tensor`` over the group, add ``residual`` and apply RMSNorm.

    Args:
        state: The group's prepared operation.
        tensor: BF16 ``[rows, hidden]`` partial, at most the prepared rows.
        residual: BF16 ``[rows, hidden]`` residual, the same on every rank.
        weight: ``[hidden]`` RMSNorm weight.
        eps: RMSNorm epsilon, a model constant (it is compiled in).

    Returns:
        ``(normalized, residual_out)`` as new BF16 tensors, equal to
        ``rmsnorm(all_reduce(tensor), weight, eps, residual=residual)`` with
        the sum taken in FP32 rank order and rounded once to BF16.
    """
    return state.run(tensor, residual, weight, eps)


def iris_quantized_residual_rmsnorm_supported(
    world_size: int, hidden_size: int, group_size: int
) -> bool:
    """Whether the quantized two-shot reduction + residual RMSNorm serves a
    group (``QuantizedResidualRMSNorm``).

    Args:
        world_size: Number of ranks in the group.
        hidden_size: BF16 row width in elements.
        group_size: Elements per quantization scale.

    Returns:
        Whether this device has the kernel for this group size and width.
    """
    # Iris is installed only on ROCm, so check the device before importing it.
    if not _platform.is_cdna4:
        return False
    from tokenspeed_kernel.ops.communication._iris.quantized_residual_rmsnorm import (
        QuantizedResidualRMSNorm,
    )

    return QuantizedResidualRMSNorm.supported(world_size, hidden_size, group_size)


def iris_quantized_residual_rmsnorm_heap_bytes(
    world_size: int, max_rows: int, hidden_size: int, group_size: int
) -> int:
    """Symmetric heap bytes ``prepare_iris_quantized_residual_rmsnorm``
    allocates, to reserve (``reserve_iris_heap``) before the heap exists."""
    from tokenspeed_kernel.ops.communication._iris.quantized_residual_rmsnorm import (
        QuantizedResidualRMSNorm,
    )

    return QuantizedResidualRMSNorm.heap_bytes(
        world_size, max_rows, hidden_size, group_size
    )


def prepare_iris_quantized_residual_rmsnorm(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_rows: int,
    hidden_size: int,
    quantization: str,
    group_size: int,
) -> "QuantizedResidualRMSNorm":
    """Allocate the quantized reduction's mailboxes on the shared heap.

    Collective: every rank of the group calls it in the same order, before
    graph capture and after the heap exists; its bytes must have been
    reserved (``iris_quantized_residual_rmsnorm_heap_bytes``) before the
    heap was created.

    Args:
        group: The tensor-parallel group the partials are summed over.
        rank_in_group: This process's rank in ``group``.
        max_rows: Most rows one call reduces.
        hidden_size: BF16 row width in elements.
        quantization: Payload format, ``"int8"`` or ``"fp8"``.
        group_size: Elements per quantization scale, 32 or 128.

    Returns:
        The prepared operation (``QuantizedResidualRMSNorm.run``).
    """
    from tokenspeed_kernel.ops.communication._iris import IrisGroup, existing_context
    from tokenspeed_kernel.ops.communication._iris.quantized_residual_rmsnorm import (
        QuantizedResidualRMSNorm,
    )

    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    peers = IrisGroup(existing_context(), group, rank_in_group, device)
    state = QuantizedResidualRMSNorm(
        peers,
        max_rows,
        hidden_size,
        quantization,
        group_size,
        QuantizedResidualRMSNorm.programs_for(device),
    )
    peers.finish_prepare()
    return state


def iris_lamport_word_max_supported(world_size: int) -> bool:
    """Whether the Lamport all-reduce MAX of int64 words serves a group.

    Args:
        world_size: Number of ranks in the group.

    Returns:
        Whether this device has the kernel for this group size.
    """
    # Iris is installed only on ROCm, so check the device before importing it.
    if not _platform.is_cdna4:
        return False
    from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax

    return LamportWordMax.supported(world_size)


def prepare_iris_lamport_word_max(
    all_reduce: IrisAllReduce, max_rows: int
) -> "LamportWordMax":
    """Allocate the word MAX all-reduce's mailboxes on a prepared group's heap.

    Collective: every rank of the group calls it in the same order, before
    graph capture. The mailboxes come from the shared heap that the group's
    first preparation sized; Iris's allocator enforces its capacity.

    Args:
        all_reduce: The group's prepared all-reduce, which supplies the peers.
        max_rows: Most words one call reduces, at most
            ``LamportWordMax.MAX_ROWS``.

    Returns:
        The prepared operation, used with ``iris_lamport_word_max``.
    """
    from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax

    state = LamportWordMax(all_reduce.peers, max_rows)
    all_reduce.peers.finish_prepare()
    return state


# The largest call, in bytes, that the Lamport broadcast sends in one round:
# every 64-word tile of the call has its own mailbox tile (IrisBroadcast takes
# at most 128), so its programs publish in parallel, each after one peer
# round trip. A larger call, or one past the mailboxes a group prepared,
# streams through them in rounds and each round waits a peer round trip, so
# on MI355X TP8 only one-round calls beat RCCL's broadcast.
IRIS_BROADCAST_MAX_BYTES = 128 * 64 * 4


def iris_broadcast_supported(world_size: int, nbytes: int) -> bool:
    """Whether the Lamport broadcast from group rank zero serves calls of up
    to ``nbytes`` on ``world_size`` ranks in one round
    (``IRIS_BROADCAST_MAX_BYTES``); RCCL's broadcast serves the rest."""
    return (
        _platform.is_cdna4
        and world_size in (4, 8)
        and 0 < nbytes <= IRIS_BROADCAST_MAX_BYTES
    )


def iris_broadcast_capacity_bytes(state: "IrisBroadcast") -> int:
    """Bytes a prepared broadcast sends in one round: one word tile a mailbox."""
    return state.tiles * state.WORDS_PER_TILE * 4


def prepare_iris_broadcast(
    all_reduce: IrisAllReduce, max_words: int
) -> "IrisBroadcast":
    """Allocate a group-rank-zero broadcast's mailboxes on a prepared group's heap.

    Collective: every rank of the group calls it in the same order, before
    graph capture. The mailboxes come from the shared heap that the group's
    first preparation sized; Iris's allocator enforces its capacity.

    Args:
        all_reduce: The group's prepared all-reduce, which supplies the peers.
        max_words: Most int32 words one call is expected to send; larger
            calls stream through the same mailboxes.

    Returns:
        The prepared broadcast (``IrisBroadcast.run``).
    """
    from tokenspeed_kernel.ops.communication._iris.broadcast import IrisBroadcast

    state = IrisBroadcast(all_reduce.peers, max_words)
    all_reduce.peers.finish_prepare()
    return state


def iris_lamport_word_max(
    state: "LamportWordMax", words: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Reduce every rank's int64 ``words`` with MAX in one launch.

    Args:
        state: The group's prepared operation.
        words: Contiguous ``[rows]`` int64 words, at most the prepared rows;
            every int64 value is exchanged exactly.
        out: Contiguous ``[rows]`` int64 destination, ``words`` itself
            allowed; a new tensor when None.

    Returns:
        The elementwise maximum over the group, in ``out``.
    """
    return state.run(words, out)


def iris_markov_walk_rows(world_size: int, columns: int, markov_rank: int) -> int:
    """Most rows of a DSpark greedy Markov walk that one launch takes.

    Args:
        world_size: Ranks the vocabulary is sharded over.
        columns: Columns of the widest rank's shard.
        markov_rank: The Markov head's rank (its table's width).

    Returns:
        The rows ``iris_markov_walk`` takes over this geometry; 0 when this
        device has no one-launch walk for it.
    """
    # Iris is installed only on ROCm, so check the device before importing it.
    if not _platform.is_cdna4:
        return 0
    from tokenspeed_kernel.ops.communication._iris.markov_walk import IrisMarkovWalk

    return IrisMarkovWalk.supported_rows(world_size, columns, markov_rank)


def prepare_iris_markov_walk(
    all_reduce: IrisAllReduce, columns: int, markov_rank: int, timeout_ns: int
) -> "IrisMarkovWalk":
    """Allocate a one-launch Markov walk's board and slots on a group's heap.

    Collective: every rank of the group calls it in the same order, before
    graph capture, with the same geometry. The buffers come from the shared
    heap that the group's first preparation sized; Iris's allocator enforces
    its capacity.

    Args:
        all_reduce: The group's prepared all-reduce, which supplies the peers.
        columns: Columns of the widest rank's shard.
        markov_rank: The Markov head's rank, with
            ``iris_markov_walk_rows(...) > 0``.
        timeout_ns: Longest in-kernel wait for a peer; a longer one stops the
            launch with a memory fault, which fails the process.

    Returns:
        The prepared walk, used with ``iris_markov_walk``.
    """
    from tokenspeed_kernel.ops.communication._iris.markov_walk import IrisMarkovWalk

    state = IrisMarkovWalk(all_reduce.peers, columns, markov_rank, timeout_ns)
    all_reduce.peers.finish_prepare()
    return state


def iris_markov_walk(
    state: "IrisMarkovWalk",
    block_logits: torch.Tensor,
    anchors: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    *,
    vocab_start: int,
    tokens_out: torch.Tensor,
) -> torch.Tensor:
    """Every greedy step of a DSpark Markov walk over this rank's shard, in
    one launch that exchanges each step's keys with the group.

    Step ``k`` draws the tokens ``draft_markov_shard_keys`` with the keys
    of step ``k - 1`` (the anchors first), reduced with MAX over the group,
    and ``draft_markov_pick`` would, bit for bit.

    Args:
        state: The group's prepared walk.
        block_logits: BF16 ``[S, B, V]`` base logits of the shard's ``S``
            steps, unit column stride, ``B`` within ``state.max_rows``.
        anchors: Int32/int64 ``[B]`` ids the walk starts from, any stride.
        embedding: BF16 contiguous ``[vocab, rank]`` Markov table.
        projection: BF16 contiguous ``[P, rank]`` projection rows of the
            shard's first ``P <= V`` columns; later columns take no bias.
        vocab_start: Global id of the shard's column 0.
        tokens_out: Int32/int64 ``[B, S + 1]``: the anchors (a negative
            padding id records as 0), then each step's tokens.

    Returns:
        ``tokens_out``.
    """
    return state.run(
        block_logits,
        anchors,
        embedding,
        projection,
        vocab_start=vocab_start,
        tokens_out=tokens_out,
    )


# Columns per scale of the optional quantized norm output, by the scales'
# type, and the constants of the token-group quantizer's 128-column form that
# the fused epilogue reproduces.
FP8_GROUP_SIZE = 128
FP8_UE8M0_GROUP_SIZE = 32
FP8_E4M3_MAX = 448.0
FP8_SCALE_EPS = 1e-10


def check_fp8_group_outputs(
    rows: int,
    width: int,
    fp8_out: torch.Tensor | None,
    fp8_scales_out: torch.Tensor | None,
) -> bool:
    """Validate the optional FP8 outputs of a fused norm; return if requested.

    Args:
        rows: Rows of the norm output.
        width: Columns of the norm output, a multiple of the scales' group
            size when the outputs are requested.
        fp8_out: Contiguous ``torch.float8_e4m3fn [rows, width]`` codes, or
            None.
        fp8_scales_out: Contiguous scales, FP32 ``[rows, width //
            FP8_GROUP_SIZE]`` or UE8M0 uint8 ``[rows, width //
            FP8_UE8M0_GROUP_SIZE]``, or None; given exactly when ``fp8_out``
            is.

    Returns:
        Whether the FP8 outputs are requested.

    Raises:
        ValueError: Only one of the two is given, or one does not match.
    """
    if fp8_out is None and fp8_scales_out is None:
        return False
    if fp8_out is None or fp8_scales_out is None:
        raise ValueError("fp8_out and fp8_scales_out must be given together")
    ue8m0 = fp8_scales_out.dtype == torch.uint8
    group_size = FP8_UE8M0_GROUP_SIZE if ue8m0 else FP8_GROUP_SIZE
    if width % group_size:
        raise ValueError(
            f"FP8 group outputs need a width divisible by {group_size}, " f"got {width}"
        )
    groups = width // group_size
    scales_dtype = torch.uint8 if ue8m0 else torch.float32
    for name, tensor, shape, dtype in (
        ("fp8_out", fp8_out, (rows, width), torch.float8_e4m3fn),
        ("fp8_scales_out", fp8_scales_out, (rows, groups), scales_dtype),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != dtype
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be a contiguous {dtype} {list(shape)}, got a "
                f"{tensor.dtype} {list(tensor.shape)} with strides "
                f"{tensor.stride()}"
            )
    return True


def fp8_group_quantize_into(
    values: torch.Tensor, fp8_out: torch.Tensor, fp8_scales_out: torch.Tensor
) -> None:
    """Quantize BF16 rows per column group into the given FP8 outputs.

    The standalone token-group quantizer. FP32 scales take its reciprocal
    form: per 128 columns, ``scale = max(amax, 1e-10) / 448`` and ``code =
    e4m3(clamp(y * (1 / scale), -448, 448))``, all in FP32. uint8 scales take
    its UE8M0 form per 32 columns. The row-owned kernel's epilogue
    (``_iris_fp8_group_quantize``) reproduces it bit for bit; routes without
    that epilogue run this on their norm output.

    Args:
        values: Contiguous BF16 ``[rows, width]`` values.
        fp8_out: Codes destination, as ``check_fp8_group_outputs`` requires.
        fp8_scales_out: Scales destination, as ``check_fp8_group_outputs``
            requires.
    """
    from tokenspeed_kernel.ops.quantization.triton import (
        _fp8_group32_ue8m0_quantize,
        _fp8_token_group_quantize_kernel,
    )

    rows, width = values.shape
    assert values.dtype == torch.bfloat16 and values.is_contiguous()
    check_fp8_group_outputs(rows, width, fp8_out, fp8_scales_out)
    if fp8_scales_out.dtype == torch.uint8:
        if values.numel():
            _fp8_group32_ue8m0_quantize[(values.numel() // FP8_UE8M0_GROUP_SIZE,)](
                values,
                fp8_out,
                fp8_scales_out,
                K=width,
                X0=width,
                num_warps=1,
                num_stages=1,
            )
        return
    groups = rows * (width // FP8_GROUP_SIZE)
    if groups == 0:
        return
    # Consecutive groups per single-wave program, the tile the quantizer
    # takes for its reciprocal form on gfx950; no code depends on the tile.
    groups_per_program = 16
    _fp8_token_group_quantize_kernel[(triton.cdiv(groups, groups_per_program),)](
        values,
        fp8_out,
        fp8_scales_out,
        groups,
        FP8_GROUP_SIZE,
        FP8_SCALE_EPS,
        -FP8_E4M3_MAX,
        FP8_E4M3_MAX,
        BLOCK=FP8_GROUP_SIZE,
        GROUPS_PER_PROGRAM=groups_per_program,
        USE_RECIPROCAL=True,
        num_warps=1,
        num_stages=1,
    )


class IrisAllReduceResidualRMSNorm(object):
    """Fused all-reduce, residual add and RMSNorm of one group and width.

    Where the row-owned Lamport kernel serves the group and width (gfx950,
    TP4/TP8, ``LamportResidualRMSNorm.supported``), every call reduces
    through it in one launch per window of up to ``MAX_ROWS`` rows, reading
    the caller's partial in place: no staging copy and no device barrier.
    Otherwise decode-sized rows take the sentinel mailbox below and larger
    ones the staged pull between two device barriers.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        rank_in_group: int,
        max_token_num: int,
        hidden_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        heap_size: int | None = None,
        device: torch.device = None,
        persistent: bool = False,
    ) -> None:
        assert (
            type(group) == dist.ProcessGroup
        ), f"Expected dist.ProcessGroup, got {type(group)}"
        assert dist.is_initialized(), (
            "torch.distributed must be initialized before constructing "
            "IrisAllReduceResidualRMSNorm; call dist.init_process_group() first."
        )
        assert _platform.is_amd, (
            "IrisAllReduceResidualRMSNorm currently targets AMD ROCm; "
            f"got non-AMD platform: {_platform}"
        )

        self.group = group
        self.rank_in_group = rank_in_group
        self.world_size = group.size()
        self.max_token_num = max_token_num
        self.hidden_dim = hidden_dim
        self.dtype = dtype
        self.device = device or torch.device(f"cuda:{torch.cuda.current_device()}")

        if heap_size is None:
            buf_bytes = max_token_num * hidden_dim * dtype.itemsize
            heap_size = max(1 << 28, 4 * buf_bytes + (16 << 20))
        from tokenspeed_kernel.ops.communication._iris import get_or_create_context

        self._ctx = get_or_create_context(heap_size=heap_size)
        self._row_owned: "LamportResidualRMSNorm | None" = self._prepare_row_owned()
        self._prefill_all_reduce: "StagedPullTwoShot | None" = None
        self._input_buf: torch.Tensor | None = None
        self._lamport = None
        if self._row_owned is None:
            free_gpu_memory_begin = _get_available_gpu_memory(
                torch.cuda.current_device()
            )
            self._input_buf = self._ctx.zeros((max_token_num, hidden_dim), dtype=dtype)
            free_gpu_memory_after = _get_available_gpu_memory(
                torch.cuda.current_device()
            )
            logger.info(
                "Iris AR+RMSNorm symmetric-heap buffer allocated: "
                f"{free_gpu_memory_begin - free_gpu_memory_after!s} GB",
            )

        self._rank_start = 0
        self._rank_stride = 1
        self._iris_rank = dist.get_rank()
        # Peer pointers carry no alignment; heap rows start at row-size multiples.
        self._peer_load_hint = math.gcd(hidden_dim * dtype.itemsize, 16)

        self.persistent = persistent
        self._num_programs = (
            torch.cuda.get_device_properties(self.device).multi_processor_count
            if persistent
            else 0
        )
        if self._row_owned is None:
            self._lamport = self._prepare_lamport()

    def _prepare_row_owned(self) -> "LamportResidualRMSNorm | None":
        """The row-owned fused reduction's mailboxes, or None.

        Collective: every rank of the group prepares it in the same order,
        before graph capture. Its mailboxes hold ``MAX_ROWS`` rows (fewer
        when ``max_token_num`` is smaller); larger calls run one launch per
        window of rows.
        """
        if (
            self.dtype != torch.bfloat16
            or not iris_lamport_residual_rmsnorm_supported(
                self.world_size, self.hidden_dim, self.dtype
            )
            # Preparing it synchronizes the group; every rank captures alike.
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        from tokenspeed_kernel.ops.communication._iris import IrisGroup
        from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
            LamportResidualRMSNorm,
        )

        peers = IrisGroup(self._ctx, self.group, self.rank_in_group, self.device)
        state = LamportResidualRMSNorm(
            peers,
            min(self.max_token_num, LamportResidualRMSNorm.MAX_ROWS),
            self.hidden_dim,
        )
        peers.finish_prepare()
        return state

    def _prepare_lamport(self):
        """A sentinel mailbox for decode-sized rows, or None.

        Rows of up to ``_LAMPORT_MAX_ROWS`` reduce through it in one launch,
        with no input copy or device barrier, then take the same residual
        add and norm. It needs the group to be the whole world (the heap
        bases are ordered by global rank) and room left on the heap.
        """
        max_numel = (
            min(self.max_token_num, _LAMPORT_MAX_ROWS) * self.hidden_dim // 512 * 512
        )
        if (
            not _platform.is_cdna4
            or self.world_size not in (4, 8)
            or self.world_size != dist.get_world_size()
            or self.dtype != torch.bfloat16
            or self.hidden_dim % 8 != 0
            or max_numel == 0
            # Preparing it synchronizes the group; every rank captures alike.
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        try:
            region = self._ctx.empty(
                (3, self.world_size, max_numel), dtype=torch.bfloat16
            )
        except Exception:  # the heap is fully allocated
            region = None
        else:
            region.view(torch.int32).fill_(-2147483648)
        # This collective orders every rank's fill before any peer pushes here.
        allocated = torch.tensor([int(region is not None)], device=self.device)
        dist.all_reduce(allocated, op=dist.ReduceOp.MIN, group=self.group)
        if not allocated.item():
            logger.info("Iris AR+RMSNorm keeps the pull path: no heap room")
            return None
        epochs = torch.zeros(max_numel // 512, dtype=torch.int32, device=self.device)
        bases = [int(base) for base in self._ctx.get_heap_bases().tolist()]
        offset = region.data_ptr() - bases[self._iris_rank]
        addresses = tuple(base + offset for base in bases[: self.world_size])
        return region, epochs, addresses, max_numel

    @property
    def supports_moe_combine(self) -> bool:
        """Whether ``fused_moe_combine`` serves this group and width."""
        return self._row_owned is not None

    def prepare_prefill_all_reduce(self, max_rows: int) -> "StagedPullTwoShot":
        """Carve staging and scratch from this group's existing Iris heap."""
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            StagedPullTwoShot,
        )

        if self._row_owned is None or max_rows <= 0:
            raise ValueError("Prefill two-shot requires a prepared row-owned group")
        peers = self._row_owned.peers
        numel = max_rows * self.hidden_dim
        if self._prefill_all_reduce is None:
            self._prefill_all_reduce = StagedPullTwoShot(peers, numel, self.dtype)
            peers.finish_prepare()
        elif not self._prefill_all_reduce.can_run(numel):
            raise ValueError("The prepared prefill two-shot capacity is too small")
        return self._prefill_all_reduce

    def fused_moe_combine(
        self,
        route_outputs: torch.Tensor,
        route_weights: torch.Tensor,
        shared_outputs: torch.Tensor | None,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        fp8_out: torch.Tensor | None = None,
        fp8_scales_out: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``fused`` on the MoE finalize of each rank's deferred routes.

        The row-owned kernel computes each rank's partial from its routes as
        it reads them (``LamportResidualRMSNorm.run_moe_combine``), bitwise
        the slot-sum finalize of the MoE kernel, so no finalize launch runs.
        Needs ``supports_moe_combine``. ``fp8_out`` and ``fp8_scales_out`` are
        as for ``fused``, always filled by the kernel's epilogue.
        """
        if self._row_owned is None:
            raise RuntimeError("the fused MoE combine needs the row-owned kernel")
        num_tokens, top_k = route_weights.shape
        assert num_tokens <= self.max_token_num
        assert residual.shape == (num_tokens, self.hidden_dim)
        assert residual.is_contiguous()
        fp8 = check_fp8_group_outputs(
            num_tokens, self.hidden_dim, fp8_out, fp8_scales_out
        )
        norm_out = torch.empty_like(residual)
        residual_out = torch.empty_like(residual)
        window = self._row_owned.max_rows
        for start in range(0, num_tokens, window):
            end = min(start + window, num_tokens)
            self._row_owned.run_moe_combine(
                route_outputs[start * top_k : end * top_k],
                route_weights[start:end],
                None if shared_outputs is None else shared_outputs[start:end],
                residual[start:end],
                weight,
                eps,
                norm_out=norm_out[start:end],
                residual_out=residual_out[start:end],
                fp8_out=fp8_out[start:end] if fp8 else None,
                fp8_scales_out=fp8_scales_out[start:end] if fp8 else None,
            )
        return norm_out, residual_out

    def fused(
        self,
        input_tensor: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        *,
        fp8_out: torch.Tensor | None = None,
        fp8_scales_out: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(rmsnorm(all_reduce(input) + residual), the new residual)``.

        ``fp8_out`` (FP8 E4M3 ``[tokens, hidden]``) and ``fp8_scales_out``
        (FP32 ``[tokens, hidden // 128]`` or UE8M0 uint8 ``[tokens, hidden //
        32]``), both contiguous and given together, also receive the BF16 norm
        output quantized per column group, bitwise as the token-group
        quantizer (``fp8_group_quantize_into``) would write it. The row-owned kernel
        writes them in its own launches; the sentinel-mailbox and staged-pull
        routes have no such epilogue and run that quantizer after their
        launches. None means no FP8 output.
        """
        assert input_tensor.dtype == self.dtype, (
            f"Iris AR+RMSNorm dtype mismatch: input={input_tensor.dtype}, "
            f"backend={self.dtype}"
        )
        assert input_tensor.dim() == 2, (
            f"input must be 2-D (num_tokens, hidden_dim), got "
            f"shape={input_tensor.shape}"
        )
        assert (
            input_tensor.shape == residual.shape
        ), f"residual shape {residual.shape} != input shape {input_tensor.shape}"
        assert input_tensor.shape[1] == self.hidden_dim, (
            f"hidden_dim mismatch: input={input_tensor.shape[1]} vs "
            f"backend={self.hidden_dim}"
        )
        num_tokens = input_tensor.shape[0]
        assert num_tokens <= self.max_token_num, (
            f"num_tokens ({num_tokens}) exceeds max_token_num "
            f"({self.max_token_num})"
        )
        assert weight.shape == (
            self.hidden_dim,
        ), f"weight shape {weight.shape} != ({self.hidden_dim},)"
        assert input_tensor.is_contiguous() and residual.is_contiguous()
        fp8 = check_fp8_group_outputs(
            num_tokens, self.hidden_dim, fp8_out, fp8_scales_out
        )

        if norm_out is None:
            norm_out = torch.empty_like(input_tensor)
        if residual_out is None:
            residual_out = torch.empty_like(residual)
        if self._row_owned is not None:
            # Each window is a complete launch of the self-synchronizing
            # protocol, so windows need nothing between them.
            window = self._row_owned.max_rows
            for start in range(0, num_tokens, window):
                end = min(start + window, num_tokens)
                self._row_owned.run(
                    input_tensor[start:end],
                    residual[start:end],
                    weight,
                    eps,
                    norm_out=norm_out[start:end],
                    residual_out=residual_out[start:end],
                    fp8_out=fp8_out[start:end] if fp8 else None,
                    fp8_scales_out=fp8_scales_out[start:end] if fp8 else None,
                )
            return norm_out, residual_out

        norm_out, residual_out = self._fused_sentinel_or_pull(
            input_tensor, residual, weight, eps, norm_out, residual_out
        )
        if fp8:
            fp8_group_quantize_into(norm_out, fp8_out, fp8_scales_out)
        return norm_out, residual_out

    def _fused_sentinel_or_pull(
        self,
        input_tensor: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_out: torch.Tensor,
        residual_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``fused`` without the row-owned kernel, into its outputs.

        Rows of up to the sentinel mailbox's capacity reduce through it, then
        take the residual add and norm in a second launch; larger ones take
        the staged pull between two device barriers.

        Returns:
            ``(norm_out, residual_out)``.
        """
        from tokenspeed_kernel.ops.communication._iris.all_reduce import (
            iris_arch_policy,
            iris_lamport_bf16_allreduce,
            iris_pull_oneshot_rmsnorm,
            iris_pull_oneshot_rmsnorm_persistent,
            iris_residual_rmsnorm_rows,
        )

        num_tokens = input_tensor.shape[0]
        numel = input_tensor.numel()
        if (
            self._lamport is not None
            and 0 < numel <= self._lamport[3]
            and numel % 512 == 0
        ):
            region, epochs, addresses, max_numel = self._lamport
            reduced = torch.empty(
                input_tensor.shape, dtype=torch.float32, device=input_tensor.device
            )
            iris_lamport_bf16_allreduce[(numel // 512,)](
                input_tensor,
                region,
                reduced,
                epochs,
                addresses,
                RANK=self._iris_rank,
                WORLD_SIZE=self.world_size,
                total_elements=numel,
                MAX_ELEMENTS=max_numel,
                NUM_STAGES=3,
                PEER_SIGNAL_STORE_CACHE=iris_arch_policy().peer_signal_store,
                OUTPUT_FP32=True,
                num_warps=1,
            )
            iris_residual_rmsnorm_rows[(num_tokens,)](
                reduced,
                residual,
                weight,
                norm_out,
                residual_out,
                num_tokens,
                HIDDEN_SIZE=self.hidden_dim,
                BLOCK_SIZE=triton.next_power_of_2(self.hidden_dim),
                EPS=eps,
                num_warps=8,
            )
            return norm_out, residual_out

        in_view = self._input_buf[:num_tokens, :]
        in_view.copy_(input_tensor)

        self._ctx.device_barrier()

        heap_bases = self._ctx.get_heap_bases()
        BLOCK_SIZE = triton.next_power_of_2(self.hidden_dim)
        if self.persistent:
            kernel = iris_pull_oneshot_rmsnorm_persistent
            grid = (min(num_tokens, self._num_programs),)
        else:
            kernel = iris_pull_oneshot_rmsnorm
            grid = (num_tokens,)
        kernel[grid](
            in_view,
            residual,
            weight,
            norm_out,
            residual_out,
            num_tokens,
            heap_bases,
            iris_rank=self._iris_rank,
            world_size=self.world_size,
            rank_start=self._rank_start,
            rank_stride=self._rank_stride,
            HIDDEN_SIZE=self.hidden_dim,
            BLOCK_SIZE=BLOCK_SIZE,
            EPS=eps,
            PEER_LOAD_HINT=self._peer_load_hint,
            num_warps=8,
        )
        # Ensure all peer loads finish before the next call reuses _input_buf.
        self._ctx.device_barrier()
        return norm_out, residual_out


def create_iris_ar_rmsnorm_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_token_num: int,
    hidden_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    heap_size: int | None = None,
    device: torch.device = None,
    persistent: bool = False,
) -> "IrisAllReduceResidualRMSNorm":
    return IrisAllReduceResidualRMSNorm(
        group=group,
        rank_in_group=rank_in_group,
        max_token_num=max_token_num,
        hidden_dim=hidden_dim,
        dtype=dtype,
        heap_size=heap_size,
        device=device,
        persistent=persistent,
    )


def iris_moe_combine_allreduce_residual_rmsnorm(
    state: "IrisAllReduceResidualRMSNorm",
    route_outputs: torch.Tensor,
    route_weights: torch.Tensor,
    shared_outputs: torch.Tensor | None,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    fp8_out: torch.Tensor | None = None,
    fp8_scales_out: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return state.fused_moe_combine(
        route_outputs,
        route_weights,
        shared_outputs,
        residual,
        weight,
        eps,
        fp8_out=fp8_out,
        fp8_scales_out=fp8_scales_out,
    )


def iris_allreduce_residual_rmsnorm(
    state: "IrisAllReduceResidualRMSNorm",
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    norm_out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
    *,
    fp8_out: torch.Tensor | None = None,
    fp8_scales_out: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return state.fused(
        input_tensor=input_tensor,
        residual=residual,
        weight=weight,
        eps=eps,
        norm_out=norm_out,
        residual_out=residual_out,
        fp8_out=fp8_out,
        fp8_scales_out=fp8_scales_out,
    )
