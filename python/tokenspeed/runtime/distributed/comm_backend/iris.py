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

"""Iris collectives with persistent, per-group symmetric states."""

import math
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.iris import iris_all_reduce_max_bytes
from tokenspeed_kernel.ops.communication.iris_support import iris_kernels_supported
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_backend.base import CommBackend, Group
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.all_gather import IrisAllGather
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        ProducerAllReduce,
    )
    from tokenspeed_kernel.ops.communication._iris.broadcast import IrisBroadcast
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.topk_merge import (
        IrisTopkGatherMerge,
    )
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
        IrisPullExchange,
    )
    from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax
    from tokenspeed_kernel.ops.communication.iris import IrisAllReduce

_DEFAULT_PRODUCER_DIRECT_MAX_BYTES = 1024 * 1024
# Fewer decode rows keep the gathered owned top-k: the gather-merge's
# whole-row round, which skewed rows take, costs more than it saves there.
_TOPK_MERGE_MIN_ROWS = 48


class IrisBackend(CommBackend):
    """Keep direct handles to the Iris states prepared for each group/dtype."""

    def __init__(
        self,
        fallback: CommBackend,
        producer_direct_max_bytes: int = _DEFAULT_PRODUCER_DIRECT_MAX_BYTES,
    ):
        self._fallback = fallback
        self._instances: dict[tuple[Group, torch.dtype], IrisAllReduce] = {}
        self._gathers: dict[tuple[Group, torch.dtype], IrisAllGather] = {}
        self._broadcasts: dict[Group, IrisBroadcast] = {}
        self._ordinary_all_reduces: dict[Group, ProducerAllReduce] = {}
        self._pull_exchanges: dict[Group, IrisPullExchange] = {}
        self._word_maxes: dict[Group, LamportWordMax] = {}
        self._topk_merges: dict[Group, IrisTopkGatherMerge] = {}
        self._producer_direct_max_bytes = producer_direct_max_bytes
        # Staged payload bounds a model prepared above the default, per group.
        self._staged_limits: dict[tuple[Group, torch.dtype], int] = {}
        # Elements of each group's Lamport two-shot that the heap reserves
        # (reserve_lamport_two_shot), for its later preparation.
        self._lamport_two_shot_reservations: dict[Group, int] = {}

    @property
    def producer_direct_max_bytes(self) -> int:
        return self._producer_direct_max_bytes

    def _default_capacities(self, group: Group, dtype: torch.dtype) -> tuple[int, int]:
        """Staged and producer-direct elements of a state this backend creates.

        Both cover the group's Iris all-reduce window
        (``iris_all_reduce_max_bytes``), the payloads Iris reduces faster than
        RCCL; producer-direct memory holds at least the configured bytes.
        Models that prepare their own capacities keep them.
        """
        window = iris_all_reduce_max_bytes(len(group))
        return (
            window // dtype.itemsize,
            max(window, self._producer_direct_max_bytes) // dtype.itemsize,
        )

    def _producer_direct_capacity_bytes(self, group: Group, dtype: torch.dtype) -> int:
        """Producer-direct bytes of the group's state, prepared or default."""
        state = self.state(group, dtype)
        if state is not None:
            return state.producer_direct_max_numel * state.dtype.itemsize
        return self._default_capacities(group, dtype)[1] * dtype.itemsize

    def state(self, group: Group, dtype: torch.dtype) -> "IrisAllReduce | None":
        """Return this group's prepared all-reduce state without allocating."""
        return self._instances.get((group, dtype))

    def install(self, group: Group, state: "IrisAllReduce") -> None:
        """Bind a state reserved alongside a model's fused operations."""
        previous = self.state(group, state.dtype)
        if previous is not None and previous is not state:
            raise RuntimeError("cannot replace a prepared Iris all-reduce state")
        self._instances[group, state.dtype] = state

    def install_all_gather(self, group: Group, state: "IrisAllGather") -> None:
        """Bind a prepared gather without replacing captured storage."""
        key = (group, state.producer.data.dtype)
        previous = self._gathers.get(key)
        if previous is not None and previous is not state:
            raise RuntimeError("cannot replace a prepared Iris all-gather")
        self._gathers[key] = state

    def install_broadcast(self, group: Group, state: "IrisBroadcast") -> None:
        """Bind a prepared broadcast without replacing captured mailboxes."""
        previous = self._broadcasts.get(group)
        if previous is not None and previous is not state:
            raise RuntimeError("cannot replace a prepared Iris broadcast")
        self._broadcasts[group] = state

    def install_ordinary_all_reduce(
        self, group: Group, reduction: "ProducerAllReduce"
    ) -> None:
        """Serve the group's ordinary BF16 all-reduces with a model's reduction.

        The reduction then reduces every caller-owned tensor it admits, before
        the generic staged path, sharing its mailboxes and producer buffer
        with the model's own uses in stream order.
        """
        previous = self._ordinary_all_reduces.get(group)
        if previous is not None and previous is not reduction:
            raise RuntimeError("cannot replace a prepared Iris reduction")
        self._ordinary_all_reduces[group] = reduction

    def _prepared_reduction(
        self, tensor: torch.Tensor, group: Group, op
    ) -> "ProducerAllReduce | None":
        reduction = self._ordinary_all_reduces.get(group)
        if (
            reduction is None
            or op not in (None, torch.distributed.ReduceOp.SUM)
            or not reduction.can_reduce_ordinary(tensor, rccl_fallback=True)
        ):
            return None
        return reduction

    def install_topk_merge(self, group: Group, state: "IrisTopkGatherMerge") -> None:
        """Bind a prepared top-k gather-merge without replacing captured
        mailboxes."""
        previous = self._topk_merges.get(group)
        if previous is not None and previous is not state:
            raise RuntimeError("cannot replace a prepared Iris top-k gather-merge")
        self._topk_merges[group] = state

    def supports_gather_owned_topk(
        self, rows: int, topk: int, group: Group, rider_bytes: int
    ) -> bool:
        state = self._topk_merges.get(group)
        return (
            state is not None
            and rows >= _TOPK_MERGE_MIN_ROWS
            and state.serves(rows, topk, rider_bytes)
        )

    def gather_owned_topk(
        self,
        scores: torch.Tensor,
        positions: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        group: Group,
        *,
        page_size: int,
        out: torch.Tensor,
        lens_out: torch.Tensor,
        rider: torch.Tensor | None = None,
        gathered_rider: torch.Tensor | None = None,
    ) -> None:
        self._topk_merges[group].select(
            scores,
            positions,
            local_page_table,
            query_requests,
            page_size=page_size,
            out=out,
            lens_out=lens_out,
            rider=rider,
            gathered_rider=gathered_rider,
        )

    def install_pull_exchange(self, group: Group, state: "IrisPullExchange") -> None:
        """Bind a prepared pull exchange without replacing captured storage."""
        previous = self._pull_exchanges.get(group)
        if previous is not None and previous is not state:
            raise RuntimeError("cannot replace a prepared Iris pull exchange")
        self._pull_exchanges[group] = state

    def pull_exchange(self, group: Group) -> "IrisPullExchange | None":
        """The group's installed pull exchange, or None."""
        return self._pull_exchanges.get(group)

    def lends_exchange_input(self, nbytes: int, group: Group) -> bool:
        """Whether :meth:`acquire_exchange_input` of ``nbytes`` borrows the
        group's pull exchange input."""
        state = self._pull_exchanges.get(group)
        return state is not None and 0 < nbytes <= state.max_bytes

    def acquire_exchange_input(
        self, nbytes: int, like: torch.Tensor, group: Group
    ) -> torch.Tensor:
        """Borrow the group's pull exchange input when it holds ``nbytes``."""
        state = self._pull_exchanges.get(group)
        borrowed = None if state is None else state.input(nbytes)
        if borrowed is None:
            return super().acquire_exchange_input(nbytes, like, group)
        return borrowed

    def try_combine_records(
        self,
        records: torch.Tensor,
        group: Group,
        *,
        head_dim: int,
        partial_dtype: torch.dtype,
        output_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Pull and combine records borrowed from the group's pull exchange."""
        state = self._pull_exchanges.get(group)
        if state is None or not state.can_combine_records(
            records,
            head_dim=head_dim,
            partial_dtype=partial_dtype,
            output_dtype=output_dtype,
        ):
            return None
        return state.combine_records(records, head_dim=head_dim)

    def get_prepared_all_gather(
        self, group: Group, dtype: torch.dtype
    ) -> "IrisAllGather | None":
        return self._gathers.get((group, dtype))

    def _pull_word_max(self, words: torch.Tensor, group: Group) -> bool:
        """Reduce int64 words with MAX through the pull exchange.

        Serves groups the Lamport word MAX does not (two ranks): every rank's
        words are gathered and reduced locally, exactly. The exchange moves
        16-byte shares, so an odd count gains a pad word holding the MAX
        identity.

        Args:
            words: One-dimensional int64 words; overwritten in place with the
                group's elementwise MAX when the call succeeds.
            group: Global ranks of the reduction.

        Returns:
            True when the MAX completed in place; False when it did not run,
            and the caller must reduce the words another way (RCCL).
        """
        exchange = self._pull_exchanges.get(group)
        if exchange is None or words.dtype != torch.int64 or words.dim() != 1:
            return False
        numel = words.numel()
        padded = numel + numel % 2
        source = exchange.input(padded * words.element_size())
        gathered = torch.empty(
            (len(group), padded), dtype=torch.int64, device=words.device
        )
        if source is None or not exchange.can_all_gather(gathered, source):
            return False
        source = source.view(torch.int64)
        source[:numel].copy_(words)
        source[numel:].fill_(torch.iinfo(torch.int64).min)
        exchange.all_gather(gathered, source)
        words.copy_(gathered[:, :numel].amax(dim=0))
        return True

    def broadcast_from_first_rank(self, tensor: torch.Tensor, group: Group) -> bool:
        state = self._broadcasts.get(group)
        if state is None or not state.can_run(tensor):
            return False
        state.run(tensor)
        return True

    def install_word_max(self, group: Group, state: "LamportWordMax") -> None:
        """Bind a prepared word MAX without replacing captured mailboxes."""
        previous = self._word_maxes.get(group)
        if previous is not None and previous is not state:
            raise RuntimeError("cannot replace a prepared Iris word max")
        self._word_maxes[group] = state

    def prepare_word_max(self, group: Group, max_rows: int) -> bool:
        from tokenspeed_kernel.ops.communication.iris import (
            iris_lamport_word_max_supported,
            prepare_iris_lamport_word_max,
        )

        if not iris_lamport_word_max_supported(len(group)):
            return False
        from tokenspeed_kernel.ops.communication._iris.word_max import LamportWordMax

        state = self._word_maxes.get(group)
        if state is None:
            # The mailboxes come from the group's shared heap, through its
            # ordinary all-reduce state; calls past the kernel's row limit
            # keep the all-reduce MAX.
            state = prepare_iris_lamport_word_max(
                self._get_or_create(group, torch.bfloat16),
                min(max_rows, LamportWordMax.MAX_ROWS),
            )
            self.install_word_max(group, state)
        return state.max_rows >= max_rows

    def vocab_argmax(
        self, logits: torch.Tensor, group: Group, vocab_offset: int
    ) -> torch.Tensor | None:
        state = self._word_maxes.get(group)
        if state is None or not state.can_argmax(logits):
            return None
        out = torch.empty(logits.shape[0], dtype=torch.int64, device=logits.device)
        return state.argmax(logits, vocab_offset, out)

    def prepare_broadcast(self, group: Group, cap_bytes: int) -> bool:
        """Prepare ``group``'s rank-zero broadcast of int32 words, unless one is
        installed already; its mailboxes come from the group's shared heap.

        Collective, before graph capture. Only calls that fit one round of
        the mailboxes take it (``iris_broadcast_supported``); larger ones keep
        RCCL. Returns whether calls of up to ``cap_bytes`` take one round of
        the group's broadcast.
        """
        from tokenspeed_kernel.ops.communication.iris import (
            iris_broadcast_capacity_bytes,
            iris_broadcast_supported,
            prepare_iris_broadcast,
        )

        if not iris_broadcast_supported(len(group), cap_bytes):
            return False
        state = self._broadcasts.get(group)
        if state is None:
            state = prepare_iris_broadcast(
                self._get_or_create(group, torch.bfloat16), -(-cap_bytes // 4)
            )
            self.install_broadcast(group, state)
        return iris_broadcast_capacity_bytes(state) >= cap_bytes

    def try_word_max(self, words: torch.Tensor, group: Group) -> bool:
        state = self._word_maxes.get(group)
        if state is None:
            return self._pull_word_max(words, group)
        if (
            words.dtype != torch.int64
            or words.dim() != 1
            or not 0 < words.numel() <= state.max_rows
        ):
            return False
        from tokenspeed_kernel.ops.communication.iris import iris_lamport_word_max

        # Layout is fixed up locally; every rank still runs the same launch.
        if words.is_contiguous():
            iris_lamport_word_max(state, words, out=words)
        else:
            words.copy_(iris_lamport_word_max(state, words.contiguous()))
        return True

    def _create(
        self,
        group: Group,
        dtype: torch.dtype,
        staged_max_numel: int,
        producer_direct_max_numel: int,
    ) -> "IrisAllReduce":
        from tokenspeed_kernel.ops.communication.iris import create_iris_state

        state = create_iris_state(
            group=pg_manager.get_process_group("nccl", group),
            rank_in_group=group.index(dist.get_rank()),
            staged_max_numel=staged_max_numel,
            producer_direct_max_numel=producer_direct_max_numel,
            dtype=dtype,
            heap_size=None,
            device=torch.device(f"cuda:{torch.cuda.current_device()}"),
        )
        self.install(group, state)
        return state

    def _get_or_create(self, group: Group, dtype: torch.dtype) -> "IrisAllReduce":
        state = self.state(group, dtype)
        if state is None:
            state = self._create(group, dtype, *self._default_capacities(group, dtype))
        return state

    def prepare_all_reduce_runtime(self, group: Group, dtype: torch.dtype) -> bool:
        """Create the ordinary state without replacing model-prepared capacities."""
        if len(group) <= 1 or not current_platform().is_amd or dtype != torch.bfloat16:
            return False
        self._get_or_create(group, dtype)
        return True

    def reserve_lamport_two_shot(
        self, group: Group, max_numel: int, dtype: torch.dtype
    ) -> None:
        """Reserve the heap of ``group``'s Lamport two-shot (CDNA4 TP4 BF16)
        before the heap exists; nothing for other groups."""
        from tokenspeed_kernel.ops.communication.iris import (
            IrisAllReduce,
            reserve_iris_heap,
        )

        if not IrisAllReduce.lamport_two_shot_supported(len(group), dtype):
            return
        reserve_iris_heap(
            f"lamport_two_shot{group}",
            IrisAllReduce.lamport_two_shot_heap_bytes(max_numel, len(group)),
        )
        self._lamport_two_shot_reservations[group] = max_numel

    def prepare_lamport_two_shot(
        self, group: Group, max_numel: int, dtype: torch.dtype
    ) -> bool:
        """Enable the Lamport two-shot on ``group``'s all-reduce state, which
        is created here if no earlier preparation did.

        On CDNA4 TP4 it beat the producer pull at every measured decode size,
        with the mHC post fused or not, and it reads its input locally, so a
        partial in ordinary memory needs no staging copy. Larger payloads keep
        the state's other reductions.

        Raises:
            RuntimeError: ``reserve_lamport_two_shot`` reserved fewer than
                ``max_numel`` elements for ``group``: the live heap cannot grow.
        """
        from tokenspeed_kernel.ops.communication.iris import IrisAllReduce

        if not IrisAllReduce.lamport_two_shot_supported(len(group), dtype):
            return False
        reserved = self._lamport_two_shot_reservations.get(group, 0)
        if reserved < max_numel:
            raise RuntimeError(
                f"The Iris heap reserves {reserved} elements of the Lamport "
                f"two-shot of group {group}, not {max_numel}: reserve them "
                "before the heap exists"
            )
        self._get_or_create(group, dtype).enable_lamport_two_shot(max_numel)
        return True

    def prepare_all_reduce_buffers(
        self,
        group: Group,
        *,
        staged_max_numel: int,
        producer_direct_max_numel: int,
        dtype: torch.dtype,
    ) -> bool:
        """Allocate fixed capacities before cache planning and graph capture."""
        if len(group) <= 1 or not current_platform().is_amd:
            return False
        if dtype != torch.bfloat16:
            return False
        requested = (staged_max_numel, producer_direct_max_numel)
        if min(requested) < 0 or not any(requested):
            raise ValueError(f"invalid all-reduce buffer capacities: {requested}")
        state = self.state(group, dtype)
        if state is None:
            self._create(group, dtype, *requested)
        else:
            available = (state.staged_max_numel, state.producer_direct_max_numel)
            if any(have < need for have, need in zip(available, requested)):
                raise RuntimeError(
                    "all-reduce buffers were initialized below the requested "
                    f"capacities: available={available}, requested={requested}"
                )
        # Ordinary all-reduces up to the prepared capacity stay on Iris: its
        # two-shot matches RCCL at prefill sizes (8192 x 5120 BF16 on 4x
        # gfx950: 788 us against 811 us).
        self._staged_limits[group, dtype] = max(
            self._staged_limits.get((group, dtype), 0), staged_max_numel
        )
        return True

    def can_run(self, tensor: torch.Tensor, group: Group, op=None) -> bool:
        """Check ordinary eligibility without allocating collective state."""
        if len(group) <= 1 or not current_platform().is_amd:
            return False
        if self._prepared_reduction(tensor, group, op) is not None:
            return True
        state = self.state(group, tensor.dtype)
        max_numel = max(
            self._default_capacities(group, tensor.dtype)[0],
            self._staged_limits.get((group, tensor.dtype), 0),
        )
        if state is not None:
            max_numel = min(max_numel, state.staged_max_numel)
        return (
            op in (None, torch.distributed.ReduceOp.SUM)
            and tensor.is_cuda
            and tensor.is_contiguous()
            and tensor.dtype == torch.bfloat16
            and 0 < tensor.numel() <= max_numel
        )

    def all_reduce(
        self,
        tensor: torch.Tensor | tuple[torch.Tensor, ...],
        group: Group,
        op=None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if not isinstance(tensor, torch.Tensor):
            if self.can_reduce_outputs(tensor, group, op=op):
                from tokenspeed_kernel.ops.communication.iris import (
                    iris_all_reduce_symmetric,
                )

                return iris_all_reduce_symmetric(
                    self.state(group, tensor[0].dtype), tensor
                )
            return super().all_reduce(tensor, group, op=op)
        reduction = self._prepared_reduction(tensor, group, op)
        if reduction is not None:
            return reduction.reduce_ordinary(tensor)
        if self.can_run(tensor, group, op=op):
            from tokenspeed_kernel.ops.communication.iris import iris_all_reduce

            return iris_all_reduce(
                self._get_or_create(group, tensor.dtype), tensor, op=op, safe=False
            )
        return self._fallback.all_reduce(tensor, group, op=op)

    def acquire_all_reduce_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        op=None,
    ) -> tuple[torch.Tensor, ...]:
        """Acquire outputs for a caller using Iris directly on a local group."""
        return self.acquire_outputs(shapes, like, group, spans_nodes=False, op=op)

    def can_acquire_all_reduce_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        op=None,
    ) -> bool:
        return self.can_acquire_outputs(shapes, like, group, spans_nodes=False, op=op)

    def acquire_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        *,
        spans_nodes: bool,
        op=None,
    ) -> tuple[torch.Tensor, ...]:
        """Acquire producer-direct or ordinary outputs for the supplied topology.

        Args:
            shapes: Shapes of the producer's outputs.
            like: Tensor providing device and dtype.
            group: Global ranks participating in the reduction.
            spans_nodes: Whether the group spans multiple nodes.
            op: Reduction operation.

        Returns:
            Writable symmetric views for eligible producers or ordinary tensors.
        """
        if not self.can_acquire_outputs(
            shapes, like, group, spans_nodes=spans_nodes, op=op
        ):
            return super().acquire_all_reduce_outputs(shapes, like, group, op=op)
        from tokenspeed_kernel.ops.communication.iris import iris_acquire_outputs

        return iris_acquire_outputs(self._get_or_create(group, like.dtype), shapes)

    def can_acquire_outputs(
        self,
        shapes: tuple[tuple[int, ...], ...],
        like: torch.Tensor,
        group: Group,
        *,
        spans_nodes: bool,
        op=None,
    ) -> bool:
        """Check producer eligibility without initializing Iris or its heap.

        Args:
            shapes: Shapes of the producer's outputs.
            like: Tensor providing device and dtype.
            group: Global ranks participating in the reduction.
            spans_nodes: Whether the group spans multiple nodes.
            op: Reduction operation.

        Returns:
            Whether Iris can provide writable symmetric views for these outputs.
        """
        if not iris_kernels_supported(current_platform()) or not like.is_cuda:
            return False
        numels = tuple(math.prod(shape) for shape in shapes)
        if (
            op not in (None, torch.distributed.ReduceOp.SUM)
            or not numels
            or any(numel <= 0 for numel in numels)
        ):
            return False
        state = self.state(group, like.dtype)
        max_bytes = self._producer_direct_capacity_bytes(group, like.dtype)
        total_numel = sum(numels)
        if total_numel * like.dtype.itemsize > max_bytes:
            return False
        # Across trays the prepared Lamport mailbox avoids the slower peer pull.
        if spans_nodes and (
            state is None
            or state.lamport is None
            or not state.lamport.can_run(total_numel)
        ):
            return False
        from tokenspeed_kernel.ops.communication.iris import (
            producer_direct_all_reduce_can_run,
        )

        return producer_direct_all_reduce_can_run(
            world_size=len(group),
            total_numel=total_numel,
            dtype=like.dtype,
            max_bytes=max_bytes,
        )

    def supports_all_reduce_mhc_post(self, x: torch.Tensor, group: Group) -> bool:
        """Whether the prepared Lamport two-shot fuses the mHC post for this spec.

        The fused pull is slower than the pull and a separate post, so only
        the Lamport two-shot is admitted.
        """
        if not current_platform().is_cdna4:
            return False
        state = self.state(group, x.dtype)
        return (
            state is not None
            and state.lamport_mhc_post_serves(tuple(x.shape))
            and self.can_acquire_all_reduce_outputs((tuple(x.shape),), x, group)
        )

    def all_reduce_mhc_post(
        self,
        tensor: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        group: Group,
        addend: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Fuse CDNA4 all-reduce and mHC post when prepared Iris state permits.

        A producer-direct ``tensor`` takes the prepared reduction; a partial in
        ordinary memory, or one with an ``addend``, takes the Lamport
        two-shot. Return None on other platforms, without state, or for
        ineligible operands.
        """
        if not current_platform().is_cdna4:
            return None
        state = self.state(group, tensor.dtype)
        if state is None:
            return None
        if addend is None and state.can_reduce_mhc_post(tensor, residual, post, comb):
            return state.all_reduce_symmetric_mhc_post(tensor, residual, post, comb)
        if state.can_reduce_mhc_post_local(tensor, addend, residual, post, comb):
            return state.all_reduce_mhc_post_local(tensor, addend, residual, post, comb)
        return None

    def can_reduce_outputs(
        self,
        tensors: tuple[torch.Tensor, ...],
        group: Group,
        op=None,
    ) -> bool:
        """Recognize producer views by ownership, without searching states."""
        if (
            not iris_kernels_supported(current_platform())
            or op not in (None, torch.distributed.ReduceOp.SUM)
            or not tensors
        ):
            return False
        state = self.state(group, tensors[0].dtype)
        return state is not None and state.owns_outputs(tensors)

    def all_gather(
        self, tensor: torch.Tensor, group: Group, dim: int = 0
    ) -> torch.Tensor:
        if (
            iris_kernels_supported(current_platform())
            and len(group) in (4, 8)
            and tensor.ndim == 2
            and dim in (-1, tensor.ndim - 1)
            and tensor.dtype == torch.bfloat16
            and tensor.is_cuda
            and tensor.is_contiguous()
        ):
            gather = self.get_prepared_all_gather(group, tensor.dtype)
            if gather is None:
                max_bytes = self._producer_direct_capacity_bytes(group, tensor.dtype)
                from tokenspeed_kernel.ops.communication._iris.all_gather import (
                    IrisAllGather,
                    all_gather_columns_can_run,
                )

                if all_gather_columns_can_run(
                    len(group), 1, tensor.shape[1], tensor.dtype, max_bytes
                ):
                    state = self._get_or_create(group, tensor.dtype)
                    gather = IrisAllGather(state.producer)
                    self.install_all_gather(group, gather)
                    state.peers.finish_prepare()
            if gather is not None and gather.can_run(tensor):
                return gather.run(tensor)
        return self._fallback.all_gather(tensor, group, dim)

    def gathers_in_one_launch(self, tensor: torch.Tensor, group: Group) -> bool:
        """Whether the column all-gather of ``tensor`` fits the group's
        symmetric buffer: larger ones run a launch, each with its own peer
        handshake, a chunk of the buffer's rows."""
        gather = self.get_prepared_all_gather(group, tensor.dtype)
        if gather is not None:
            capacity = gather.producer.data.numel()
        else:
            capacity = (
                self._producer_direct_capacity_bytes(group, tensor.dtype)
                // tensor.element_size()
            )
        return tensor.numel() * len(group) <= capacity

    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> None:
        # An input borrowed from the group's pull exchange is pulled in place.
        state = self._pull_exchanges.get(group)
        if state is not None and state.can_all_gather(output, input):
            return state.all_gather(output, input)
        return self._fallback.all_gather_single(output, input, group)

    def reduce_scatter(self, tensor: torch.Tensor, group: Group) -> torch.Tensor:
        return self._fallback.reduce_scatter(tensor, group)

    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        group: Group,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> None:
        state = self._pull_exchanges.get(group)
        if (
            output_split_sizes is None
            and input_split_sizes is None
            and state is not None
            and state.can_all_to_all(output, input)
        ):
            return state.all_to_all(output, input)
        return self._fallback.all_to_all_single(
            output,
            input,
            group,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )

    def token_all_gather(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        raise NotImplementedError("Use AutoBackend for token-aware ops")

    def token_reduce_scatter(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        raise NotImplementedError("Use AutoBackend for token-aware ops")
