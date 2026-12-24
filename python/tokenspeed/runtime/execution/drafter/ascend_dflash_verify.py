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

"""Ascend NPU adaptive DFlash policy integration and multi-node provider."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import torch

from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    LocalVerifyBudgetTransport,
    TimedGlooVerifyBudgetTransport,
)
from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashVerifyState


def ascend_prefix_lengths(
    pred_a, active, capacity, force_full_width=None, *, protect_first_draft: bool
):
    """Ascend-specific exact top-M survival with optional full-width reservation.

    Uses a deterministic pairwise tie-break over the small Ascend decode
    frontier (avoiding backend-specific stable-sort behavior) while leaving
    #4351's GPU ``verify_online.prefix_lengths`` argsort path untouched.

    Caller precondition: on device tensors (CUDA/NPU), ``capacity`` must be at
    least ``active.sum()`` (every captured decode bucket enforces this; checking
    it inside a captured graph would force a host sync). On CPU tensors,
    ``capacity < active.sum()`` raises ``ValueError``.

    When ``force_full_width`` makes ``active + width * forced > capacity``
    infeasible, falls back cleanly by dropping the forced full-width reservation
    (graph-safe, zero device sync) so ``sum(qlens) <= capacity`` holds whenever
    the ``capacity >= active.sum()`` precondition holds.
    """
    if type(protect_first_draft) is not bool:
        raise ValueError("protect_first_draft must be a boolean")
    if capacity < 0:
        raise ValueError(f"capacity must be nonnegative, got {capacity}")
    bs, width = pred_a.shape
    survival = pred_a.clamp(1e-5, 1 - 1e-4).cumprod(1)
    active_count = active.sum()
    if active.device.type == "cpu" and int(active_count.item()) > capacity:
        raise ValueError(
            f"capacity {capacity} cannot cover {int(active_count.item())} active anchors"
        )
    forced = None if force_full_width is None else force_full_width & active
    if forced is not None:
        min_required = active_count + forced.sum() * width
        feasible = min_required <= capacity
        forced = forced & feasible
    eligible = active if forced is None else active & ~forced
    values = survival.masked_fill(~eligible[:, None], -1).T.flatten()
    if protect_first_draft:
        # Unconditional symmetric first-draft protection (q >= 2 when budget allows).
        # Add +2.0 to live survival so tie-breaking under tight budgets matches CPU
        # VerifyBudgetPolicy (higher survival wins first, then smaller position/request).
        first = values[:bs]
        order = torch.cat((torch.where(first >= 0, first + 2.0, first), values[bs:]))
    else:
        order = values
    # Flattening is position-major, so equal scores prefer smaller position then request.
    ids = torch.arange(values.numel(), device=values.device)
    ranks = (
        (order[None, :] > order[:, None])
        | ((order[None, :] == order[:, None]) & (ids[None, :] < ids[:, None]))
    ).sum(1)
    budget = (
        (capacity - active_count).clamp(0, bs * width)
        if forced is None
        else (capacity - active_count - forced.sum() * width).clamp(0, bs * width)
    )
    chosen = (ranks.view(width, bs).T < budget) & eligible[:, None]
    if forced is None:
        return active.long() + chosen.sum(1)
    return active.long() + forced.long() * width + chosen.sum(1)


class DefaultDFlashVerifyProvider(DFlashVerifyState):
    """Ascend graph capacities, proposal allocation and transport configuration."""

    supported_devices = ("cuda", "npu")
    uses_input_mask = True
    timed_policy = True
    supports_packed_full = True

    def __init__(
        self,
        *,
        width,
        max_bs,
        device,
        single_rank,
        host_group=None,
        tp_size=1,
        rank=0,
        variants=("default",),
        transport_type=TimedGlooVerifyBudgetTransport,
        protect_first_draft: bool = False,
    ):
        if type(protect_first_draft) is not bool:
            raise ValueError("protect_first_draft must be a boolean")
        partial_feedback = os.environ.get("TOKENSPEED_VERIFY_PARTIAL_FEEDBACK") == "1"
        if host_group is not None:
            # Check the whole world before any per-node socket setup.
            flags = [None] * torch.distributed.get_world_size(host_group)
            torch.distributed.all_gather_object(
                flags, partial_feedback, group=host_group
            )
            if any(flag != partial_feedback for flag in flags):
                raise ValueError("partial feedback global contracts disagree")
        if partial_feedback and (tp_size != 1 or host_group is None):
            raise ValueError("partial feedback requires multi-rank DP with TP1")
        self.transport_type = transport_type
        super().__init__(
            width=width,
            max_bs=max_bs,
            device=device,
            single_rank=single_rank,
            host_group=host_group,
            tp_size=tp_size,
            rank=rank,
            variants=variants,
        )
        self.protect_first_draft = protect_first_draft
        self.partial_feedback = partial_feedback
        self.scatter_rows = torch.empty(
            max_bs * width, dtype=torch.int64, device=device
        )
        self.cache_force_mask = (
            os.environ.get("TOKENSPEED_VERIFY_CACHE_FORCE_MASK") == "1"
        )
        self.force_full_width = (
            torch.zeros(max_bs, dtype=torch.bool, device=device)
            if self.partial_feedback
            else None
        )
        self.stats = (
            {}
            if rank == 0 and os.environ.get("TOKENSPEED_VERIFY_STATS", "0") == "1"
            else None
        )
        if self.stats is not None:
            import atexit

            atexit.register(self._print_final_stats)
        self.trace_every = int(os.environ.get("TOKENSPEED_VERIFY_TRACE_EVERY", "0"))
        if self.trace_every < 0:
            raise ValueError("verify trace interval must be nonnegative")
        from tokenspeed.runtime.execution.drafter.verify_sync import (
            HierarchicalVerifyBudgetTransport,
        )

        self.cpu_worker_safe = (
            type(self.transport) is LocalVerifyBudgetTransport
            or type(self.transport) is HierarchicalVerifyBudgetTransport
        )
        self.local_arrival_clock = type(self.transport) is LocalVerifyBudgetTransport
        # Only the local TP1 route can run the CPU decision without touching
        # torch distributed or CUDA on the worker.
        self.selection_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify")
            if self.cpu_worker_safe
            and (
                self.local_arrival_clock
                or os.environ.get("TOKENSPEED_VERIFY_HIERARCHICAL_OVERLAP", "0") == "1"
            )
            and self.tp_size == 1
            and os.environ.get("TOKENSPEED_VERIFY_OVERLAP", "1") == "1"
            else None
        )

    @classmethod
    def create(cls, drafter, *, protect_first_draft: bool):
        if type(protect_first_draft) is not bool:
            raise ValueError("protect_first_draft must be a boolean")

        from tokenspeed.runtime.execution.drafter.verify_sync import (
            select_verify_transport,
        )

        mapping = drafter.target_model.mapping
        width = drafter.spec_num_tokens
        return cls._create(
            width=width,
            max_bs=drafter.input_buffers.max_bs,
            device=drafter.device,
            mapping=mapping,
            variants=drafter._adaptive_sampler.packed_profile_variants(width),
            provider_factory=partial(
                cls,
                transport_type=select_verify_transport(mapping),
                protect_first_draft=protect_first_draft,
            ),
        )

    def prefix_lengths(self, pred, active, capacity):
        return ascend_prefix_lengths(
            pred,
            active,
            capacity,
            force_full_width=(
                None
                if self.force_full_width is None
                else self.force_full_width[: active.numel()]
            ),
            protect_first_draft=self.protect_first_draft,
        )

    def full_width_lengths(self, output_lengths, cached_lengths):
        if self._feedback_graph is not None:
            return None
        return cached_lengths(output_lengths.numel(), output_lengths.device)

    def prepare_profile_replay(self, runner, graph, lengths):
        if runner.device == "npu":
            runner.update_npu_graph_lengths(graph, lengths)

    def finish_profile(self, controller, runner):
        from tokenspeed.runtime.execution.drafter.verify_sync import (
            configure_early_native,
        )

        configure_early_native(self, controller, runner)
        if (
            runner.device == "npu"
            and os.environ.get("TOKENSPEED_VERIFY_FEEDBACK_GRAPH") == "1"
        ):
            from tokenspeed.runtime.execution.drafter._npu_verify_feedback import (
                NpuVerifyFeedback,
            )

            self._feedback_graph = NpuVerifyFeedback(
                self.online,
                runner=runner,
                max_bs=self.online.has_q.numel(),
                width=self.width,
                device=self.device,
            )

    def global_graph_batch(self, ctx, graph_bs):
        from tokenspeed.runtime.execution.drafter.verify_sync import global_graph_batch

        return global_graph_batch(self._global_graph_scope, ctx, graph_bs)

    def is_native_full_batch(self, batch_size: int) -> bool:
        """Return True when ``batch_size`` only ever executes full-width native decode."""
        if batch_size <= 0:
            return False
        if batch_size in self._early_native_batches:
            return True
        return self.query_capacities(batch_size) == (batch_size * self.width,)

    def query_capacities(self, batch_size):
        if self.width == 8:
            if batch_size == 1:
                return (
                    (4, 8)
                    if os.environ.get("TOKENSPEED_VERIFY_DIAG_T4") == "1"
                    else (8,)
                )
            if batch_size in (4, 8):
                if os.environ.get("TOKENSPEED_VERIFY_DENSE_BUCKETS") == "1":
                    return tuple(range(8, batch_size * 8 + 1, batch_size))
                capacities = {batch_size * 4, 24, batch_size * 8}
                if os.environ.get("TOKENSPEED_VERIFY_DIAG_T12_T20") == "1":
                    capacities.update((12, 20))
                return tuple(sorted(capacities))
        widths = {max(1, self.width // 2), self.width}
        if self.width >= 16:
            widths.add(self.width // 4)
        return tuple(batch_size * w for w in sorted(widths))
